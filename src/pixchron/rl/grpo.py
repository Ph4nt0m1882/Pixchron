"""GRPO / PPO reinforcement learning trainer v3 (Process-Reward, adaptive entropy, tutor demos)."""

from __future__ import annotations

import copy
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from pixchron.critics.base import BaseCritic
from pixchron.curriculum.stage0_canvas import (
    CATEGORIES,
    synthesize_stage0_program,
    trace_program_fsm_state,
)
from pixchron.model.generator import PixchronGenerator, RolloutBatch
from pixchron.rasterizer.renderer import RasterizedBatch, rasterize_batch
from pixchron.tokenizer.fsm import StageGrammarConfig
from pixchron.tokenizer.grammar import (
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    LAYER_TOKEN,
    PALETTE_TOKEN,
    PixchronVocab,
)
from pixchron.tokenizer.tokenizer import PixchronTokenizer

_NIBBLE_SLOT_ORDER: tuple[str, ...] = (
    "pal_open",  # R_hi + open-palette decision
    "r_lo",
    "g_hi",
    "g_lo",
    "b_hi",
    "b_lo",
    "a_hi",
    "a_lo",
)


@dataclass
class GRPOConfig:
    """Hyperparameters for Group Relative Policy Optimization (GRPO v3)."""

    prompts_per_step: int = 16
    group_size: int = 16
    max_new_tokens: int = 68
    temperature: float = 1.05
    ppo_epochs: int = 2
    clip_eps: float = 0.2

    # Adaptive dual entropy controller (prevents premature entropy collapse)
    entropy_coef: float = 0.015
    entropy_coef_min: float = 0.0005
    entropy_coef_max: float = 0.06
    adaptive_entropy: bool = True
    entropy_target_high: float = 0.45
    entropy_target_low: float = 0.15
    entropy_adapt_lr: float = 0.05
    entropy_decay_steps: int = 12000  # Fallback schedule when adaptive_entropy=False

    # Process-reward credit assignment
    use_process_rewards: bool = True
    global_adv_weight: float = 0.25

    # Occasional off-policy tutor demonstration after >= 3 consecutive failed groups
    enable_teacher_demos: bool = True
    teacher_streak_threshold: int = 3
    teacher_demo_prob: float = 0.35
    teacher_adv_scale: float = 0.50

    # Optimizer & warmup + cosine LR decay
    learning_rate: float = 3e-4
    min_learning_rate: float = 3e-5
    warmup_steps: int = 200
    total_steps: int = 50000
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Anti-regression KL anchor toward best greedy checkpoint
    kl_coef: float = 0.005
    kl_activate_threshold: float = 0.50

    adv_eps: float = 1e-6
    use_bf16: bool = True


@dataclass
class StepMetrics:
    """Aggregated telemetry emitted after each GRPO optimization step."""

    step: int
    reward_mean: float
    reward_std: float
    oklab_score: float
    w_exact: float
    h_exact: float
    dim_exact: float
    pal_count_exact: float
    rgba_hi_exact: float
    rgba_lo_exact: float
    layer_exact: float
    success_rate: float
    entropy: float
    entropy_target: float
    entropy_coef: float
    lr: float
    policy_loss: float
    clip_frac: float
    approx_kl: float
    grad_norm: float
    copy_gate_mean: float
    teacher_demos: int
    nan_skips: int
    avg_layers: float
    avg_gen_tokens: float
    rollouts_per_sec: float
    category_success: dict[str, float]
    iou: float = 1.0
    rung_category_success: dict[str, float] = field(default_factory=dict)


def compute_group_advantages(
    rewards: torch.Tensor,
    group_size: int,
    eps: float = 1e-6,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Normalize rewards within each prompt group of size `group_size`."""
    if rewards.numel() % group_size != 0:
        raise ValueError(f"Batch size {rewards.numel()} not divisible by group_size {group_size}")
    grouped = rewards.view(-1, group_size)
    if valid_mask is None:
        mean = grouped.mean(dim=-1, keepdim=True)
        std = grouped.std(dim=-1, unbiased=False, keepdim=True)
        adv = (grouped - mean) / (std + eps)
        return adv.reshape(-1)

    m = valid_mask.view(-1, group_size).to(grouped.dtype)
    count = m.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (grouped * m).sum(dim=-1, keepdim=True) / count
    var = (((grouped - mean) ** 2) * m).sum(dim=-1, keepdim=True) / count
    std = torch.sqrt(var)
    adv = torch.where(m > 0.5, (grouped - mean) / (std + eps), torch.zeros_like(grouped))
    return adv.reshape(-1)


def build_process_token_advantages(
    rollout: RolloutBatch,
    slot_rewards: dict[str, torch.Tensor],
    total_rewards: torch.Tensor,
    group_size: int,
    vocab: PixchronVocab,
    *,
    global_weight: float = 0.25,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Map group-normalized semantic slot advantages onto exact generated token positions (v3)."""
    bsz, gen_len = rollout.gen_ids.shape
    device = total_rewards.device

    adv_total = compute_group_advantages(total_rewards, group_size, eps=eps)
    adv_slots: dict[str, torch.Tensor] = {}

    pal_id = vocab.tid(PALETTE_TOKEN)
    end_pal_id = vocab.tid(END_PALETTE_TOKEN)
    end_layer_id = vocab.tid(END_LAYER_TOKEN)
    layer_id = vocab.tid(LAYER_TOKEN)
    end_img_id = vocab.tid(END_IMAGE_TOKEN)

    has_c1 = torch.zeros(bsz, dtype=torch.bool, device=device)
    for b, seq in enumerate(rollout.sequences):
        if len(seq) > 4 and seq[3] == pal_id and seq[4] != end_pal_id:
            has_c1[b] = True

    c1_dependent = {"r_lo", "g_hi", "g_lo", "b_hi", "b_lo", "a_hi", "a_lo"}
    for name, s_rew in slot_rewards.items():
        mask = has_c1 if name in c1_dependent else None
        adv_slots[name] = compute_group_advantages(s_rew, group_size, eps=eps, valid_mask=mask)

    tok_adv = global_weight * adv_total[:, None].expand(bsz, gen_len).clone()

    for b, seq in enumerate(rollout.sequences):
        seq_len = min(len(seq), gen_len)
        if seq_len > 1 and "w" in adv_slots:
            tok_adv[b, 1] += adv_slots["w"][b]
        if seq_len > 2 and "h" in adv_slots:
            tok_adv[b, 2] += adv_slots["h"][b]

        t = 4
        if t < seq_len and seq[3] == pal_id:
            if seq[t] == end_pal_id:
                if "pal_open" in adv_slots:
                    tok_adv[b, t] += adv_slots["pal_open"][b]
                t += 1
            else:
                # 8 hex nibbles for C1: R_hi, R_lo, G_hi, G_lo, B_hi, B_lo, A_hi, A_lo
                for nib_idx, slot_name in enumerate(_NIBBLE_SLOT_ORDER):
                    if t + nib_idx < seq_len and slot_name in adv_slots:
                        tok_adv[b, t + nib_idx] += adv_slots[slot_name][b]
                t += 8
                while t < seq_len:
                    if "pal_close" in adv_slots:
                        tok_adv[b, t] += adv_slots["pal_close"][b]
                    is_end = seq[t] == end_pal_id
                    t += 1
                    if is_end:
                        break

        layers_closed = 0
        while t < seq_len:
            tid = seq[t]
            if vocab.is_solid(tid) and "solid" in adv_slots:
                tok_adv[b, t] += adv_slots["solid"][b]
            elif layers_closed >= 1 and tid in (layer_id, end_img_id) and "layer" in adv_slots:
                tok_adv[b, t] += adv_slots["layer"][b]
            elif tid == end_layer_id:
                layers_closed += 1
            t += 1

    return tok_adv


def _splice_demo_into_rollout(
    rollout: RolloutBatch,
    replacements: dict[int, tuple[list[int], torch.Tensor, torch.Tensor]],
    pad_id: int,
) -> RolloutBatch:
    """Replace selected rollout rows with canonical teacher programs, FSM masks & quad_feats."""
    if not replacements:
        return rollout

    device = rollout.gen_ids.device
    bsz, old_len = rollout.gen_ids.shape
    vocab_size = rollout.fsm_masks.shape[-1]
    p_len = rollout.prompt_len

    max_demo_len = max(len(seq) for seq, _, _ in replacements.values())
    new_len = max(old_len, max_demo_len)

    gen_ids = torch.full((bsz, new_len), pad_id, dtype=torch.long, device=device)
    gen_ids[:, :old_len] = rollout.gen_ids

    gen_mask = torch.zeros((bsz, new_len), dtype=torch.bool, device=device)
    gen_mask[:, :old_len] = rollout.gen_mask

    old_lp = torch.zeros((bsz, new_len), dtype=torch.float32, device=device)
    old_lp[:, :old_len] = rollout.old_logprobs

    fsm_masks = torch.zeros((bsz, new_len, vocab_size), dtype=torch.bool, device=device)
    fsm_masks[:, :old_len, :] = rollout.fsm_masks
    if new_len > old_len:
        fsm_masks[:, old_len:, pad_id] = True

    quad_feats: torch.Tensor | None = None
    if rollout.quad_feats is not None:
        quad_feats = torch.zeros((bsz, new_len, 8), dtype=torch.float32, device=device)
        quad_feats[:, :old_len, :] = rollout.quad_feats

    sequences = list(rollout.sequences)
    for row_idx, (demo_seq, demo_fmask, demo_qfeats) in replacements.items():
        d_len = len(demo_seq)
        gen_ids[row_idx] = pad_id
        gen_ids[row_idx, :d_len] = torch.tensor(demo_seq, dtype=torch.long, device=device)
        gen_mask[row_idx] = False
        gen_mask[row_idx, :d_len] = True
        fsm_masks[row_idx] = False
        fsm_masks[row_idx, :d_len, :] = demo_fmask.to(device=device)
        if d_len < new_len:
            fsm_masks[row_idx, d_len:, pad_id] = True
        if quad_feats is not None:
            quad_feats[row_idx] = 0.0
            quad_feats[row_idx, :d_len, :] = demo_qfeats.to(device=device)
        sequences[row_idx] = list(demo_seq)

    prompt_ids = rollout.full_ids[:, :p_len]
    prompt_valid = rollout.key_padding_mask[:, :p_len]
    full_ids = torch.cat([prompt_ids, gen_ids], dim=1)
    full_valid = torch.cat([prompt_valid, gen_mask], dim=1)

    return RolloutBatch(
        full_ids=full_ids,
        prompt_len=p_len,
        gen_ids=gen_ids,
        gen_mask=gen_mask,
        old_logprobs=old_lp,
        fsm_masks=fsm_masks,
        key_padding_mask=full_valid,
        sequences=sequences,
        quad_feats=quad_feats,
    )


class GRPOTrainer:
    """GPU-batched GRPO v3 trainer decoupled from critics via `BaseCritic`."""

    def __init__(
        self,
        model: PixchronGenerator,
        tokenizer: PixchronTokenizer,
        critic: BaseCritic,
        stage_config: StageGrammarConfig,
        grpo_config: GRPOConfig | None = None,
        ref_model: PixchronGenerator | None = None,
        demo_synthesizer: Callable[[Any, PixchronVocab], list[int]] | None = None,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.critic = critic
        self.stage_config = stage_config
        self.cfg = grpo_config or GRPOConfig()
        self.ref_model = ref_model
        self.kl_active = ref_model is not None
        self.kl_protected_rungs: set[int] | None = None
        self.demo_synthesizer = demo_synthesizer or synthesize_stage0_program
        self.device = next(model.parameters()).device
        self.rng = random.Random(seed)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,
            betas=(0.9, 0.95),
        )
        self.global_step = 0
        self.nan_skips = 0
        self.entropy_coef = self.cfg.entropy_coef
        self.progress_success_ema = 0.0
        # Consecutive failure streak per category (never reset by teacher demo injection!)
        self.cat_fail_streak: dict[str, int] = {c: 0 for c in CATEGORIES}
        self.autocast_enabled = self.cfg.use_bf16 and self.device.type == "cuda"

    def current_lr(self) -> float:
        """Linear warmup followed by cosine decay down to `min_learning_rate`."""
        cfg = self.cfg
        step = max(1, self.global_step)
        if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
            return cfg.learning_rate * (step / cfg.warmup_steps)
        if cfg.total_steps <= cfg.warmup_steps:
            return cfg.learning_rate
        progress = min(
            1.0,
            max(0.0, (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_learning_rate + (cfg.learning_rate - cfg.min_learning_rate) * cosine

    def current_entropy_target(self) -> float:
        """Dynamic target entropy: high during discovery, lowered smoothly once success > 85%."""
        cfg = self.cfg
        s = self.progress_success_ema
        if s <= 0.85:
            return cfg.entropy_target_high
        alpha = min(1.0, (s - 0.85) / 0.13)
        return cfg.entropy_target_high + alpha * (cfg.entropy_target_low - cfg.entropy_target_high)

    def current_entropy_coef(self) -> float:
        cfg = self.cfg
        if cfg.adaptive_entropy:
            return self.entropy_coef
        if cfg.entropy_decay_steps <= 0 or cfg.entropy_coef <= cfg.entropy_coef_min:
            return cfg.entropy_coef
        progress = min(1.0, max(0.0, self.global_step / cfg.entropy_decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.entropy_coef_min + (cfg.entropy_coef - cfg.entropy_coef_min) * cosine

    def update_reference_anchor(
        self,
        best_state_dict: dict[str, torch.Tensor],
        protected_rungs: set[int] | None = None,
    ) -> None:
        """Update frozen KL reference model to the latest greedy-validated best checkpoint."""
        if self.cfg.kl_coef <= 0.0:
            return
        if self.ref_model is None:
            self.ref_model = copy.deepcopy(self.model).to(self.device)
            self.ref_model.eval()
            for p in self.ref_model.parameters():
                p.requires_grad_(False)
        self.ref_model.load_state_dict(best_state_dict)
        self.ref_model.eval()
        self.kl_protected_rungs = set(protected_rungs) if protected_rungs is not None else None
        self.kl_active = True

    def _evaluate_policy(
        self,
        model: PixchronGenerator,
        rollout: RolloutBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.autocast_enabled,
        ):
            return model.evaluate_rollout(rollout, temperature=self.cfg.temperature)

    def train_step(
        self,
        tasks: list[Any],
    ) -> tuple[StepMetrics, RolloutBatch, RasterizedBatch, torch.Tensor]:
        """Execute one full GRPO v3 step: rollout -> eval -> optional demo -> PPO update."""
        t0 = time.perf_counter()
        cfg = self.cfg
        self.global_step += 1

        lr_now = self.current_lr()
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr_now

        expanded_tasks: list[Any] = []
        prompt_token_lists: list[list[int]] = []
        for task in tasks:
            toks = self.tokenizer.encode_prompt(task.prompt, add_bos=True)
            for _ in range(cfg.group_size):
                expanded_tasks.append(task)
                prompt_token_lists.append(toks)

        # 1. Sample on-policy student rollouts (strictly top_p=1.0, min_p=0.0)
        self.model.eval()
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=torch.bfloat16,
            enabled=self.autocast_enabled,
        ):
            student_rollout = self.model.generate_with_fsm(
                prompt_token_lists,
                self.stage_config,
                max_new_tokens=cfg.max_new_tokens,
                temperature=cfg.temperature,
                vocab=self.tokenizer.vocab,
            )

        # 2. Evaluate 100% pure student rollouts first (for honest metrics & failure streaks)
        student_raster = rasterize_batch(
            student_rollout.sequences,
            max_layers=self.stage_config.max_layers,
            vocab=self.tokenizer.vocab,
            device=self.device,
        )
        student_critic_out = self.critic.evaluate(student_raster, expanded_tasks)
        student_rewards = student_critic_out.rewards
        student_comps = student_critic_out.components

        # 3. Occasional tutor demonstration after >= 3 consecutive zero-success groups (no reset!)
        demo_replacements: dict[int, tuple[list[int], torch.Tensor, torch.Tensor]] = {}
        demo_rows: set[int] = set()
        if cfg.enable_teacher_demos:
            g_sz = cfg.group_size
            succ_list = student_comps["success"].detach().cpu().tolist()
            rew_list = student_rewards.detach().cpu().tolist()
            for g_idx, task in enumerate(tasks):
                lo, hi = g_idx * g_sz, (g_idx + 1) * g_sz
                group_succ = sum(succ_list[lo:hi])
                task_rung = getattr(task, "rung", None)
                streak_key = (
                    f"r{task_rung}:{task.category}"
                    if task_rung is not None
                    else str(task.category)
                )
                if group_succ > 0.0:
                    # Only a genuine student success resets the streak
                    self.cat_fail_streak[streak_key] = 0
                else:
                    self.cat_fail_streak[streak_key] = self.cat_fail_streak.get(streak_key, 0) + 1
                    if (
                        self.cat_fail_streak[streak_key] >= cfg.teacher_streak_threshold
                        and self.rng.random() < cfg.teacher_demo_prob
                    ):
                        worst_local = min(range(g_sz), key=lambda k: rew_list[lo + k])
                        worst_row = lo + worst_local
                        demo_seq = self.demo_synthesizer(task, self.tokenizer.vocab)
                        demo_fmask, demo_qfeats = trace_program_fsm_state(
                            demo_seq,
                            self.stage_config,
                            vocab=self.tokenizer.vocab,
                            device=self.device,
                        )
                        demo_replacements[worst_row] = (demo_seq, demo_fmask, demo_qfeats)
                        demo_rows.add(worst_row)

        if demo_replacements:
            train_rollout = _splice_demo_into_rollout(
                student_rollout,
                demo_replacements,
                pad_id=self.tokenizer.pad_id,
            )
            train_raster = rasterize_batch(
                train_rollout.sequences,
                max_layers=self.stage_config.max_layers,
                vocab=self.tokenizer.vocab,
                device=self.device,
            )
            train_critic_out = self.critic.evaluate(train_raster, expanded_tasks)
        else:
            train_rollout = student_rollout
            train_raster = student_raster
            train_critic_out = student_critic_out

        # 4. Recompute `old_logprobs` via full parallel forward pass (eliminates bf16 KV drift
        #    so ratio == 1.0 at epoch 0, and gives bounded IS baseline on spliced tutor demos)
        with torch.no_grad():
            recomputed_old_lp, _, _ = self._evaluate_policy(self.model, train_rollout)
            train_rollout.old_logprobs = torch.where(
                train_rollout.gen_mask,
                recomputed_old_lp.detach(),
                torch.zeros_like(recomputed_old_lp),
            )

        custom_adv = (
            self.critic.compute_token_advantages(
                rollout=train_rollout,
                batch=train_raster,
                critic_out=train_critic_out,
                tasks=expanded_tasks,
                group_size=cfg.group_size,
                vocab=self.tokenizer.vocab,
                global_weight=cfg.global_adv_weight,
                eps=cfg.adv_eps,
            )
            if cfg.use_process_rewards
            else None
        )
        if custom_adv is not None:
            adv_tok = custom_adv
        elif cfg.use_process_rewards and train_critic_out.slot_rewards is not None:
            adv_tok = build_process_token_advantages(
                rollout=train_rollout,
                slot_rewards=train_critic_out.slot_rewards,
                total_rewards=train_critic_out.rewards,
                group_size=cfg.group_size,
                vocab=self.tokenizer.vocab,
                global_weight=cfg.global_adv_weight,
                eps=cfg.adv_eps,
            )
        else:
            advantages = compute_group_advantages(
                train_critic_out.rewards,
                cfg.group_size,
                eps=cfg.adv_eps,
            )
            adv_tok = advantages[:, None].expand_as(train_rollout.gen_ids).clone()

        if demo_rows and cfg.teacher_adv_scale != 1.0:
            demo_idx_t = torch.tensor(sorted(demo_rows), dtype=torch.long, device=self.device)
            adv_tok[demo_idx_t] = adv_tok[demo_idx_t] * cfg.teacher_adv_scale

        ref_logprobs: torch.Tensor | None = None
        kl_token_mask_f: torch.Tensor | None = None
        if self.kl_active and self.ref_model is not None and cfg.kl_coef > 0.0:
            if self.kl_protected_rungs is not None:
                kl_rows = torch.tensor(
                    [getattr(t, "rung", 0) in self.kl_protected_rungs for t in expanded_tasks],
                    dtype=torch.bool,
                    device=self.device,
                )
                if bool(kl_rows.any().item()):
                    kl_token_mask_f = (train_rollout.gen_mask & kl_rows[:, None]).to(torch.float32)
            else:
                kl_token_mask_f = train_rollout.gen_mask.to(torch.float32)

            if kl_token_mask_f is not None:
                with torch.no_grad():
                    ref_lp, _, _ = self._evaluate_policy(self.ref_model, train_rollout)
                    ref_logprobs = ref_lp.detach()

        # 5. Clipped PPO / GRPO policy updates with anti-NaN guard
        self.model.train()
        gen_mask_f = train_rollout.gen_mask.to(torch.float32)
        decision_mask = train_rollout.gen_mask & (train_rollout.fsm_masks.sum(dim=-1) > 1)
        decision_mask_f = decision_mask.to(torch.float32)
        num_active = gen_mask_f.sum().clamp(min=1.0)
        num_decisions = decision_mask_f.sum().clamp(min=1.0)

        # Entropy regularizes strictly on-policy student rows so off-policy demos don't skew H
        if demo_rows:
            on_policy_rows = torch.ones(len(expanded_tasks), dtype=torch.bool, device=self.device)
            on_policy_rows[list(demo_rows)] = False
            ent_mask_f = (decision_mask & on_policy_rows[:, None]).to(torch.float32)
        else:
            ent_mask_f = decision_mask_f
        num_ent_decisions = ent_mask_f.sum().clamp(min=1.0)

        ent_coef = self.current_entropy_coef()
        ent_target = self.current_entropy_target()

        last_policy_loss = 0.0
        last_entropy = 0.0
        last_clip_frac = 0.0
        last_approx_kl = 0.0
        last_grad_norm = 0.0
        last_gate_mean = 0.0

        for _ in range(cfg.ppo_epochs):
            new_logprobs, token_entropy, gate_probs = self._evaluate_policy(
                self.model,
                train_rollout,
            )

            log_ratio = (new_logprobs - train_rollout.old_logprobs).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)

            surr1 = ratio * adv_tok
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_tok
            policy_loss = -(torch.minimum(surr1, surr2) * gen_mask_f).sum() / num_active

            mean_entropy = (token_entropy * ent_mask_f).sum() / num_ent_decisions
            loss = policy_loss - ent_coef * mean_entropy

            if (
                ref_logprobs is not None
                and kl_token_mask_f is not None
                and cfg.kl_coef > 0.0
            ):
                # Clamp forward KL upper bound to +3.0 so unmastered transitions never spike exp(20)
                kl_diff = (ref_logprobs - new_logprobs).clamp(-8.0, 3.0)
                kl_approx_ref = torch.exp(kl_diff) - kl_diff - 1.0
                kl_denom = kl_token_mask_f.sum().clamp(min=1.0)
                mean_kl_ref = (kl_approx_ref * kl_token_mask_f).sum() / kl_denom
                loss = loss + cfg.kl_coef * mean_kl_ref

            if not torch.isfinite(loss):
                self.nan_skips += 1
                self.optimizer.zero_grad(set_to_none=True)
                break

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm_t = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                cfg.max_grad_norm,
            )
            if not torch.isfinite(grad_norm_t):
                self.nan_skips += 1
                self.optimizer.zero_grad(set_to_none=True)
                break

            self.optimizer.step()

            clipped = ((ratio - 1.0).abs() > cfg.clip_eps).to(torch.float32)
            step_kl = ((ratio - 1.0) - log_ratio) * gen_mask_f
            last_policy_loss = float(policy_loss.detach().item())
            last_entropy = float(mean_entropy.detach().item())
            last_clip_frac = float(((clipped * decision_mask_f).sum() / num_decisions).item())
            last_approx_kl = float((step_kl.sum() / num_active).item())
            last_grad_norm = float(grad_norm_t.detach().item())
            last_gate_mean = float(((gate_probs * decision_mask_f).sum() / num_decisions).item())

        # 6. Dual adaptive entropy update + student success EMA update
        student_succ = float(student_comps["success"].mean().item())
        self.progress_success_ema = 0.95 * self.progress_success_ema + 0.05 * student_succ
        if cfg.adaptive_entropy and last_entropy > 0.0:
            ent_err = ent_target - last_entropy
            updated = self.entropy_coef * math.exp(cfg.entropy_adapt_lr * ent_err)
            self.entropy_coef = min(cfg.entropy_coef_max, max(cfg.entropy_coef_min, updated))

        elapsed = max(1e-6, time.perf_counter() - t0)
        total_rollouts = len(expanded_tasks)

        success_cpu = student_comps["success"].detach().cpu().tolist()
        cat_totals: dict[str, list[float]] = {}
        rung_cat_totals: dict[str, list[float]] = {}
        for task_item, succ_val in zip(expanded_tasks, success_cpu, strict=True):
            cat_totals.setdefault(task_item.category, []).append(succ_val)
            t_rung = getattr(task_item, "rung", None)
            if t_rung is not None:
                rung_cat_totals.setdefault(f"r{t_rung}:{task_item.category}", []).append(succ_val)
        category_success = {k: sum(vals) / len(vals) for k, vals in sorted(cat_totals.items())}
        rung_category_success = {
            k: sum(vals) / len(vals) for k, vals in sorted(rung_cat_totals.items())
        }

        student_gen_mask_f = student_rollout.gen_mask.to(torch.float32)
        metrics = StepMetrics(
            step=self.global_step,
            reward_mean=float(student_rewards.mean().item()),
            reward_std=float(student_rewards.std(unbiased=False).item()),
            oklab_score=float(student_comps["oklab_score"].mean().item()),
            w_exact=float(student_comps["w_exact"].mean().item()),
            h_exact=float(student_comps["h_exact"].mean().item()),
            dim_exact=float(student_comps["dim_exact"].mean().item()),
            pal_count_exact=float(student_comps["pal_count_exact"].mean().item()),
            rgba_hi_exact=float(student_comps["rgba_hi_exact"].mean().item()),
            rgba_lo_exact=float(student_comps["rgba_lo_exact"].mean().item()),
            layer_exact=float(student_comps["layer_exact"].mean().item()),
            success_rate=student_succ,
            entropy=last_entropy,
            entropy_target=ent_target,
            entropy_coef=ent_coef,
            lr=lr_now,
            policy_loss=last_policy_loss,
            clip_frac=last_clip_frac,
            approx_kl=last_approx_kl,
            grad_norm=last_grad_norm,
            copy_gate_mean=last_gate_mean,
            teacher_demos=len(demo_replacements),
            nan_skips=self.nan_skips,
            avg_layers=float(student_raster.num_layers.to(torch.float32).mean().item()),
            avg_gen_tokens=float(student_gen_mask_f.sum(dim=1).mean().item()),
            rollouts_per_sec=total_rollouts / elapsed,
            category_success=category_success,
            iou=float(student_comps["iou"].mean().item()) if "iou" in student_comps else 1.0,
            rung_category_success=rung_category_success,
        )
        return metrics, student_rollout, student_raster, student_rewards
