"""End-to-end tests for PixchronGenerator v3 (copy head, temp parity, demos, dashboard, GRPO)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from pixchron.critics import DeterministicStage0Critic
from pixchron.curriculum import (
    CanvasTask,
    Stage0CanvasCurriculum,
    build_ood_eval_suite,
    build_showcase_tasks,
    synthesize_stage0_program,
    trace_program_fsm_masks,
)
from pixchron.model import PixchronGenerator, PixchronModelConfig, RolloutBatch
from pixchron.rasterizer import rasterize_batch
from pixchron.rl import (
    GRPOConfig,
    GRPOTrainer,
    build_process_token_advantages,
    compute_group_advantages,
    evaluate_greedy_suite,
    evaluate_showcase_row,
    render_progress_grid,
)
from pixchron.tokenizer import DEFAULT_VOCAB, PixchronTokenizer, StageGrammarConfig
from pixchron.tokenizer.grammar import (
    CANVAS_TOKEN,
    END_IMAGE_TOKEN,
    END_LAYER_TOKEN,
    END_PALETTE_TOKEN,
    END_QUAD_TOKEN,
    LAYER_TOKEN,
    MODE_NORMAL_TOKEN,
    PALETTE_TOKEN,
    QUAD_FULL_TOKEN,
)


def test_ordinal_embeddings_and_untied_lm_head() -> None:
    v = DEFAULT_VOCAB
    model = PixchronGenerator(PixchronModelConfig.tiny(vocab_size=v.size))
    assert model.lm_head.weight.data_ptr() != model.tok_emb.weight.data_ptr()

    emb = model.tok_emb.weight.detach()
    sim_near = torch.nn.functional.cosine_similarity(
        emb[v.val_id(100)], emb[v.val_id(101)], dim=0
    ).item()
    sim_far = torch.nn.functional.cosine_similarity(
        emb[v.val_id(100)], emb[v.val_id(250)], dim=0
    ).item()
    assert sim_near > sim_far + 0.5


def test_pointer_copy_head_temperature_parity_and_seeded_inference() -> None:
    tok = PixchronTokenizer()
    stage_cfg = StageGrammarConfig.stage0(max_canvas_size=64)
    model = PixchronGenerator(PixchronModelConfig.tiny(vocab_size=tok.vocab_size))
    model.eval()

    prompts = [
        tok.encode_prompt("Palette: [vase = #4A7C59]. Generate a 17x29 vase background"),
        tok.encode_prompt("Generate a 12x8 blank transparent canvas"),
    ]

    # Determinism under explicit seed + top_p / min_p
    r1 = model.generate_with_fsm(
        prompts, stage_cfg, temperature=1.3, top_p=0.9, min_p=0.05, seed=1234
    )
    r2 = model.generate_with_fsm(
        prompts, stage_cfg, temperature=1.3, top_p=0.9, min_p=0.05, seed=1234
    )
    assert r1.sequences == r2.sequences

    # Exact log-prob parity between incremental KV-cache rollout and parallel evaluate_rollout
    ro = model.generate_with_fsm(prompts, stage_cfg, temperature=1.35, seed=99)
    eval_lp, eval_ent, gate_probs = model.evaluate_rollout(ro, temperature=1.35)
    active = ro.gen_mask
    assert torch.allclose(ro.old_logprobs[active], eval_lp[active], atol=1e-4)
    assert torch.isfinite(eval_ent).all()
    assert ((gate_probs >= 0.0) & (gate_probs <= 1.0)).all()


def test_process_rewards_decouple_width_from_hex_nibbles() -> None:
    v = DEFAULT_VOCAB
    critic = DeterministicStage0Critic()
    task = CanvasTask(
        prompt="Generate a 32x16 #FF0000 background",
        target_width=32,
        target_height=16,
        target_rgba=(255, 0, 0, 255),
        category="hex",
    )

    def make_seq(w: int, h: int, r: int, g: int, b: int) -> list[int]:
        return [
            v.tid(CANVAS_TOKEN),
            v.val_id(w),
            v.val_id(h),
            v.tid(PALETTE_TOKEN),
            *v.rgba_to_hex_ids((r, g, b, 255)),
            v.tid(END_PALETTE_TOKEN),
            v.tid(LAYER_TOKEN),
            v.tid(MODE_NORMAL_TOKEN),
            v.tid(QUAD_FULL_TOKEN),
            v.solid_id(1),
            v.tid(END_QUAD_TOKEN),
            v.tid(END_LAYER_TOKEN),
            v.tid(END_IMAGE_TOKEN),
        ]

    # Rollout 0: exact width (32), bad R (0x00). Rollout 1: bad width (4), exact R (0xFF).
    s0 = make_seq(32, 16, 0, 0, 0)
    s1 = make_seq(4, 16, 255, 0, 0)
    batch = rasterize_batch([s0, s1], max_layers=4)
    out = critic.evaluate(batch, [task, task])
    assert out.slot_rewards is not None

    gen_ids = torch.tensor([s0, s1], dtype=torch.long)
    dummy_rollout = RolloutBatch(
        full_ids=gen_ids,
        prompt_len=0,
        gen_ids=gen_ids,
        gen_mask=torch.ones_like(gen_ids, dtype=torch.bool),
        old_logprobs=torch.zeros_like(gen_ids, dtype=torch.float32),
        fsm_masks=torch.ones((2, gen_ids.shape[1], v.size), dtype=torch.bool),
        key_padding_mask=torch.ones_like(gen_ids, dtype=torch.bool),
        sequences=[s0, s1],
    )
    tok_adv = build_process_token_advantages(
        dummy_rollout,
        out.slot_rewards,
        out.rewards,
        group_size=2,
        vocab=v,
        global_weight=0.0,
    )
    # Position 1 is W -> rollout 0 beats rollout 1
    assert tok_adv[0, 1].item() > 0.0
    assert tok_adv[1, 1].item() < 0.0
    # Positions 4 & 5 are R_hi & R_lo -> rollout 1 beats rollout 0
    assert tok_adv[1, 4].item() > 0.0
    assert tok_adv[0, 4].item() < 0.0
    assert tok_adv[1, 5].item() > 0.0
    assert tok_adv[0, 5].item() < 0.0


def test_synthesized_teacher_demo_scores_perfect_reward() -> None:
    stage_cfg = StageGrammarConfig.stage0(max_canvas_size=64)
    critic = DeterministicStage0Critic()
    ood_tasks = build_ood_eval_suite(max_dim=64, per_category=2)

    seqs = [synthesize_stage0_program(t) for t in ood_tasks]
    for s in seqs:
        masks = trace_program_fsm_masks(s, stage_cfg)
        assert masks.shape == (len(s), DEFAULT_VOCAB.size)

    rb = rasterize_batch(seqs, max_layers=4)
    out = critic.evaluate(rb, ood_tasks)
    assert out.components["success"].all().item() is True


def test_compute_group_advantages_zero_mean_unit_std() -> None:
    rewards = torch.tensor([0.0, 1.0, 2.0, 3.0, 10.0, 10.0, 10.0, 10.0])
    adv = compute_group_advantages(rewards, group_size=4)
    g0 = adv[:4]
    g1 = adv[4:]
    assert g0.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert g0.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)
    assert torch.allclose(g1, torch.zeros_like(g1))


def test_stage0_grpo_v3_teacher_streak_and_dashboard(tmp_path: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)

    tok = PixchronTokenizer()
    stage_cfg = StageGrammarConfig.stage0(max_canvas_size=32, max_layers=4)
    curriculum = Stage0CanvasCurriculum(min_dim=2, max_dim=32, seed=0)
    critic = DeterministicStage0Critic()

    model = PixchronGenerator(PixchronModelConfig.tiny(vocab_size=tok.vocab_size)).to(device)
    trainer = GRPOTrainer(
        model=model,
        tokenizer=tok,
        critic=critic,
        stage_config=stage_cfg,
        grpo_config=GRPOConfig(
            prompts_per_step=4,
            group_size=4,
            max_new_tokens=68,
            temperature=1.1,
            ppo_epochs=2,
            enable_teacher_demos=True,
            teacher_streak_threshold=3,
            teacher_demo_prob=1.0,  # Force demo once streak >= 3 to verify non-reset behavior
            learning_rate=1e-3,
        ),
    )

    params_before = model.lm_head.weight.detach().clone()
    fixed_hex_tasks = [curriculum.sample_one(category="hex") for _ in range(4)]
    metrics, rollout, raster_batch, rewards = trainer.train_step(fixed_hex_tasks)

    # With 4 failed hex groups in 1 step: streak reaches 4 (>= 3), demos trigger on groups 3 & 4,
    # and streak MUST NOT reset to 0!
    assert trainer.cat_fail_streak["hex"] >= 3
    assert metrics.teacher_demos >= 1
    assert len(rollout.sequences) == 16
    assert raster_batch.valid.all().item() is True
    assert torch.isfinite(rewards).all().item() is True
    assert math.isfinite(metrics.entropy) and metrics.entropy > 0.0
    assert math.isfinite(metrics.policy_loss)
    assert not torch.equal(params_before, model.lm_head.weight.detach())

    # Dashboard & progress_grid smoke check
    showcase = build_showcase_tasks(max_dim=32)
    eval_res = evaluate_greedy_suite(model, tok, critic, stage_cfg, showcase, batch_size=16)
    assert 0.0 <= eval_res.success_rate <= 1.0
    row = evaluate_showcase_row(model, tok, critic, stage_cfg, showcase, step=1)
    grid_file = tmp_path / "progress_grid.png"
    render_progress_grid(showcase, [row], grid_file, max_dim=32)
    assert grid_file.exists()


def test_kl_anchor_with_mixed_length_rollouts_has_zero_nan_skips() -> None:
    """Regression test: activating KL reference model on mixed-length batches (12-token
    transparent + 20-token hex) must never produce (-inf - -inf) NaNs on padded positions.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)

    tok = PixchronTokenizer()
    stage_cfg = StageGrammarConfig.stage0(max_canvas_size=32, max_layers=4)
    curriculum = Stage0CanvasCurriculum(min_dim=2, max_dim=32, seed=7)
    critic = DeterministicStage0Critic()

    model = PixchronGenerator(PixchronModelConfig.tiny(vocab_size=tok.vocab_size)).to(device)
    trainer = GRPOTrainer(
        model=model,
        tokenizer=tok,
        critic=critic,
        stage_config=stage_cfg,
        grpo_config=GRPOConfig(
            prompts_per_step=4,
            group_size=4,
            kl_coef=0.01,
            ppo_epochs=2,
        ),
    )
    trainer.update_reference_anchor(model.state_dict())

    mixed_tasks = [
        curriculum.sample_one(category="transparent"),
        curriculum.sample_one(category="hex"),
        curriculum.sample_one(category="palette_alias"),
        curriculum.sample_one(category="named_color"),
    ]
    metrics, _, _, _ = trainer.train_step(mixed_tasks)
    assert metrics.nan_skips == 0
    assert trainer.nan_skips == 0
    assert math.isfinite(metrics.policy_loss)
    assert metrics.grad_norm > 0.0
