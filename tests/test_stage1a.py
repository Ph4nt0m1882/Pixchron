"""Unit tests for Stage 1A (3-rung shapes, BFS quadtree, IoU/hygiene/occlusion, PRM)."""

from __future__ import annotations

import math

import pytest
import torch

from pixchron.critics import DeterministicStage1ACritic
from pixchron.curriculum import (
    SHAPE_KINDS,
    SHAPE_SYNONYMS,
    ShapeTask,
    Stage1AMasteryCurriculum,
    encode_mask_to_bfs_quadtree,
    render_target_shape_mask,
    synthesize_stage1a_program,
    trace_program_fsm_masks,
)
from pixchron.model import PixchronGenerator, PixchronModelConfig, RolloutBatch
from pixchron.rasterizer import rasterize_batch
from pixchron.rl import GRPOConfig, GRPOTrainer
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


def test_all_26_canonical_shapes_and_rungs_compile_valid_quadtrees_and_pass_critic() -> None:
    assert len(SHAPE_KINDS) == 26
    # Verify "crown" / "couronne" is never used for `ring`
    for syn in SHAPE_SYNONYMS["ring"]:
        assert "crown" not in syn.lower()
        assert "couronne" not in syn.lower()

    stage_cfg = StageGrammarConfig.stage1a(max_canvas_size=64, max_quad_splits=96)
    critic = DeterministicStage1ACritic()
    curr = Stage1AMasteryCurriculum(seed=101)

    tasks: list[ShapeTask] = [curr.sample_one(rung=0) for _ in range(4)]
    for sk in SHAPE_KINDS:
        tasks.append(curr.sample_rung1(shape_kind=sk))
        tasks.append(curr.sample_rung2(shape_kind=sk))
        tasks.append(curr.sample_rung3(shape_kind=sk))

    seqs = [synthesize_stage1a_program(t, max_quad_splits=96) for t in tasks]
    for s in seqs:
        fmask = trace_program_fsm_masks(s, stage_cfg)
        assert fmask.shape == (len(s), DEFAULT_VOCAB.size)

    rb = rasterize_batch(seqs, max_layers=4)
    out = critic.evaluate(rb, tasks)
    assert out.components["success"].all().item() is True
    assert (out.components["iou"] >= 0.85).all().item() is True


def test_anti_lazy_occlusion_and_two_layer_discipline() -> None:
    """Critic must reject both flattened 1-layer renders and lazy-occlusion holes in Layer 0."""
    v = DEFAULT_VOCAB
    critic = DeterministicStage1ACritic()
    bg = (30, 50, 120, 255)
    fg = (240, 220, 60, 255)
    task = ShapeTask(
        prompt="On a 20x20 #1E3278 background, draw a circle",
        rung=2,
        shape_kind="circle",
        category="circle",
        target_width=20,
        target_height=20,
        bg_rgba=bg,
        fg_rgba=fg,
        expected_layers=2,
    )
    mask = render_target_shape_mask(task, 20, 20)

    # 1. Clean constructive 2-layer program (Layer 0 = full bg, Layer 1 = shape on C0)
    clean_seq = synthesize_stage1a_program(task)

    # 2. Lazy occlusion program: Layer 0 leaves transparent hole ~mask under Layer 1's shape!
    # Visually identical composite, but Layer 0 is corrupted -> must FAIL!
    lazy_seq = [
        v.tid(CANVAS_TOKEN),
        v.val_id(20),
        v.val_id(20),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids(bg),
        *v.rgba_to_hex_ids(fg),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_NORMAL_TOKEN),
        *encode_mask_to_bfs_quadtree(~mask, fg_slot=1, bg_slot=0),
        v.tid(END_LAYER_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_NORMAL_TOKEN),
        *encode_mask_to_bfs_quadtree(mask, fg_slot=2, bg_slot=0),
        v.tid(END_LAYER_TOKEN),
        v.tid(END_IMAGE_TOKEN),
    ]

    # 3. Flattened 1-layer program: bg + shape baked onto a single layer -> must FAIL!
    flat_1l_seq = [
        v.tid(CANVAS_TOKEN),
        v.val_id(20),
        v.val_id(20),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids(bg),
        *v.rgba_to_hex_ids(fg),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_NORMAL_TOKEN),
        *encode_mask_to_bfs_quadtree(mask, fg_slot=2, bg_slot=1),
        v.tid(END_LAYER_TOKEN),
        v.tid(END_IMAGE_TOKEN),
    ]

    rb = rasterize_batch([clean_seq, lazy_seq, flat_1l_seq], max_layers=4)
    out = critic.evaluate(rb, [task, task, task])

    assert out.components["success"].tolist() == [1.0, 0.0, 0.0]
    assert out.rewards[0] > out.rewards[1] + 0.6
    assert out.rewards[0] > out.rewards[2] + 1.0


def test_orphan_pixel_hygiene_penalty() -> None:
    critic = DeterministicStage1ACritic()
    curr = Stage1AMasteryCurriculum(seed=7)
    task = curr.sample_rung2(shape_kind="rectangle")
    clean_mask = render_target_shape_mask(task, task.target_width or 20, task.target_height or 20)

    # Inject 3 isolated 1px dust specks far from the centered rectangle
    noisy_mask = clean_mask.clone()
    noisy_mask[0, 0] = True
    noisy_mask[0, -1] = True
    noisy_mask[-1, 0] = True

    v = DEFAULT_VOCAB
    bg = task.bg_rgba or (20, 20, 20, 255)
    fg = (240, 240, 240, 255)

    def wrap_2l(m: torch.Tensor) -> list[int]:
        return [
            v.tid(CANVAS_TOKEN),
            v.val_id(m.shape[1]),
            v.val_id(m.shape[0]),
            v.tid(PALETTE_TOKEN),
            *v.rgba_to_hex_ids(bg),
            *v.rgba_to_hex_ids(fg),
            v.tid(END_PALETTE_TOKEN),
            v.tid(LAYER_TOKEN),
            v.tid(MODE_NORMAL_TOKEN),
            v.tid(QUAD_FULL_TOKEN),
            v.solid_id(1),
            v.tid(END_QUAD_TOKEN),
            v.tid(END_LAYER_TOKEN),
            v.tid(LAYER_TOKEN),
            v.tid(MODE_NORMAL_TOKEN),
            *encode_mask_to_bfs_quadtree(m, fg_slot=2, bg_slot=0),
            v.tid(END_LAYER_TOKEN),
            v.tid(END_IMAGE_TOKEN),
        ]

    rb = rasterize_batch([wrap_2l(clean_mask), wrap_2l(noisy_mask)], max_layers=4)
    out = critic.evaluate(rb, [task, task])
    assert out.components["bad_pixels"][0].item() == pytest.approx(0.0)
    assert out.components["bad_pixels"][1].item() >= 3.0
    assert out.components["hygiene_penalty"][1].item() < 0.0
    assert out.components["success"].tolist() == [1.0, 0.0]


def test_curriculum_hysteresis_advance_and_rollback() -> None:
    curr = Stage1AMasteryCurriculum(
        start_rung=1,
        advance_threshold=0.80,
        rollback_prior_threshold=0.62,
        grace_steps=400,
        seed=0,
    )
    assert curr.active_rung == 1

    # Below threshold -> stay on Rung 1
    assert curr.maybe_transition_rung(200, {1: 0.75, 2: 0.10, 3: 0.0}) is None
    assert curr.active_rung == 1

    # Cross 80% -> promote to Rung 2
    evt = curr.maybe_transition_rung(400, {1: 0.84, 2: 0.15, 3: 0.0})
    assert evt is not None and "PROMOTED" in evt
    assert curr.active_rung == 2

    # Inside grace window (step 600 < 400 + 400): even low scores do NOT yo-yo rollback!
    assert curr.maybe_transition_rung(600, {1: 0.55, 2: 0.15, 3: 0.0}) is None
    assert curr.active_rung == 2

    # Past plateau window (step 2000) with strong Rung 1 (97%): must NOT yo-yo rollback!
    assert curr.maybe_transition_rung(2000, {1: 0.97, 2: 0.12, 3: 0.0}) is None
    assert curr.active_rung == 2

    # Past grace window with forgotten Rung 1 (< 62%) -> clean rollback to Rung 1
    back_evt = curr.maybe_transition_rung(2200, {1: 0.55, 2: 0.30, 3: 0.0})
    assert back_evt is not None and "ROLLED_BACK" in back_evt
    assert curr.active_rung == 1


def test_per_quadrant_prm_rewards_boundary_split_over_premature_solid() -> None:
    v = DEFAULT_VOCAB
    critic = DeterministicStage1ACritic()
    curr = Stage1AMasteryCurriculum(seed=3)
    task = curr.sample_rung1(shape_kind="circle")

    # Good rollout: canonical split quadtree; Bad rollout: refuses to split root ([SOLID:C0])
    good_seq = synthesize_stage1a_program(task)
    bad_seq = [
        v.tid(CANVAS_TOKEN),
        v.val_id(20),
        v.val_id(20),
        v.tid(PALETTE_TOKEN),
        *v.rgba_to_hex_ids((220, 38, 38, 255)),
        v.tid(END_PALETTE_TOKEN),
        v.tid(LAYER_TOKEN),
        v.tid(MODE_NORMAL_TOKEN),
        v.tid(QUAD_FULL_TOKEN),
        v.solid_id(0),
        v.tid(END_QUAD_TOKEN),
        v.tid(END_LAYER_TOKEN),
        v.tid(END_IMAGE_TOKEN),
    ]

    max_len = max(len(good_seq), len(bad_seq))
    pad_s = lambda s: s + [0] * (max_len - len(s))  # noqa: E731
    gen_ids = torch.tensor([pad_s(good_seq), pad_s(bad_seq)], dtype=torch.long)
    gen_mask = torch.zeros_like(gen_ids, dtype=torch.bool)
    gen_mask[0, : len(good_seq)] = True
    gen_mask[1, : len(bad_seq)] = True

    rb = rasterize_batch([good_seq, bad_seq], max_layers=4)
    out = critic.evaluate(rb, [task, task])
    dummy_ro = RolloutBatch(
        full_ids=gen_ids,
        prompt_len=0,
        gen_ids=gen_ids,
        gen_mask=gen_mask,
        old_logprobs=torch.zeros_like(gen_ids, dtype=torch.float32),
        fsm_masks=torch.ones((2, max_len, v.size), dtype=torch.bool),
        key_padding_mask=gen_mask,
        sequences=[good_seq, bad_seq],
    )
    tok_adv = critic.compute_token_advantages(
        dummy_ro,
        rb,
        out,
        [task, task],
        group_size=2,
        vocab=v,
        global_weight=0.0,
    )
    # First quadtree decision right after [QUAD_FULL]
    root_idx = good_seq.index(v.tid(QUAD_FULL_TOKEN)) + 1
    assert tok_adv[0, root_idx].item() > 0.5  # [SPLIT] on mixed root rewarded
    assert tok_adv[1, root_idx].item() < -0.5  # Premature [SOLID:C0] penalized


def test_stage1a_grpo_step_end_to_end() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)

    tok = PixchronTokenizer()
    stage_cfg = StageGrammarConfig.stage1a(max_canvas_size=32, max_quad_splits=32)
    curr = Stage1AMasteryCurriculum(max_shape_dim=20, max_replay_dim=32, seed=11)
    critic = DeterministicStage1ACritic()
    model = PixchronGenerator(PixchronModelConfig.tiny(vocab_size=tok.vocab_size)).to(device)

    trainer = GRPOTrainer(
        model=model,
        tokenizer=tok,
        critic=critic,
        stage_config=stage_cfg,
        grpo_config=GRPOConfig(
            prompts_per_step=2,
            group_size=4,
            max_new_tokens=200,
            ppo_epochs=2,
        ),
        demo_synthesizer=lambda t, v: synthesize_stage1a_program(t, max_quad_splits=32, vocab=v),
    )

    tasks = [curr.sample_rung1("circle"), curr.sample_rung2("diamond")]
    metrics, rollout, rb, rewards = trainer.train_step(tasks)
    assert len(rollout.sequences) == 8
    assert rb.valid.all().item() is True
    assert metrics.nan_skips == 0
    assert math.isfinite(metrics.policy_loss)
    assert math.isfinite(metrics.iou)


def test_quad_in_mlp_kv_cache_matches_parallel_evaluate_rollout() -> None:
    """2D input conditioning must produce identical logprobs in KV-cache & parallel eval."""
    torch.manual_seed(123)
    tok = PixchronTokenizer()
    stage_cfg = StageGrammarConfig.stage1a(max_canvas_size=32, max_quad_splits=16)
    model = PixchronGenerator(PixchronModelConfig.tiny(vocab_size=tok.vocab_size)).eval()

    # Activate non-zero weights on quad_in_mlp so all 8/4 attention layers depend on 2D quad coords
    assert model.quad_in_mlp is not None
    torch.nn.init.normal_(model.quad_in_mlp[2].weight, mean=0.0, std=0.15)
    torch.nn.init.normal_(model.quad_in_mlp[2].bias, mean=0.0, std=0.05)

    prompts = [
        tok.encode_prompt("On a 16x24 #224488 background, draw a hollow diamond", add_bos=True),
        tok.encode_prompt("Draw a pixel art crescent", add_bos=True),
    ]
    ro = model.generate_with_fsm(
        prompts,
        stage_cfg,
        max_new_tokens=90,
        temperature=1.05,
        seed=77,
        vocab=tok.vocab,
    )
    with torch.no_grad():
        parallel_lp, _, _ = model.evaluate_rollout(ro, temperature=1.05)

    max_diff = (ro.old_logprobs - parallel_lp).abs().max().item()
    assert max_diff < 1e-4, f"KV-cache vs parallel 2D quad_in_mlp drift too high: {max_diff}"


def test_named_color_tolerance_and_anti_chameleon_penalty() -> None:
    """Named colors allow natural shades while #HEX stays strict and C2==C1 is penalized."""
    v = DEFAULT_VOCAB
    critic = DeterministicStage1ACritic()
    bg = (88, 38, 100, 255)
    tgt_green = (34, 160, 72, 255)
    shade_green = (34, 132, 72, 255)  # OKLab ~0.086 (valid "green" shade, too far for #HEX)

    named_task = ShapeTask(
        prompt="On a 20x20 #582664 background, draw a medium green circle in the center",
        rung=3,
        shape_kind="circle",
        category="circle",
        target_width=20,
        target_height=20,
        bg_rgba=bg,
        fg_rgba=tgt_green,
        expected_layers=2,
        fg_is_named=True,
    )
    hex_task = ShapeTask(
        prompt="On a 20x20 #582664 background, draw a medium #22A048 circle in the center",
        rung=3,
        shape_kind="circle",
        category="circle",
        target_width=20,
        target_height=20,
        bg_rgba=bg,
        fg_rgba=tgt_green,
        expected_layers=2,
        fg_is_named=False,
    )
    mask = render_target_shape_mask(named_task, 20, 20)

    def make_prog(c2: tuple[int, int, int, int]) -> list[int]:
        return [
            v.tid(CANVAS_TOKEN),
            v.val_id(20),
            v.val_id(20),
            v.tid(PALETTE_TOKEN),
            *v.rgba_to_hex_ids(bg),
            *v.rgba_to_hex_ids(c2),
            v.tid(END_PALETTE_TOKEN),
            v.tid(LAYER_TOKEN),
            v.tid(MODE_NORMAL_TOKEN),
            v.tid(QUAD_FULL_TOKEN),
            v.solid_id(1),
            v.tid(END_QUAD_TOKEN),
            v.tid(END_LAYER_TOKEN),
            v.tid(LAYER_TOKEN),
            v.tid(MODE_NORMAL_TOKEN),
            *encode_mask_to_bfs_quadtree(mask, fg_slot=2, bg_slot=0),
            v.tid(END_LAYER_TOKEN),
            v.tid(END_IMAGE_TOKEN),
        ]

    rb = rasterize_batch(
        [make_prog(shade_green), make_prog(shade_green), make_prog(bg)],
        max_layers=4,
    )
    out = critic.evaluate(rb, [named_task, hex_task, named_task])
    assert out.components["success"].tolist() == [1.0, 0.0, 0.0]
    assert out.rewards[0] > out.rewards[2] + 1.0  # Chameleon C2==C1 strongly penalized
