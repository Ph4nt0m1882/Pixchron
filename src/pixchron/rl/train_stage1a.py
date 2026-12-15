"""Stage 1A CLI: Freehand BFS Quadtree Shapes with 3-rung hysteresis curriculum & dashboard."""

from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

from pixchron.critics.geometric import DeterministicStage1ACritic
from pixchron.curriculum.stage1a_shapes import (
    SHAPE_KINDS,
    ShapeTask,
    Stage1AMasteryCurriculum,
    build_stage1a_eval_suites,
    build_stage1a_showcase_tasks,
    synthesize_stage1a_program,
)
from pixchron.model.generator import PixchronGenerator, PixchronModelConfig
from pixchron.rasterizer.export import export_sample, tensor_to_pil_rgba
from pixchron.rasterizer.renderer import parse_token_sequence, rasterize_batch, rasterize_program
from pixchron.rl.grpo import GRPOConfig, GRPOTrainer
from pixchron.tokenizer.fsm import StageGrammarConfig
from pixchron.tokenizer.grammar import PixchronVocab
from pixchron.tokenizer.tokenizer import PixchronTokenizer
from pixchron.tracking.mlflow_tracker import PixchronMLflowTracker


def _git_commit_hash() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "uncommitted"
    except Exception:
        return "no-git"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pixchron Stage 1A (Freehand Shapes)")
    parser.add_argument("--steps", type=int, default=30000, help="Max GRPO steps (0 = time-bound)")
    parser.add_argument(
        "--duration-hours",
        type=float,
        default=0.0,
        help="Optional wall-clock duration budget in hours",
    )
    parser.add_argument("--prompts-per-step", type=int, default=8, help="Unique prompts per step")
    parser.add_argument("--group-size", type=int, default=8, help="Rollouts per prompt")
    parser.add_argument(
        "--model-size",
        choices=("tiny", "small", "base"),
        default="small",
        help="Model architecture preset",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=Path("outputs/stage0_v3_fixed/checkpoints/best.pt"),
        help="Warm-start model weights from a graduated Stage 0 checkpoint",
    )
    parser.add_argument("--start-rung", type=int, default=1, help="Initial curriculum rung (1..3)")
    parser.add_argument("--advance-threshold", type=float, default=0.80, help="Rung promote score")
    parser.add_argument(
        "--rollback-threshold",
        type=float,
        default=0.62,
        help="Prior-rung minimum score before stepping back",
    )
    parser.add_argument("--max-shape-dim", type=int, default=32, help="Max W/H for shape tasks")
    parser.add_argument("--max-quad-splits", type=int, default=96, help="Max BFS splits per layer")
    parser.add_argument("--max-new-tokens", type=int, default=420, help="Max generated tokens")
    parser.add_argument("--temperature", type=float, default=1.05, help="Rollout temperature")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak AdamW learning rate")
    parser.add_argument("--min-lr", type=float, default=2e-5, help="Final cosine floor LR")
    parser.add_argument("--warmup-steps", type=int, default=150, help="Linear LR warmup steps")
    parser.add_argument("--entropy-coef", type=float, default=0.010, help="Initial entropy weight")
    parser.add_argument("--kl-coef", type=float, default=0.005, help="Anti-regression KL weight")
    parser.add_argument("--no-teacher-demos", action="store_true", help="Disable tutor demos")
    parser.add_argument("--teacher-demo-prob", type=float, default=0.30, help="Tutor demo prob")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 autocast")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable live MLflow logging")
    parser.add_argument("--mlflow-run-name", type=str, default=None, help="MLflow run name")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-every", type=int, default=20, help="Console log interval")
    parser.add_argument("--eval-every", type=int, default=200, help="Greedy multi-rung eval step")
    parser.add_argument("--export-every", type=int, default=400, help="PNG+JSON export interval")
    parser.add_argument("--save-every", type=int, default=200, help="Checkpoint save interval")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Resume full Stage 1A training state from checkpoint",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stage1a"),
        help="Directory for logs, dashboard, sample exports, and checkpoints",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target PyTorch device",
    )
    return parser.parse_args()


@torch.no_grad()
def evaluate_stage1a_suite(
    model: PixchronGenerator,
    tokenizer: PixchronTokenizer,
    critic: DeterministicStage1ACritic,
    stage_cfg: StageGrammarConfig,
    tasks: list[ShapeTask],
    *,
    max_new_tokens: int = 420,
    batch_size: int = 48,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run deterministic (`greedy=True`) evaluation on a Stage 1A task list."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    autocast_on = use_bf16 and device.type == "cuda"

    comp_lists: dict[str, list[torch.Tensor]] = {}
    rewards_list: list[torch.Tensor] = []

    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        prompts = [tokenizer.encode_prompt(t.prompt, add_bos=True) for t in chunk]
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=autocast_on,
        ):
            ro = model.generate_with_fsm(
                prompts,
                stage_cfg,
                max_new_tokens=max_new_tokens,
                greedy=True,
                vocab=tokenizer.vocab,
            )
        rb = rasterize_batch(
            ro.sequences,
            max_layers=stage_cfg.max_layers,
            vocab=tokenizer.vocab,
            device=device,
        )
        out = critic.evaluate(rb, chunk)
        rewards_list.append(out.rewards.detach().cpu())
        for k, v in out.components.items():
            comp_lists.setdefault(k, []).append(v.detach().cpu())

    if was_training:
        model.train()

    rewards = torch.cat(rewards_list, dim=0)
    comps = {k: torch.cat(vs, dim=0) for k, vs in comp_lists.items()}

    per_shape: dict[str, float] = {}
    for sk in SHAPE_KINDS:
        idxs = [i for i, t in enumerate(tasks) if t.shape_kind == sk]
        if idxs:
            idx_t = torch.tensor(idxs, dtype=torch.long)
            per_shape[sk] = float(comps["success"][idx_t].mean().item())

    return {
        "success": float(comps["success"].mean().item()),
        "iou": float(comps["iou"].mean().item()),
        "dim_exact": float(comps["dim_exact"].mean().item()),
        "layer_exact": float(comps["layer_exact"].mean().item()),
        "oklab": float(comps["oklab_score"].mean().item()),
        "reward": float(rewards.mean().item()),
        "per_shape": per_shape,
    }


def _render_pixel_tile(
    rgba_tensor: torch.Tensor,
    cell_px: int = 44,
    status_color: tuple[int, int, int] = (70, 150, 255),
) -> Image.Image:
    """Render an actual RGBA pixel-art image with Nearest-Neighbor scaling over a checkerboard."""
    tile = Image.new("RGBA", (cell_px, cell_px + 5), (28, 30, 36, 255))
    draw = ImageDraw.Draw(tile)
    inner = cell_px - 4
    for cy in range(0, inner, 4):
        for cx in range(0, inner, 4):
            sh = 196 if ((cx // 4 + cy // 4) & 1) == 0 else 148
            draw.rectangle(
                [2 + cx, 2 + cy, min(2 + inner - 1, 2 + cx + 3), min(2 + inner - 1, 2 + cy + 3)],
                fill=(sh, sh, sh, 255),
            )

    pil_img = tensor_to_pil_rgba(rgba_tensor)
    w, h = max(1, pil_img.width), max(1, pil_img.height)
    scale = min(inner / w, inner / h)
    disp_w = max(2, round(w * scale))
    disp_h = max(2, round(h * scale))
    scaled = pil_img.resize((disp_w, disp_h), resample=Image.Resampling.NEAREST)

    x0 = 2 + (inner - disp_w) // 2
    y0 = 2 + (inner - disp_h) // 2
    overlay = Image.new("RGBA", tile.size, (0, 0, 0, 0))
    overlay.paste(scaled, (x0, y0))
    tile = Image.alpha_composite(tile, overlay)

    draw = ImageDraw.Draw(tile)
    draw.rectangle([x0, y0, x0 + disp_w - 1, y0 + disp_h - 1], outline=(18, 18, 22, 220))
    draw.rectangle([2, cell_px + 1, cell_px - 3, cell_px + 3], fill=(*status_color, 255))
    return tile


@torch.no_grad()
def update_stage1a_progress_grid(
    model: PixchronGenerator,
    tokenizer: PixchronTokenizer,
    critic: DeterministicStage1ACritic,
    stage_cfg: StageGrammarConfig,
    showcase_tasks: list[ShapeTask],
    target_tiles: list[Image.Image],
    row_images: list[list[Image.Image]],
    output_path: Path,
    *,
    max_new_tokens: int = 420,
    use_bf16: bool = True,
    max_rows: int = 30,
) -> None:
    """Append a row of actual Nearest-Neighbor rendered pixel-art predictions to `progress_grid`."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    prompts = [tokenizer.encode_prompt(t.prompt, add_bos=True) for t in showcase_tasks]
    with torch.amp.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=(use_bf16 and device.type == "cuda"),
    ):
        ro = model.generate_with_fsm(
            prompts,
            stage_cfg,
            max_new_tokens=max_new_tokens,
            greedy=True,
            vocab=tokenizer.vocab,
        )
    rb = rasterize_batch(
        ro.sequences,
        max_layers=stage_cfg.max_layers,
        vocab=tokenizer.vocab,
        device=device,
    )
    out = critic.evaluate(rb, showcase_tasks)
    if was_training:
        model.train()

    succ = out.components["success"].detach().cpu().tolist()
    ious = out.components["iou"].detach().cpu().tolist()

    cur_row: list[Image.Image] = []
    for i, seq in enumerate(ro.sequences):
        prog = parse_token_sequence(seq, vocab=tokenizer.vocab)
        img = rasterize_program(prog, device="cpu")
        if succ[i] > 0.5:
            bar = (46, 204, 113)  # Green = full success
        elif ious[i] >= 0.55:
            bar = (241, 196, 15)  # Amber = recognizable shape, refining details/color
        else:
            bar = (231, 76, 60)  # Red = miss
        cur_row.append(_render_pixel_tile(img.composite_rgba, status_color=bar))
    row_images.append(cur_row)

    selected = (
        row_images
        if len(row_images) <= max_rows
        else (row_images[:2] + row_images[-(max_rows - 2) :])
    )
    cell_w, cell_h = target_tiles[0].size
    gap = 4
    cols = len(target_tiles)
    total_rows = 1 + len(selected)
    canvas = Image.new(
        "RGBA",
        (gap + cols * (cell_w + gap), gap + total_rows * (cell_h + gap) + 4),
        (20, 22, 26, 255),
    )
    for c, tile in enumerate(target_tiles):
        canvas.paste(tile, (gap + c * (cell_w + gap), gap))
    for r_idx, r_tiles in enumerate(selected, start=1):
        y = gap + r_idx * (cell_h + gap) + 4
        for c, tile in enumerate(r_tiles):
            canvas.paste(tile, (gap + c * (cell_w + gap), y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def _fmt_dur(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, s2 = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{s2:02d}s"


def _write_stage1a_summary(
    path: Path,
    *,
    status: str,
    git_commit: str,
    elapsed_sec: float,
    eta_sec: float | None,
    curriculum: Stage1AMasteryCurriculum,
    metrics: Any,
    best_step: int,
    best_composite: float,
    best_evals: dict[int, dict[str, Any]],
    latest_evals: dict[int, dict[str, Any]],
    shape_weights: dict[str, float],
    total_demos: int,
    eval_history: list[dict[str, Any]],
) -> None:
    lines = [
        "# Pixchron Stage 1A — Freehand Geometric Shapes Summary",
        "",
        (
            f"- **Status:** `{status}` | **Active Curriculum Rung:** "
            f"**`Rung {curriculum.active_rung} / 3`**"
        ),
        f"- **Git Commit:** `{git_commit}`",
        f"- **Elapsed:** `{_fmt_dur(elapsed_sec)}`"
        + (f" | **Remaining ETA:** `{_fmt_dur(eta_sec)}`" if eta_sec is not None else ""),
        (
            f"- **Current Step:** `{metrics.step}` (`{metrics.rollouts_per_sec:.0f}` rollouts/s, "
            f"avg `{metrics.avg_gen_tokens:.0f}` tokens/rollout)"
        ),
        (
            f"- **Best Checkpoint (`best.pt`):** step `{best_step}` "
            f"(composite greedy `{best_composite:.1%}`)"
        ),
        "",
    ]

    if latest_evals:
        lines.extend(
            [
                "## 1. Multi-Rung Greedy Benchmark (`temperature = 0`)",
                "",
                (
                    "| Rung | Description | Latest Success | Latest IoU | Latest Layers OK | "
                    "Best Success (`best.pt`) | Best IoU |"
                ),
                "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        descs = {
            0: "Stage 0 Replay (Flat/Alpha/Aliases)",
            1: "Rung 1: Standard Shape (1 Layer)",
            2: "Rung 2: Shape + Bg + WxH (2 Layers)",
            3: "Rung 3: Color + Size + Pos + Bg + WxH",
        }
        for r in (0, 1, 2, 3):
            le = latest_evals.get(r, {})
            be = best_evals.get(r, le)
            lines.append(
                f"| **Rung {r}** | {descs[r]} | `{le.get('success', 0.0):.1%}` | "
                f"`{le.get('iou', 0.0):.3f}` | `{le.get('layer_exact', 0.0):.1%}` | "
                f"**`{be.get('success', 0.0):.1%}`** | `{be.get('iou', 0.0):.3f}` |"
            )
        lines.append("")

        active_be = best_evals.get(curriculum.active_rung, {})
        if active_be.get("per_shape"):
            ps = " | ".join(f"`{k}={v:.0%}`" for k, v in active_be["per_shape"].items())
            lines.extend([f"- **Per-Shape Success on Active Rung (`best.pt`):** {ps}", ""])

    if curriculum.transitions:
        lines.extend(["## 2. Curriculum Ladder Transitions (Advance / Rollback)", ""])
        for tr in curriculum.transitions[-10:]:
            lines.append(f"- Step `{tr['step']}`: `{tr['reason']}`")
        lines.append("")

    w_str = ", ".join(f"`{k}={v:.0%}`" for k, v in shape_weights.items())
    lines.extend(
        [
            "## 3. Latest RL Diagnostics",
            "",
            (
                f"- **Student Rollout IoU:** `{metrics.iou:.3f}` | "
                f"**Rollout Success:** `{metrics.success_rate:.1%}`"
            ),
            (
                f"- **Policy Entropy:** `H = {metrics.entropy:.3f}` "
                f"(`entropy_coef = {metrics.entropy_coef:.5f}`) | **LR:** `{metrics.lr:.2e}`"
            ),
            (
                f"- **Pointer Copy Gate Mean:** `{metrics.copy_gate_mean:.1%}` | "
                f"**Avg Layers:** `{metrics.avg_layers:.2f}`"
            ),
            f"- **Adaptive Shape Focus:** {w_str}",
            f"- **Tutor Demos Injected:** `{total_demos}` | **NaN Skips:** `{metrics.nan_skips}`",
            "",
        ]
    )

    if eval_history:
        lines.extend(
            [
                "## 4. Evaluation Trajectory",
                "",
                (
                    "| Step | Active Rung | Replay S0 | Rung 1 | Rung 2 | Rung 3 | "
                    "R1 IoU | R2 IoU | R3 IoU |"
                ),
                "| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in eval_history[-25:]:
            lines.append(
                f"| `{row['step']}` | `{row['active_rung']}` | `{row['r0']:.1%}` | "
                f"`{row['r1']:.1%}` | `{row['r2']:.1%}` | `{row['r3']:.1%}` | "
                f"`{row['r1_iou']:.3f}` | `{row['r2_iou']:.3f}` | `{row['r3_iou']:.3f}` |"
            )
        lines.append("")

    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)


def _save_ckpt(
    path: Path,
    model: PixchronGenerator,
    trainer: GRPOTrainer,
    curriculum: Stage1AMasteryCurriculum,
    model_size: str,
    best_composite: float,
    best_step: int,
    elapsed_sec: float,
    total_demos: int,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "stage": "stage1a",
            "step": trainer.global_step,
            "model_size": model_size,
            "model_config": asdict(model.config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "best_composite": best_composite,
            "best_step": best_step,
            "elapsed_sec": elapsed_sec,
            "total_teacher_demos": total_demos,
            "trainer_state": {
                "entropy_coef": trainer.entropy_coef,
                "progress_success_ema": trainer.progress_success_ema,
                "cat_fail_streak": dict(trainer.cat_fail_streak),
                "nan_skips": trainer.nan_skips,
            },
            "curriculum_state": {
                "active_rung": curriculum.active_rung,
                "rung_entered_step": curriculum.rung_entered_step,
                "transitions": list(curriculum.transitions),
                "category_ema": dict(curriculum.category_ema),
                "shape_weights": list(curriculum.shape_weights),
            },
            "extra": extra or {},
        },
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.output_dir / "checkpoints"
    metrics_path = args.output_dir / "metrics.jsonl"
    eval_metrics_path = args.output_dir / "eval_metrics.jsonl"
    summary_path = args.output_dir / "summary.md"
    grid_path = args.output_dir / "progress_grid.png"

    git_commit = _git_commit_hash()
    tokenizer = PixchronTokenizer()
    stage_cfg = StageGrammarConfig.stage1a(
        max_canvas_size=64,
        max_ops_per_layer=1,
        max_quad_splits=args.max_quad_splits,
    )
    curriculum = Stage1AMasteryCurriculum(
        max_shape_dim=args.max_shape_dim,
        start_rung=args.start_rung,
        advance_threshold=args.advance_threshold,
        rollback_prior_threshold=args.rollback_threshold,
        seed=args.seed,
    )
    critic = DeterministicStage1ACritic()

    eval_suites = build_stage1a_eval_suites(per_shape=3, replay_count=40, seed=2027)
    showcase_tasks = build_stage1a_showcase_tasks(seed=31415)
    target_tiles: list[Image.Image] = []
    for st in showcase_tasks:
        gt_seq = synthesize_stage1a_program(
            st,
            max_quad_splits=args.max_quad_splits,
            vocab=tokenizer.vocab,
        )
        gt_prog = parse_token_sequence(gt_seq, vocab=tokenizer.vocab)
        gt_img = rasterize_program(gt_prog, device="cpu")
        target_tiles.append(_render_pixel_tile(gt_img.composite_rgba, status_color=(70, 150, 255)))
    row_images: list[list[Image.Image]] = []

    model_cfg = {
        "tiny": PixchronModelConfig.tiny,
        "small": PixchronModelConfig.small,
        "base": PixchronModelConfig.base,
    }[args.model_size](vocab_size=tokenizer.vocab_size)
    model = PixchronGenerator(model_cfg).to(device)

    # Warm-start from Stage 0/1A `best.pt` (`strict=False` supports new quad_pos_mlp)
    warm_started_state: dict[str, torch.Tensor] | None = None
    if (args.resume is None or not args.resume.exists()) and args.init_from.exists():
        s0_ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        if s0_ckpt.get("model_config", {}).get("d_model") == model_cfg.d_model:
            missing, unexpected = model.load_state_dict(
                s0_ckpt["model_state_dict"], strict=False
            )
            warm_started_state = {
                k: v.detach().clone() for k, v in model.state_dict().items()
            }
            print(
                f"[Pixchron Stage 1A] Warm-started from {args.init_from} "
                f"(new keys={len(missing)}, ignored={len(unexpected)})",
                flush=True,
            )

    def _demo_fn(task: ShapeTask, vocab: PixchronVocab) -> list[int]:
        return synthesize_stage1a_program(
            task,
            max_quad_splits=args.max_quad_splits,
            vocab=vocab,
        )

    est_total = args.steps if args.steps > 0 else 40000
    grpo_cfg = GRPOConfig(
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        warmup_steps=args.warmup_steps,
        total_steps=est_total,
        entropy_coef=args.entropy_coef,
        enable_teacher_demos=not args.no_teacher_demos,
        teacher_demo_prob=args.teacher_demo_prob,
        kl_coef=args.kl_coef,
        use_bf16=not args.no_bf16,
    )
    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        critic=critic,
        stage_config=stage_cfg,
        grpo_config=grpo_cfg,
        demo_synthesizer=_demo_fn,
        seed=args.seed,
    )
    if warm_started_state is not None and args.kl_coef > 0.0:
        # Initially protect Stage 0 replay; step 1 greedy eval immediately updates protected rungs
        trainer.update_reference_anchor(warm_started_state, protected_rungs={0})

    run_config_payload = {
        "git_commit": git_commit,
        "cli_args": {
            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
        },
        "model_config": asdict(model_cfg),
        "grpo_config": asdict(grpo_cfg),
        "num_shapes": len(SHAPE_KINDS),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(run_config_payload, indent=2),
        encoding="utf-8",
    )

    mlflow_tracker = PixchronMLflowTracker(
        run_name=args.mlflow_run_name or args.output_dir.name,
        tags={"stage": "stage1a", "git_commit": git_commit, "num_shapes": str(len(SHAPE_KINDS))},
        enabled=not args.no_mlflow,
    )
    if mlflow_tracker.enabled:
        mlflow_tracker.log_params(run_config_payload)
        print(f"[MLflow] Live tracking active -> {mlflow_tracker.run_url}", flush=True)

    best_composite = -1.0
    best_step = 0
    best_evals: dict[int, dict[str, Any]] = {}
    latest_evals: dict[int, dict[str, Any]] = {}
    graduated_saved = False
    elapsed_offset = 0.0
    total_demos = 0
    eval_history: list[dict[str, Any]] = []

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        trainer.global_step = int(ckpt.get("step", 0))
        best_composite = float(ckpt.get("best_composite", -1.0))
        best_step = int(ckpt.get("best_step", trainer.global_step))
        elapsed_offset = float(ckpt.get("elapsed_sec", 0.0))
        total_demos = int(ckpt.get("total_teacher_demos", 0))
        ts = ckpt.get("trainer_state", {})
        trainer.entropy_coef = float(ts.get("entropy_coef", trainer.entropy_coef))
        trainer.progress_success_ema = float(ts.get("progress_success_ema", 0.0))
        trainer.cat_fail_streak.update(ts.get("cat_fail_streak", {}))
        trainer.nan_skips = int(ts.get("nan_skips", 0))
        cs = ckpt.get("curriculum_state", {})
        curriculum.active_rung = int(cs.get("active_rung", curriculum.active_rung))
        curriculum.rung_entered_step = int(cs.get("rung_entered_step", 0))
        curriculum.transitions = list(cs.get("transitions", []))
        curriculum.category_ema.update(cs.get("category_ema", {}))
        if "shape_weights" in cs:
            curriculum.shape_weights = list(cs["shape_weights"])
        print(
            f"[Pixchron Stage 1A] Resumed from {args.resume} at step {trainer.global_step} "
            f"(rung={curriculum.active_rung})",
            flush=True,
        )

    stop_requested = False

    def _on_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[Pixchron Stage 1A] Signal {signum} received, saving latest.pt...", flush=True)

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    budget_sec = args.duration_hours * 3600.0 if args.duration_hours > 0.0 else 0.0
    t_start = time.perf_counter()

    n_roll = args.prompts_per_step * args.group_size
    print(
        f"[Pixchron Stage 1A] commit={git_commit} | device={device} | model={args.model_size} "
        f"({model.num_parameters() / 1e6:.2f}M) | rollouts/step={n_roll} | "
        f"start_rung={curriculum.active_rung} | steps={args.steps or 'inf'} | "
        f"duration_h={args.duration_hours or 'none'} | out={args.output_dir}",
        flush=True,
    )

    succ_win: deque[float] = deque(maxlen=25)
    start_step = trainer.global_step
    last_metrics = None

    while True:
        elapsed_total = elapsed_offset + (time.perf_counter() - t_start)
        if stop_requested:
            break
        if args.steps > 0 and (trainer.global_step - start_step) >= args.steps:
            break
        if budget_sec > 0.0 and elapsed_total >= budget_sec:
            print(
                f"[Pixchron Stage 1A] Reached duration budget ({args.duration_hours:.2f}h) "
                f"at step {trainer.global_step}.",
                flush=True,
            )
            break

        if budget_sec > 0.0 and trainer.global_step > start_step + 25:
            sess_dt = max(1.0, time.perf_counter() - t_start)
            sps = (trainer.global_step - start_step) / sess_dt
            rem = max(0.0, budget_sec - elapsed_total)
            trainer.cfg.total_steps = max(
                trainer.global_step + 1,
                int(math.ceil(trainer.global_step + rem * sps)),
            )

        tasks = curriculum.sample_batch(args.prompts_per_step)
        metrics, rollout, raster_batch, rewards = trainer.train_step(tasks)
        last_metrics = metrics
        step = metrics.step
        total_demos += metrics.teacher_demos

        # Update adaptive shape focus strictly from active-rung tasks (no R1 dilution)
        r_prefix = f"r{curriculum.active_rung}:"
        active_cat_succ = {
            k[len(r_prefix) :]: v
            for k, v in metrics.rung_category_success.items()
            if k.startswith(r_prefix)
        }
        shape_weights = curriculum.update_adaptive_weights(active_cat_succ)

        succ_win.append(metrics.success_rate)
        ma25 = sum(succ_win) / len(succ_win)
        elapsed_total = elapsed_offset + (time.perf_counter() - t_start)

        with metrics_path.open("a", encoding="utf-8") as fh:
            row = asdict(metrics)
            row["active_rung"] = curriculum.active_rung
            row["ma25_success"] = ma25
            row["elapsed_sec"] = round(elapsed_total, 2)
            fh.write(json.dumps(row) + "\n")

        is_last = args.steps > 0 and step == start_step + args.steps
        if step == 1 or step % args.log_every == 0 or is_last:
            print(
                f"step={step:5d} [R{curriculum.active_rung}] | r={metrics.reward_mean:+.3f} | "
                f"iou={metrics.iou:.3f} | ok={metrics.oklab_score:.3f} | "
                f"1-2L={metrics.layer_exact:4.0%} | succ={metrics.success_rate:5.1%} "
                f"(ma25={ma25:5.1%}) | H={metrics.entropy:.2f} | "
                f"tok={metrics.avg_gen_tokens:3.0f} | dm={metrics.teacher_demos} | "
                f"{metrics.rollouts_per_sec:4.0f} r/s",
                flush=True,
            )
            mlflow_tracker.log_metrics(
                {
                    "train/reward_mean": metrics.reward_mean,
                    "train/iou": metrics.iou,
                    "train/oklab_score": metrics.oklab_score,
                    "train/success_rate": metrics.success_rate,
                    "train/ma25_success": ma25,
                    "train/layer_exact": metrics.layer_exact,
                    "train/dim_exact": metrics.dim_exact,
                    "train/entropy": metrics.entropy,
                    "train/entropy_coef": metrics.entropy_coef,
                    "train/lr": metrics.lr,
                    "train/copy_gate_mean": metrics.copy_gate_mean,
                    "train/avg_gen_tokens": metrics.avg_gen_tokens,
                    "train/active_rung": float(curriculum.active_rung),
                    "train/teacher_demos": float(metrics.teacher_demos),
                    "train/nan_skips": float(metrics.nan_skips),
                },
                step=step,
            )

        if args.eval_every > 0 and (step == 1 or step % args.eval_every == 0 or is_last):
            cur_evals: dict[int, dict[str, Any]] = {}
            for r_id, suite in eval_suites.items():
                cur_evals[r_id] = evaluate_stage1a_suite(
                    model,
                    tokenizer,
                    critic,
                    stage_cfg,
                    suite,
                    max_new_tokens=args.max_new_tokens,
                    use_bf16=not args.no_bf16,
                )
            latest_evals = cur_evals

            rung_scores = {r_id: cur_evals[r_id]["success"] for r_id in (0, 1, 2, 3)}
            transition_msg = curriculum.maybe_transition_rung(step, rung_scores)
            if transition_msg is not None:
                print(f"  >>> [CURRICULUM step={step}] {transition_msg} <<<", flush=True)

            # Progressive mastery score across unlocked rungs (0..active_rung) + IoU tie-breaker
            unlocked = list(range(0, curriculum.active_rung + 1))
            mean_unlocked = sum(rung_scores[r_id] for r_id in unlocked) / len(unlocked)
            active_iou = cur_evals[curriculum.active_rung]["iou"]
            # Offset by (active_rung - 1) * 0.25 so higher unlocked rungs rank above lower rungs
            composite = (
                0.25 * (curriculum.active_rung - 1)
                + 0.85 * mean_unlocked
                + 0.15 * active_iou
            )
            is_best = composite > best_composite
            if is_best:
                best_composite = composite
                best_step = step
                best_evals = cur_evals
                _save_ckpt(
                    ckpt_dir / "best.pt",
                    model,
                    trainer,
                    curriculum,
                    args.model_size,
                    best_composite,
                    best_step,
                    elapsed_total,
                    total_demos,
                    extra={"evals": cur_evals},
                )
                protected = {r_id for r_id, sc in rung_scores.items() if sc >= 0.85}
                if protected:
                    trainer.update_reference_anchor(
                        model.state_dict(),
                        protected_rungs=protected,
                    )
                elif mean_unlocked >= grpo_cfg.kl_activate_threshold:
                    trainer.update_reference_anchor(
                        model.state_dict(),
                        protected_rungs=set(range(0, curriculum.active_rung)),
                    )

            if (
                not graduated_saved
                and curriculum.active_rung == 3
                and rung_scores[1] >= 0.85
                and rung_scores[2] >= 0.85
                and rung_scores[3] >= 0.85
            ):
                graduated_saved = True
                _save_ckpt(
                    ckpt_dir / "graduated_stage1a.pt",
                    model,
                    trainer,
                    curriculum,
                    args.model_size,
                    best_composite,
                    best_step,
                    elapsed_total,
                    total_demos,
                    extra={"evals": cur_evals},
                )
                print(
                    f"  >>> [GRADUATED STAGE 1A at step={step}] "
                    f"R1={rung_scores[1]:.1%} R2={rung_scores[2]:.1%} R3={rung_scores[3]:.1%}! <<<",
                    flush=True,
                )

            tag = " *NEW BEST*" if is_best else ""
            print(
                f"  [EVAL step={step:5d} active=R{curriculum.active_rung}] "
                f"S0={rung_scores[0]:4.0%} | "
                f"R1={rung_scores[1]:5.1%} (iou={cur_evals[1]['iou']:.3f}) | "
                f"R2={rung_scores[2]:5.1%} (iou={cur_evals[2]['iou']:.3f}) | "
                f"R3={rung_scores[3]:5.1%} (iou={cur_evals[3]['iou']:.3f}) | "
                f"comp={composite:5.1%}{tag}",
                flush=True,
            )

            ev_row = {
                "step": step,
                "elapsed_sec": round(elapsed_total, 2),
                "active_rung": curriculum.active_rung,
                "r0": rung_scores[0],
                "r1": rung_scores[1],
                "r2": rung_scores[2],
                "r3": rung_scores[3],
                "r1_iou": cur_evals[1]["iou"],
                "r2_iou": cur_evals[2]["iou"],
                "r3_iou": cur_evals[3]["iou"],
                "composite": composite,
            }
            eval_history.append(ev_row)
            with eval_metrics_path.open("a", encoding="utf-8") as efh:
                efh.write(json.dumps(ev_row) + "\n")

            update_stage1a_progress_grid(
                model,
                tokenizer,
                critic,
                stage_cfg,
                showcase_tasks,
                target_tiles,
                row_images,
                grid_path,
                max_new_tokens=args.max_new_tokens,
                use_bf16=not args.no_bf16,
            )

            eta_sec: float | None = None
            if budget_sec > 0.0:
                eta_sec = max(0.0, budget_sec - elapsed_total)
            elif args.steps > 0 and step > start_step:
                rate = (step - start_step) / max(1e-3, time.perf_counter() - t_start)
                eta_sec = max(0.0, (start_step + args.steps - step) / max(1e-6, rate))

            _write_stage1a_summary(
                summary_path,
                status="RUNNING",
                git_commit=git_commit,
                elapsed_sec=elapsed_total,
                eta_sec=eta_sec,
                curriculum=curriculum,
                metrics=metrics,
                best_step=best_step,
                best_composite=best_composite,
                best_evals=best_evals or cur_evals,
                latest_evals=latest_evals,
                shape_weights=shape_weights,
                total_demos=total_demos,
                eval_history=eval_history,
            )
            mlflow_tracker.log_metrics(
                {
                    "eval/r0_replay": rung_scores[0],
                    "eval/r1_success": rung_scores[1],
                    "eval/r2_success": rung_scores[2],
                    "eval/r3_success": rung_scores[3],
                    "eval/r1_iou": cur_evals[1]["iou"],
                    "eval/r2_iou": cur_evals[2]["iou"],
                    "eval/r3_iou": cur_evals[3]["iou"],
                    "eval/composite": composite,
                    "eval/active_rung": float(curriculum.active_rung),
                },
                step=step,
            )
            mlflow_tracker.log_artifact(summary_path)
            mlflow_tracker.log_artifact(grid_path)

        if args.export_every > 0 and step % args.export_every == 0:
            best_idx = int(rewards.argmax().item())
            best_prog = raster_batch.programs[best_idx]
            best_img = rasterize_program(best_prog, device="cpu")
            best_task = tasks[best_idx // args.group_size]
            export_sample(
                best_img,
                output_dir=args.output_dir / f"step_{step:05d}",
                stem="best_rollout",
                prompt=best_task.prompt,
                tokens=tokenizer.decode_tokens(rollout.sequences[best_idx]),
                metrics={
                    "step": step,
                    "active_rung": curriculum.active_rung,
                    "task_rung": best_task.rung,
                    "shape_kind": best_task.shape_kind,
                    "reward": float(rewards[best_idx].item()),
                    "batch_iou": metrics.iou,
                    "batch_success": metrics.success_rate,
                },
            )

        if args.save_every > 0 and step % args.save_every == 0:
            _save_ckpt(
                ckpt_dir / "latest.pt",
                model,
                trainer,
                curriculum,
                args.model_size,
                best_composite,
                best_step,
                elapsed_total,
                total_demos,
            )

    elapsed_final = elapsed_offset + (time.perf_counter() - t_start)
    _save_ckpt(
        ckpt_dir / "latest.pt",
        model,
        trainer,
        curriculum,
        args.model_size,
        best_composite,
        best_step,
        elapsed_final,
        total_demos,
    )
    if last_metrics is not None:
        _write_stage1a_summary(
            summary_path,
            status="STOPPED_BY_SIGNAL" if stop_requested else "COMPLETED",
            git_commit=git_commit,
            elapsed_sec=elapsed_final,
            eta_sec=0.0,
            curriculum=curriculum,
            metrics=last_metrics,
            best_step=best_step,
            best_composite=best_composite,
            best_evals=best_evals or latest_evals,
            latest_evals=latest_evals,
            shape_weights=dict(zip(SHAPE_KINDS, curriculum.shape_weights, strict=True)),
            total_demos=total_demos,
            eval_history=eval_history,
        )
    mlflow_tracker.log_artifact(summary_path)
    mlflow_tracker.log_artifact(grid_path)
    mlflow_tracker.log_artifact(args.output_dir / "config.json")
    if (ckpt_dir / "best.pt").exists():
        mlflow_tracker.log_artifact(ckpt_dir / "best.pt", artifact_path="checkpoints")
    if (ckpt_dir / "graduated_stage1a.pt").exists():
        mlflow_tracker.log_artifact(
            ckpt_dir / "graduated_stage1a.pt", artifact_path="checkpoints"
        )
    mlflow_tracker.end(status="FINISHED")
    print(
        f"[Pixchron Stage 1A] Finished at step {trainer.global_step} "
        f"(active_rung=R{curriculum.active_rung}, best_comp={best_composite:.2%}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
