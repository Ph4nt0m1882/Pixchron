"""Greedy ID/OOD evaluation benchmarks, visual `progress_grid.png`, and live `summary.md`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

from pixchron.critics.base import BaseCritic
from pixchron.curriculum.stage0_canvas import CATEGORIES, CanvasTask
from pixchron.model.generator import PixchronGenerator
from pixchron.rasterizer.renderer import parse_token_sequence, rasterize_batch
from pixchron.tokenizer.fsm import StageGrammarConfig
from pixchron.tokenizer.tokenizer import PixchronTokenizer


@dataclass
class SuiteEvalResult:
    """Aggregated deterministic (`greedy=True`) evaluation metrics on a fixed task suite."""

    name: str
    num_tasks: int
    success_rate: float
    dim_exact: float
    w_exact: float
    h_exact: float
    oklab_score: float
    rgba_hi_exact: float
    rgba_lo_exact: float
    layer_exact: float
    reward_mean: float
    per_category: dict[str, dict[str, float]]


@torch.no_grad()
def evaluate_greedy_suite(
    model: PixchronGenerator,
    tokenizer: PixchronTokenizer,
    critic: BaseCritic,
    stage_config: StageGrammarConfig,
    tasks: list[CanvasTask],
    *,
    name: str = "id_eval",
    batch_size: int = 128,
    use_bf16: bool = True,
) -> SuiteEvalResult:
    """Evaluate `model` deterministically (`greedy=True`) on `tasks`."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    autocast_on = use_bf16 and device.type == "cuda"

    all_rewards: list[torch.Tensor] = []
    comp_lists: dict[str, list[torch.Tensor]] = {}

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
                stage_config,
                max_new_tokens=68,
                greedy=True,
                vocab=tokenizer.vocab,
            )
        rb = rasterize_batch(
            ro.sequences,
            max_layers=stage_config.max_layers,
            vocab=tokenizer.vocab,
            device=device,
        )
        out = critic.evaluate(rb, chunk)
        all_rewards.append(out.rewards.detach().cpu())
        for k, val in out.components.items():
            comp_lists.setdefault(k, []).append(val.detach().cpu())

    if was_training:
        model.train()

    rewards = torch.cat(all_rewards, dim=0)
    comps = {k: torch.cat(vs, dim=0) for k, vs in comp_lists.items()}

    per_cat: dict[str, dict[str, float]] = {}
    for cat in CATEGORIES:
        idxs = [i for i, t in enumerate(tasks) if t.category == cat]
        if not idxs:
            continue
        idx_t = torch.tensor(idxs, dtype=torch.long)
        per_cat[cat] = {
            "success": float(comps["success"][idx_t].mean().item()),
            "dim_exact": float(comps["dim_exact"][idx_t].mean().item()),
            "oklab_score": float(comps["oklab_score"][idx_t].mean().item()),
            "rgba_hi_exact": float(comps["rgba_hi_exact"][idx_t].mean().item()),
            "rgba_lo_exact": float(comps["rgba_lo_exact"][idx_t].mean().item()),
        }

    return SuiteEvalResult(
        name=name,
        num_tasks=len(tasks),
        success_rate=float(comps["success"].mean().item()),
        dim_exact=float(comps["dim_exact"].mean().item()),
        w_exact=float(comps["w_exact"].mean().item()),
        h_exact=float(comps["h_exact"].mean().item()),
        oklab_score=float(comps["oklab_score"].mean().item()),
        rgba_hi_exact=float(comps["rgba_hi_exact"].mean().item()),
        rgba_lo_exact=float(comps["rgba_lo_exact"].mean().item()),
        layer_exact=float(comps["layer_exact"].mean().item()),
        reward_mean=float(rewards.mean().item()),
        per_category=per_cat,
    )


def _draw_swatch_cell(
    width: int,
    height: int,
    rgba: tuple[int, int, int, int],
    *,
    max_dim: int = 64,
    cell_px: int = 36,
    status_color: tuple[int, int, int] | None = None,
) -> Image.Image:
    """Render a proportional W x H pixel canvas swatch over a neutral checkerboard cell."""
    cell = Image.new("RGBA", (cell_px, cell_px + 5), (30, 32, 38, 255))
    draw = ImageDraw.Draw(cell)

    # Checkerboard inside 2px inset box (32x32 inner viewport)
    inner = cell_px - 4
    for cy in range(0, inner, 4):
        for cx in range(0, inner, 4):
            shade = 196 if ((cx // 4 + cy // 4) & 1) == 0 else 148
            draw.rectangle(
                [2 + cx, 2 + cy, min(2 + inner - 1, 2 + cx + 3), min(2 + inner - 1, 2 + cy + 3)],
                fill=(shade, shade, shade, 255),
            )

    # Proportional canvas rectangle inside `inner x inner`
    w_clamped = max(1, min(max_dim, width))
    h_clamped = max(1, min(max_dim, height))
    box_w = max(3, round(inner * (w_clamped / max_dim)))
    box_h = max(3, round(inner * (h_clamped / max_dim)))
    x0 = 2 + (inner - box_w) // 2
    y0 = 2 + (inner - box_h) // 2

    overlay = Image.new("RGBA", cell.size, (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    odraw.rectangle([x0, y0, x0 + box_w - 1, y0 + box_h - 1], fill=rgba)
    cell = Image.alpha_composite(cell, overlay)

    draw = ImageDraw.Draw(cell)
    draw.rectangle([x0, y0, x0 + box_w - 1, y0 + box_h - 1], outline=(20, 20, 24, 220))
    if status_color is not None:
        draw.rectangle([2, cell_px + 1, cell_px - 3, cell_px + 3], fill=(*status_color, 255))
    return cell


@torch.no_grad()
def evaluate_showcase_row(
    model: PixchronGenerator,
    tokenizer: PixchronTokenizer,
    critic: BaseCritic,
    stage_config: StageGrammarConfig,
    showcase_tasks: list[CanvasTask],
    *,
    step: int,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run greedy inference on the 16 fixed showcase tasks and capture compact swatch specs."""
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
            stage_config,
            max_new_tokens=44,
            greedy=True,
            vocab=tokenizer.vocab,
        )
    rb = rasterize_batch(
        ro.sequences,
        max_layers=stage_config.max_layers,
        vocab=tokenizer.vocab,
        device=device,
    )
    out = critic.evaluate(rb, showcase_tasks)
    if was_training:
        model.train()

    succ = out.components["success"].detach().cpu().tolist()
    dim_ok = out.components["dim_exact"].detach().cpu().tolist()
    items: list[dict[str, Any]] = []
    for idx, seq in enumerate(ro.sequences):
        prog = parse_token_sequence(seq, vocab=tokenizer.vocab)
        if prog.valid and prog.layers and prog.layers[0].ops:
            cidx = prog.layers[0].ops[0].fills[0][4]  # type: ignore[union-attr]
            rgba = prog.palette[cidx]
        else:
            rgba = (0, 0, 0, 0)
        items.append(
            {
                "w": prog.width,
                "h": prog.height,
                "rgba": rgba,
                "success": bool(succ[idx] > 0.5),
                "dim_ok": bool(dim_ok[idx] > 0.5),
            }
        )
    return {"step": step, "items": items}


def render_progress_grid(
    showcase_tasks: list[CanvasTask],
    history_rows: list[dict[str, Any]],
    output_path: Path,
    *,
    max_dim: int = 64,
    max_rows: int = 36,
) -> None:
    """Render `progress_grid.png`: top row = ground truth targets, subsequent rows = checkpoints."""
    if len(history_rows) > max_rows:
        # Subsample evenly while always keeping first and latest 8 rows
        head = history_rows[:2]
        tail = history_rows[-8:]
        mid_pool = history_rows[2:-8]
        keep_mid = max_rows - len(head) - len(tail)
        stride = max(1, len(mid_pool) // max(1, keep_mid))
        selected = head + mid_pool[::stride][:keep_mid] + tail
    else:
        selected = history_rows

    cell_px = 36
    cell_h = cell_px + 5
    gap = 4
    cols = len(showcase_tasks)
    total_rows = 1 + len(selected)

    img_w = gap + cols * (cell_px + gap)
    img_h = gap + total_rows * (cell_h + gap) + 4
    canvas = Image.new("RGBA", (img_w, img_h), (20, 22, 26, 255))

    # Row 0: Ground-truth targets (blue reference indicator bar)
    for col, task in enumerate(showcase_tasks):
        swatch = _draw_swatch_cell(
            task.target_width,
            task.target_height,
            task.target_rgba,
            max_dim=max_dim,
            cell_px=cell_px,
            status_color=(70, 150, 255),
        )
        x = gap + col * (cell_px + gap)
        canvas.paste(swatch, (x, gap))

    # Subsequent rows: checkpoint greedy predictions
    for r_idx, row in enumerate(selected, start=1):
        y = gap + r_idx * (cell_h + gap) + 4
        for col, item in enumerate(row["items"]):
            if item["success"]:
                bar = (46, 204, 113)  # Green = exact dim + color + 1-layer match
            elif item["dim_ok"]:
                bar = (241, 196, 15)  # Amber = exact dimensions, color still refining
            else:
                bar = (231, 76, 60)  # Red = miss
            swatch = _draw_swatch_cell(
                item["w"],
                item["h"],
                tuple(item["rgba"]),
                max_dim=max_dim,
                cell_px=cell_px,
                status_color=bar,
            )
            x = gap + col * (cell_px + gap)
            canvas.paste(swatch, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(seconds))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}h{m:02d}m{s:02d}s"


def write_summary_markdown(
    path: Path,
    *,
    status: str,
    git_commit: str,
    elapsed_sec: float,
    eta_sec: float | None,
    latest_metrics: Any,
    best_step: int,
    best_id_eval: SuiteEvalResult | None,
    best_ood_eval: SuiteEvalResult | None,
    latest_id_eval: SuiteEvalResult | None,
    latest_ood_eval: SuiteEvalResult | None,
    adaptive_weights: dict[str, float],
    fail_streaks: dict[str, int],
    total_teacher_demos: int,
    eval_history: list[dict[str, Any]],
) -> None:
    """Write human-readable live `summary.md` dashboard for morning inspection."""
    lines: list[str] = [
        "# Pixchron Stage 0 v3 — Live Training Summary",
        "",
        f"- **Status:** `{status}`",
        f"- **Git Commit:** `{git_commit}`",
        f"- **Elapsed:** `{_fmt_duration(elapsed_sec)}`"
        + (f" | **Remaining ETA:** `{_fmt_duration(eta_sec)}`" if eta_sec is not None else ""),
        f"- **Current Step:** `{latest_metrics.step}` "
        f"(`{latest_metrics.rollouts_per_sec:.0f}` rollouts/s)",
        f"- **Best Greedy Checkpoint (`best.pt`):** step `{best_step}`",
        "",
    ]

    if best_id_eval is not None and latest_id_eval is not None:
        b_ood = f"{best_ood_eval.success_rate:.1%}" if best_ood_eval else "n/a"
        l_ood = f"{latest_ood_eval.success_rate:.1%}" if latest_ood_eval else "n/a"
        lines.extend(
            [
                "## 1. Greedy Benchmark Summary (`temperature = 0`)",
                "",
                (
                    "| Checkpoint | Step | ID Success (256) | OOD Generalization (128) | "
                    "ID Dim Exact | ID OKLab | RGBA Hi | RGBA Lo | 1-Layer |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
                (
                    f"| **`best.pt`** | `{best_step}` | **`{best_id_eval.success_rate:.1%}`** | "
                    f"**`{b_ood}`** | `{best_id_eval.dim_exact:.1%}` | "
                    f"`{best_id_eval.oklab_score:.3f}` | `{best_id_eval.rgba_hi_exact:.1%}` | "
                    f"`{best_id_eval.rgba_lo_exact:.1%}` | `{best_id_eval.layer_exact:.1%}` |"
                ),
                (
                    f"| `latest.pt` | `{latest_metrics.step}` | "
                    f"`{latest_id_eval.success_rate:.1%}` | `{l_ood}` | "
                    f"`{latest_id_eval.dim_exact:.1%}` | `{latest_id_eval.oklab_score:.3f}` | "
                    f"`{latest_id_eval.rgba_hi_exact:.1%}` | "
                    f"`{latest_id_eval.rgba_lo_exact:.1%}` | "
                    f"`{latest_id_eval.layer_exact:.1%}` |"
                ),
                "",
                "### Per-Category Breakdown on `best.pt`",
                "",
                (
                    "| Category | ID Success | ID Dim Exact | ID OKLab | "
                    "OOD Success | OOD Dim Exact | OOD OKLab |"
                ),
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat in CATEGORIES:
            id_c = best_id_eval.per_category.get(cat, {})
            ood_c = best_ood_eval.per_category.get(cat, {}) if best_ood_eval else {}
            lines.append(
                f"| `{cat}` | `{id_c.get('success', 0.0):.1%}` | "
                f"`{id_c.get('dim_exact', 0.0):.1%}` | `{id_c.get('oklab_score', 0.0):.3f}` | "
                f"`{ood_c.get('success', 0.0):.1%}` | `{ood_c.get('dim_exact', 0.0):.1%}` | "
                f"`{ood_c.get('oklab_score', 0.0):.3f}` |"
            )
        lines.append("")

    m = latest_metrics
    w_str = ", ".join(f"`{k}={v:.0%}`" for k, v in adaptive_weights.items())
    s_str = ", ".join(f"`{k}={v}`" for k, v in fail_streaks.items())
    lines.extend(
        [
            "## 2. Latest RL & Optimization Diagnostics",
            "",
            (
                f"- **Policy Entropy:** `H = {m.entropy:.3f}` "
                f"(target `{m.entropy_target:.3f}`, adaptive `entropy_coef = {m.entropy_coef:.5f}`)"
            ),
            (
                f"- **Learning Rate:** `{m.lr:.2e}` | **Clip Fraction:** `{m.clip_frac:.1%}` | "
                f"**Approx KL:** `{m.approx_kl:.4f}` | **Grad Norm:** `{m.grad_norm:.3f}`"
            ),
            f"- **Pointer Copy Gate Mean:** `{m.copy_gate_mean:.1%}`",
            (
                f"- **Slot Accuracies (Student Rollout):** `W={m.w_exact:.1%}`, "
                f"`H={m.h_exact:.1%}`, `PalCount={m.pal_count_exact:.1%}`, "
                f"`RGBA_hi={m.rgba_hi_exact:.1%}`, `RGBA_lo={m.rgba_lo_exact:.1%}`, "
                f"`1L={m.layer_exact:.1%}`"
            ),
            f"- **Adaptive Category Weights:** {w_str}",
            (
                f"- **Current Zero-Success Streaks:** {s_str} | "
                f"**Cumulative Tutor Demos Injected:** `{total_teacher_demos}` | "
                f"**NaN Skips:** `{m.nan_skips}`"
            ),
            "",
        ]
    )

    if eval_history:
        lines.extend(
            [
                "## 3. Greedy Evaluation Trajectory",
                "",
                "| Step | Elapsed | ID Success | OOD Success | ID Dim | ID OKLab | H | Copy Gate |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in eval_history[-25:]:
            lines.append(
                f"| `{row['step']}` | `{_fmt_duration(row['elapsed_sec'])}` | "
                f"`{row['id_success']:.1%}` | `{row['ood_success']:.1%}` | "
                f"`{row['id_dim']:.1%}` | `{row['id_oklab']:.3f}` | "
                f"`{row['entropy']:.3f}` | `{row['copy_gate']:.1%}` |"
            )
        lines.append("")

    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)
