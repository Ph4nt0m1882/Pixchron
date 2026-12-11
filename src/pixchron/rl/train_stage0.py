"""Stage 0 v3 CLI: GPU-batched GRPO training with ID/OOD greedy eval, progress grid & summary."""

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

from pixchron.critics.deterministic import DeterministicStage0Critic
from pixchron.curriculum.stage0_canvas import (
    Stage0CanvasCurriculum,
    build_fixed_eval_suite,
    build_ood_eval_suite,
    build_showcase_tasks,
)
from pixchron.model.generator import PixchronGenerator, PixchronModelConfig
from pixchron.rasterizer.export import export_sample
from pixchron.rasterizer.renderer import rasterize_program
from pixchron.rl.dashboard import (
    SuiteEvalResult,
    evaluate_greedy_suite,
    evaluate_showcase_row,
    render_progress_grid,
    write_summary_markdown,
)
from pixchron.rl.grpo import GRPOConfig, GRPOTrainer
from pixchron.tokenizer.fsm import StageGrammarConfig
from pixchron.tokenizer.tokenizer import PixchronTokenizer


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
    parser = argparse.ArgumentParser(description="Train Pixchron Stage 0 v3")
    parser.add_argument("--steps", type=int, default=50000, help="Max GRPO steps (0 = time-bound)")
    parser.add_argument(
        "--duration-hours",
        type=float,
        default=0.0,
        help="Optional wall-clock duration budget in hours (0 = use --steps only)",
    )
    parser.add_argument("--prompts-per-step", type=int, default=16, help="Unique prompts per step")
    parser.add_argument("--group-size", type=int, default=16, help="Rollouts per prompt")
    parser.add_argument(
        "--model-size",
        choices=("tiny", "small", "base"),
        default="small",
        help="Model architecture preset",
    )
    parser.add_argument("--max-dim", type=int, default=64, help="Max Stage 0 canvas width/height")
    parser.add_argument("--temperature", type=float, default=1.05, help="Rollout temperature")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak AdamW learning rate")
    parser.add_argument("--min-lr", type=float, default=3e-5, help="Final cosine floor LR")
    parser.add_argument("--warmup-steps", type=int, default=200, help="Linear LR warmup steps")
    parser.add_argument("--entropy-coef", type=float, default=0.015, help="Initial entropy weight")
    parser.add_argument(
        "--entropy-coef-min",
        type=float,
        default=0.0005,
        help="Minimum entropy weight",
    )
    parser.add_argument(
        "--no-adaptive-entropy",
        action="store_true",
        help="Use fixed cosine entropy decay instead of adaptive target controller",
    )
    parser.add_argument(
        "--entropy-decay-steps",
        type=int,
        default=12000,
        help="Cosine decay steps when --no-adaptive-entropy is set",
    )
    parser.add_argument(
        "--no-teacher-demos",
        action="store_true",
        help="Disable occasional off-policy tutor demos after >= 3 consecutive failures",
    )
    parser.add_argument(
        "--teacher-demo-prob",
        type=float,
        default=0.35,
        help="Demo injection probability on zero-success group once fail streak >= 3",
    )
    parser.add_argument("--kl-coef", type=float, default=0.005, help="Anti-regression KL weight")
    parser.add_argument("--no-bf16", action="store_true", help="Disable bfloat16 autocast on CUDA")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log-every", type=int, default=25, help="Console log interval in steps")
    parser.add_argument("--eval-every", type=int, default=250, help="Greedy ID+OOD eval interval")
    parser.add_argument("--export-every", type=int, default=500, help="Export PNG+JSON interval")
    parser.add_argument("--save-every", type=int, default=250, help="Checkpoint save interval")
    parser.add_argument(
        "--target-success",
        type=float,
        default=0.97,
        help="Greedy ID success threshold to snapshot graduated_stage0.pt",
    )
    parser.add_argument(
        "--stop-on-graduate",
        action="store_true",
        help="Stop early on graduation (default False: continue full run to consolidate)",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint .pt path to resume training from",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/stage0_v3"),
        help="Directory for logs, dashboard, sample exports, and checkpoints",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Target PyTorch device",
    )
    return parser.parse_args()


def _save_checkpoint(
    path: Path,
    model: PixchronGenerator,
    trainer: GRPOTrainer,
    curriculum: Stage0CanvasCurriculum,
    model_size: str,
    best_greedy_success: float,
    best_step: int,
    elapsed_sec: float,
    total_teacher_demos: int,
    extra: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".pt.tmp")
    payload = {
        "step": trainer.global_step,
        "model_size": model_size,
        "model_config": asdict(model.config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "best_greedy_success": best_greedy_success,
        "best_step": best_step,
        "elapsed_sec": elapsed_sec,
        "total_teacher_demos": total_teacher_demos,
        "trainer_state": {
            "entropy_coef": trainer.entropy_coef,
            "progress_success_ema": trainer.progress_success_ema,
            "cat_fail_streak": dict(trainer.cat_fail_streak),
            "nan_skips": trainer.nan_skips,
        },
        "curriculum_state": {
            "category_ema": dict(curriculum.category_ema),
            "current_weights": list(curriculum.current_weights),
        },
        "extra": extra or {},
    }
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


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
    showcase_state_path = args.output_dir / "showcase_rows.json"

    git_commit = _git_commit_hash()
    tokenizer = PixchronTokenizer()
    stage_cfg = StageGrammarConfig.stage0(max_canvas_size=args.max_dim)
    curriculum = Stage0CanvasCurriculum(
        min_dim=2,
        max_dim=args.max_dim,
        standard_dim_prob=0.20,
        seed=args.seed,
    )
    critic = DeterministicStage0Critic()

    id_eval_suite = build_fixed_eval_suite(max_dim=args.max_dim, per_category=64, seed=2026)
    ood_eval_suite = build_ood_eval_suite(max_dim=args.max_dim, per_category=32, seed=7777)
    showcase_tasks = build_showcase_tasks(max_dim=args.max_dim, seed=4242)

    model_cfg = {
        "tiny": PixchronModelConfig.tiny,
        "small": PixchronModelConfig.small,
        "base": PixchronModelConfig.base,
    }[args.model_size](vocab_size=tokenizer.vocab_size)

    model = PixchronGenerator(model_cfg).to(device)
    est_total_steps = args.steps if args.steps > 0 else 80000
    grpo_cfg = GRPOConfig(
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        temperature=args.temperature,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        warmup_steps=args.warmup_steps,
        total_steps=est_total_steps,
        entropy_coef=args.entropy_coef,
        entropy_coef_min=args.entropy_coef_min,
        adaptive_entropy=not args.no_adaptive_entropy,
        entropy_decay_steps=args.entropy_decay_steps,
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
        seed=args.seed,
    )

    config_dump = {
        "git_commit": git_commit,
        "cli_args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model_config": asdict(model_cfg),
        "grpo_config": asdict(grpo_cfg),
        "vocab_size": tokenizer.vocab_size,
        "num_parameters": model.num_parameters(),
    }
    (args.output_dir / "config.json").write_text(
        json.dumps(config_dump, indent=2),
        encoding="utf-8",
    )

    best_greedy_success = -1.0
    best_step = 0
    best_id_eval: SuiteEvalResult | None = None
    best_ood_eval: SuiteEvalResult | None = None
    latest_id_eval: SuiteEvalResult | None = None
    latest_ood_eval: SuiteEvalResult | None = None
    graduated_saved = False
    elapsed_offset = 0.0
    total_teacher_demos = 0
    eval_history: list[dict[str, Any]] = []
    showcase_rows: list[dict[str, Any]] = []

    if showcase_state_path.exists():
        try:
            showcase_rows = json.loads(showcase_state_path.read_text(encoding="utf-8"))
        except Exception:
            showcase_rows = []

    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        trainer.global_step = int(ckpt.get("step", 0))
        best_greedy_success = float(ckpt.get("best_greedy_success", -1.0))
        best_step = int(ckpt.get("best_step", trainer.global_step))
        elapsed_offset = float(ckpt.get("elapsed_sec", 0.0))
        total_teacher_demos = int(ckpt.get("total_teacher_demos", 0))
        t_state = ckpt.get("trainer_state", {})
        trainer.entropy_coef = float(t_state.get("entropy_coef", trainer.entropy_coef))
        trainer.progress_success_ema = float(t_state.get("progress_success_ema", 0.0))
        if "cat_fail_streak" in t_state:
            trainer.cat_fail_streak.update(t_state["cat_fail_streak"])
        trainer.nan_skips = int(t_state.get("nan_skips", 0))
        c_state = ckpt.get("curriculum_state", {})
        if "category_ema" in c_state:
            curriculum.category_ema.update(c_state["category_ema"])
        if "current_weights" in c_state:
            curriculum.current_weights = list(c_state["current_weights"])
        best_ckpt_path = ckpt_dir / "best.pt"
        if best_greedy_success >= grpo_cfg.kl_activate_threshold and best_ckpt_path.exists():
            b_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
            trainer.update_reference_anchor(b_ckpt["model_state_dict"])
        print(
            f"[Pixchron Stage 0 v3] Resumed from {args.resume} at step {trainer.global_step} "
            f"(best_greedy={best_greedy_success:.2%})",
            flush=True,
        )

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(
            f"\n[Pixchron Stage 0 v3] Received signal {signum}, saving latest checkpoint...",
            flush=True,
        )

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    budget_sec = args.duration_hours * 3600.0 if args.duration_hours > 0.0 else 0.0
    t_start = time.perf_counter()

    print(
        f"[Pixchron Stage 0 v3] commit={git_commit} | device={device} | "
        f"bf16={trainer.autocast_enabled} | model={args.model_size} "
        f"({model.num_parameters() / 1e6:.2f}M params, copy_head={model_cfg.enable_copy_head}) | "
        f"vocab={tokenizer.vocab_size} | rollouts/step={args.prompts_per_step * args.group_size} | "
        f"steps={args.steps or 'inf'} | duration_h={args.duration_hours or 'none'} | "
        f"out={args.output_dir}",
        flush=True,
    )

    success_window: deque[float] = deque(maxlen=25)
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
                f"[Pixchron Stage 0 v3] Reached duration budget ({args.duration_hours:.2f}h) "
                f"at step {trainer.global_step}.",
                flush=True,
            )
            break

        # Dynamically align cosine LR total_steps to wall-clock duration budget when set
        if budget_sec > 0.0 and trainer.global_step > start_step + 25:
            session_elapsed = max(1.0, time.perf_counter() - t_start)
            steps_done_session = trainer.global_step - start_step
            steps_per_sec = steps_done_session / session_elapsed
            remaining_sec = max(0.0, budget_sec - elapsed_total)
            trainer.cfg.total_steps = max(
                trainer.global_step + 1,
                int(math.ceil(trainer.global_step + remaining_sec * steps_per_sec)),
            )

        tasks = curriculum.sample_batch(args.prompts_per_step)
        metrics, rollout, raster_batch, rewards = trainer.train_step(tasks)
        last_metrics = metrics
        step = metrics.step
        total_teacher_demos += metrics.teacher_demos
        adaptive_weights = curriculum.update_adaptive_weights(metrics.category_success)

        success_window.append(metrics.success_rate)
        ma_success = sum(success_window) / len(success_window)
        elapsed_total = elapsed_offset + (time.perf_counter() - t_start)

        with metrics_path.open("a", encoding="utf-8") as fh:
            row = asdict(metrics)
            row["ma25_success"] = ma_success
            row["elapsed_sec"] = round(elapsed_total, 2)
            row["adaptive_weights"] = adaptive_weights
            fh.write(json.dumps(row) + "\n")

        is_last = args.steps > 0 and step == start_step + args.steps
        if step == 1 or step % args.log_every == 0 or is_last:
            cats = " ".join(f"{k[:4]}={v:.0%}" for k, v in metrics.category_success.items())
            print(
                f"step={step:5d} | r={metrics.reward_mean:+.3f} | ok={metrics.oklab_score:.3f} | "
                f"dim={metrics.dim_exact:5.1%} | hi={metrics.rgba_hi_exact:4.0%} "
                f"lo={metrics.rgba_lo_exact:4.0%} | succ={metrics.success_rate:5.1%} "
                f"(ma25={ma_success:5.1%}) | H={metrics.entropy:.2f} "
                f"(c={metrics.entropy_coef:.4f}) | cp={metrics.copy_gate_mean:4.0%} | "
                f"dm={metrics.teacher_demos} | {metrics.rollouts_per_sec:4.0f} r/s | {cats}",
                flush=True,
            )

        if args.eval_every > 0 and (step == 1 or step % args.eval_every == 0 or is_last):
            id_res = evaluate_greedy_suite(
                model,
                tokenizer,
                critic,
                stage_cfg,
                id_eval_suite,
                name="id_eval",
                use_bf16=not args.no_bf16,
            )
            ood_res = evaluate_greedy_suite(
                model,
                tokenizer,
                critic,
                stage_cfg,
                ood_eval_suite,
                name="ood_eval",
                use_bf16=not args.no_bf16,
            )
            latest_id_eval = id_res
            latest_ood_eval = ood_res
            # Inform trainer's entropy target controller with true deterministic mastery
            trainer.progress_success_ema = max(trainer.progress_success_ema, id_res.success_rate)

            is_new_best = id_res.success_rate > best_greedy_success
            if is_new_best:
                best_greedy_success = id_res.success_rate
                best_step = step
                best_id_eval = id_res
                best_ood_eval = ood_res
                _save_checkpoint(
                    ckpt_dir / "best.pt",
                    model,
                    trainer,
                    curriculum,
                    args.model_size,
                    best_greedy_success,
                    best_step,
                    elapsed_total,
                    total_teacher_demos,
                    extra={
                        "id_eval": asdict(id_res),
                        "ood_eval": asdict(ood_res),
                    },
                )
                if best_greedy_success >= grpo_cfg.kl_activate_threshold:
                    trainer.update_reference_anchor(model.state_dict())

            if (
                args.target_success > 0.0
                and not graduated_saved
                and id_res.success_rate >= args.target_success
            ):
                graduated_saved = True
                _save_checkpoint(
                    ckpt_dir / "graduated_stage0.pt",
                    model,
                    trainer,
                    curriculum,
                    args.model_size,
                    best_greedy_success,
                    best_step,
                    elapsed_total,
                    total_teacher_demos,
                    extra={"id_eval": asdict(id_res), "ood_eval": asdict(ood_res)},
                )
                print(
                    f"[Pixchron Stage 0 v3] GRADUATION THRESHOLD REACHED at step {step} "
                    f"(ID greedy={id_res.success_rate:.2%}, OOD={ood_res.success_rate:.2%})! "
                    + (
                        "Stopping."
                        if args.stop_on_graduate
                        else "Continuing run to consolidate."
                    ),
                    flush=True,
                )

            id_cats = " ".join(
                f"{k[:4]}={v['success']:.0%}" for k, v in id_res.per_category.items()
            )
            tag = " *NEW BEST*" if is_new_best else ""
            print(
                f"  [EVAL step={step:5d}] ID={id_res.success_rate:5.1%} "
                f"(dim={id_res.dim_exact:5.1%} ok={id_res.oklab_score:.3f} | {id_cats}) | "
                f"OOD={ood_res.success_rate:5.1%} (dim={ood_res.dim_exact:5.1%}){tag}",
                flush=True,
            )

            eval_record = {
                "step": step,
                "elapsed_sec": round(elapsed_total, 2),
                "id_success": id_res.success_rate,
                "id_dim": id_res.dim_exact,
                "id_oklab": id_res.oklab_score,
                "id_per_category": id_res.per_category,
                "ood_success": ood_res.success_rate,
                "ood_dim": ood_res.dim_exact,
                "ood_oklab": ood_res.oklab_score,
                "ood_per_category": ood_res.per_category,
                "entropy": metrics.entropy,
                "copy_gate": metrics.copy_gate_mean,
                "is_best": is_new_best,
            }
            eval_history.append(eval_record)
            with eval_metrics_path.open("a", encoding="utf-8") as efh:
                efh.write(json.dumps(eval_record) + "\n")

            s_row = evaluate_showcase_row(
                model,
                tokenizer,
                critic,
                stage_cfg,
                showcase_tasks,
                step=step,
                use_bf16=not args.no_bf16,
            )
            showcase_rows.append(s_row)
            showcase_state_path.write_text(json.dumps(showcase_rows), encoding="utf-8")
            render_progress_grid(
                showcase_tasks,
                showcase_rows,
                grid_path,
                max_dim=args.max_dim,
            )

            eta_sec: float | None = None
            if budget_sec > 0.0:
                eta_sec = max(0.0, budget_sec - elapsed_total)
            elif args.steps > 0 and step > start_step:
                rate = (step - start_step) / max(1e-3, time.perf_counter() - t_start)
                eta_sec = max(0.0, (start_step + args.steps - step) / max(1e-6, rate))

            write_summary_markdown(
                summary_path,
                status="RUNNING",
                git_commit=git_commit,
                elapsed_sec=elapsed_total,
                eta_sec=eta_sec,
                latest_metrics=metrics,
                best_step=best_step,
                best_id_eval=best_id_eval or id_res,
                best_ood_eval=best_ood_eval or ood_res,
                latest_id_eval=latest_id_eval,
                latest_ood_eval=latest_ood_eval,
                adaptive_weights=adaptive_weights,
                fail_streaks=trainer.cat_fail_streak,
                total_teacher_demos=total_teacher_demos,
                eval_history=eval_history,
            )

            if graduated_saved and args.stop_on_graduate:
                break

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
                    "reward": float(rewards[best_idx].item()),
                    "target_width": best_task.target_width,
                    "target_height": best_task.target_height,
                    "target_rgba": list(best_task.target_rgba),
                    "category": best_task.category,
                    "batch_success_rate": metrics.success_rate,
                    "best_greedy_success": best_greedy_success,
                    "batch_entropy": metrics.entropy,
                },
            )

        if args.save_every > 0 and step % args.save_every == 0:
            _save_checkpoint(
                ckpt_dir / "latest.pt",
                model,
                trainer,
                curriculum,
                args.model_size,
                best_greedy_success,
                best_step,
                elapsed_total,
                total_teacher_demos,
            )

    elapsed_final = elapsed_offset + (time.perf_counter() - t_start)
    _save_checkpoint(
        ckpt_dir / "latest.pt",
        model,
        trainer,
        curriculum,
        args.model_size,
        best_greedy_success,
        best_step,
        elapsed_final,
        total_teacher_demos,
    )
    if last_metrics is not None:
        write_summary_markdown(
            summary_path,
            status="STOPPED_BY_SIGNAL" if stop_requested else "COMPLETED",
            git_commit=git_commit,
            elapsed_sec=elapsed_final,
            eta_sec=0.0,
            latest_metrics=last_metrics,
            best_step=best_step,
            best_id_eval=best_id_eval or latest_id_eval,
            best_ood_eval=best_ood_eval or latest_ood_eval,
            latest_id_eval=latest_id_eval,
            latest_ood_eval=latest_ood_eval,
            adaptive_weights=dict(
                zip(curriculum.categories, curriculum.current_weights, strict=True)
            ),
            fail_streaks=trainer.cat_fail_streak,
            total_teacher_demos=total_teacher_demos,
            eval_history=eval_history,
        )
    print(
        f"[Pixchron Stage 0 v3] Finished at step {trainer.global_step} "
        f"(best_greedy={best_greedy_success:.2%} at step {best_step}). Saved latest.pt.",
        flush=True,
    )


if __name__ == "__main__":
    main()
