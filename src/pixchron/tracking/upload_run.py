"""Retroactively upload a completed Pixchron run directory to remote MLflow."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from pixchron.tracking.mlflow_tracker import PixchronMLflowTracker


def _collect_flat_numeric(
    row: dict[str, Any],
    *,
    prefix: str = "",
    skip_keys: set[str] | None = None,
) -> dict[str, float]:
    out: dict[str, float] = {}
    skip = skip_keys or set()
    for k, v in row.items():
        if k in skip:
            continue
        name = f"{prefix}{k}" if prefix else k
        if isinstance(v, bool):
            out[name] = 1.0 if v else 0.0
        elif isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[name] = float(v)
        elif isinstance(v, dict):
            out.update(_collect_flat_numeric(v, prefix=f"{name}.", skip_keys=skip))
    return out


def upload_run_directory(
    run_dir: Path,
    *,
    run_name: str | None = None,
    experiment_name: str | None = None,
    metric_stride: int = 10,
    upload_checkpoints: bool = True,
) -> str | None:
    """Upload config, training/eval curves, dashboard visuals, and checkpoints to MLflow."""
    load_dotenv(override=False)
    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    cfg_path = run_dir / "config.json"
    cfg_data: dict[str, Any] = (
        json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    )
    git_commit = str(cfg_data.get("git_commit", "unknown"))
    resolved_name = run_name or run_dir.name

    tracker = PixchronMLflowTracker(
        run_name=resolved_name,
        experiment_name=experiment_name,
        tags={
            "git_commit": git_commit,
            "source_dir": str(run_dir),
            "upload_mode": "retroactive",
        },
    )
    if not tracker.enabled or tracker._client is None or tracker.run_id is None:
        raise RuntimeError(
            "MLflow tracker could not initialize. Check MLFLOW_TRACKING_URI & credentials in .env."
        )

    from mlflow.entities import Metric

    if cfg_data:
        tracker.log_params(cfg_data)

    # Batch-upload metrics.jsonl (strided for speed) + all rows of eval_metrics.jsonl
    base_ts_ms = int(time.time() * 1000)
    metric_entities: list[Metric] = []

    metrics_file = run_dir / "metrics.jsonl"
    if metrics_file.exists():
        lines = metrics_file.read_text(encoding="utf-8").splitlines()
        total_lines = len(lines)
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            is_boundary = idx == 0 or idx == total_lines - 1
            if metric_stride > 1 and not is_boundary and (idx % metric_stride != 0):
                continue
            row = json.loads(line)
            step = int(row.get("step", idx + 1))
            ts = base_ts_ms + step
            flat = _collect_flat_numeric(row, prefix="train/", skip_keys={"step", "elapsed_sec"})
            for k, val in flat.items():
                metric_entities.append(Metric(key=k, value=val, timestamp=ts, step=step))

    eval_file = run_dir / "eval_metrics.jsonl"
    if eval_file.exists():
        for line in eval_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            step = int(row.get("step", 0))
            ts = base_ts_ms + step
            flat = _collect_flat_numeric(row, prefix="eval/", skip_keys={"step", "elapsed_sec"})
            for k, val in flat.items():
                metric_entities.append(Metric(key=k, value=val, timestamp=ts, step=step))

    print(
        f"[MLflow] Uploading {len(metric_entities)} metric points for '{resolved_name}'...",
        flush=True,
    )
    for i in range(0, len(metric_entities), 900):
        tracker._client.log_batch(run_id=tracker.run_id, metrics=metric_entities[i : i + 900])

    # Upload lightweight dashboard artifacts
    for fname in ("summary.md", "progress_grid.png", "config.json", "eval_metrics.jsonl"):
        fpath = run_dir / fname
        if fpath.exists():
            print(f"[MLflow] Uploading artifact: {fname}", flush=True)
            tracker.log_artifact(fpath)

    # Upload final best/graduated checkpoints (skipping duplicate latest.pt unless no best.pt)
    if upload_checkpoints:
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.exists():
            targets = [p for p in sorted(ckpt_dir.glob("*.pt")) if p.name != "latest.pt"]
            if not targets and (ckpt_dir / "latest.pt").exists():
                targets = [ckpt_dir / "latest.pt"]
            for ckpt_path in targets:
                size_mb = ckpt_path.stat().st_size / (1024 * 1024)
                print(
                    f"[MLflow] Uploading checkpoint: {ckpt_path.name} ({size_mb:.1f} MB)...",
                    flush=True,
                )
                tracker.log_artifact(ckpt_path, artifact_path="checkpoints")

    tracker.end(status="FINISHED")
    print(f"[MLflow] Done! Run URL: {tracker.run_url}", flush=True)
    return tracker.run_url


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload a Pixchron run directory to MLflow")
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Path to run directory (e.g. outputs/stage0_v3_fixed)",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Override MLflow run name")
    parser.add_argument("--experiment", type=str, default=None, help="Override MLflow experiment")
    parser.add_argument(
        "--metric-stride",
        type=int,
        default=10,
        help="Upload every Nth row of metrics.jsonl (eval_metrics.jsonl is uploaded in full)",
    )
    parser.add_argument(
        "--skip-checkpoints",
        action="store_true",
        help="Skip uploading .pt checkpoints (metrics & visuals only)",
    )
    args = parser.parse_args()
    upload_run_directory(
        args.run_dir,
        run_name=args.run_name,
        experiment_name=args.experiment,
        metric_stride=args.metric_stride,
        upload_checkpoints=not args.skip_checkpoints,
    )


if __name__ == "__main__":
    main()
