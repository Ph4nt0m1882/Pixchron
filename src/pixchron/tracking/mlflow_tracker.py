"""Fault-tolerant MLflow client wrapper for Pixchron training runs."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


def _flatten_dict(data: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Flatten nested JSON-like dicts into string MLflow parameters (<= 250 chars each)."""
    out: dict[str, str] = {}
    for k, v in data.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out.update(_flatten_dict(v, prefix=key))
        else:
            s = str(v)
            out[key[:250]] = s[:500]
    return out


class PixchronMLflowTracker:
    """Non-fatal MLflow logger that auto-configures from `.env` (`MLFLOW_TRACKING_URI`).

    Any transient network error against the remote NAS MLflow server is logged as a warning
    and never aborts GPU training.
    """

    def __init__(
        self,
        *,
        run_name: str,
        experiment_name: str | None = None,
        tags: dict[str, str] | None = None,
        enabled: bool = True,
        env_path: Path | None = None,
    ) -> None:
        load_dotenv(dotenv_path=env_path, override=False)
        self.tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
        self.experiment_name = (
            experiment_name
            or os.environ.get("MLFLOW_EXPERIMENT_NAME", "").strip()
            or "Pixchron"
        )
        self.enabled = bool(enabled and self.tracking_uri)
        self.run_id: str | None = None
        self.experiment_id: str | None = None
        self._client: Any = None

        if not self.enabled:
            return

        try:
            import mlflow
            from mlflow.tracking import MlflowClient

            mlflow.set_tracking_uri(self.tracking_uri)
            self._client = MlflowClient(tracking_uri=self.tracking_uri)
            exp = self._client.get_experiment_by_name(self.experiment_name)
            if exp is None:
                self.experiment_id = self._client.create_experiment(self.experiment_name)
            else:
                self.experiment_id = exp.experiment_id

            run = self._client.create_run(
                experiment_id=self.experiment_id,
                run_name=run_name,
                tags=tags or {},
            )
            self.run_id = run.info.run_id
        except Exception as exc:
            print(f"[MLflow WARNING] Disabled tracker (connection failed: {exc})", flush=True)
            self.enabled = False

    @property
    def run_url(self) -> str | None:
        if not (self.tracking_uri and self.experiment_id and self.run_id):
            return None
        base = self.tracking_uri.rstrip("/")
        return f"{base}/#/experiments/{self.experiment_id}/runs/{self.run_id}"

    def log_params(self, params: dict[str, Any]) -> None:
        if not (self.enabled and self._client and self.run_id):
            return
        try:
            from mlflow.entities import Param

            flat = _flatten_dict(params)
            items = [Param(k, v) for k, v in flat.items()]
            for i in range(0, len(items), 100):
                self._client.log_batch(run_id=self.run_id, params=items[i : i + 100])
        except Exception as exc:
            print(f"[MLflow WARNING] log_params failed: {exc}", flush=True)

    def log_metrics(self, metrics: dict[str, float], step: int) -> None:
        if not (self.enabled and self._client and self.run_id):
            return
        try:
            from mlflow.entities import Metric

            ts = int(time.time() * 1000)
            batch = [
                Metric(key=k, value=float(v), timestamp=ts, step=int(step))
                for k, v in metrics.items()
                if isinstance(v, (int, float))
            ]
            if batch:
                self._client.log_batch(run_id=self.run_id, metrics=batch)
        except Exception as exc:
            print(f"[MLflow WARNING] log_metrics(step={step}) failed: {exc}", flush=True)

    def log_artifact(self, local_path: str | Path, artifact_path: str | None = None) -> None:
        if not (self.enabled and self._client and self.run_id):
            return
        p = Path(local_path)
        if not p.exists():
            return
        try:
            self._client.log_artifact(
                run_id=self.run_id,
                local_path=str(p),
                artifact_path=artifact_path,
            )
        except Exception as exc:
            print(f"[MLflow WARNING] log_artifact({p.name}) failed: {exc}", flush=True)

    def end(self, status: str = "FINISHED") -> None:
        if not (self.enabled and self._client and self.run_id):
            return
        try:
            self._client.set_terminated(run_id=self.run_id, status=status)
        except Exception as exc:
            print(f"[MLflow WARNING] end_run failed: {exc}", flush=True)
