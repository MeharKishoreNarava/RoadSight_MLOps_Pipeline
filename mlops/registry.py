import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import mlflow

from mlops.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_MANIFEST_PATH,
    MODEL_WEIGHTS_PATH,
)


def register_run_and_manifest(
    metrics: Dict[str, Any],
    manifest_path: Path = MODEL_MANIFEST_PATH,
    weights_path: Path = MODEL_WEIGHTS_PATH,
) -> Dict[str, Any]:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    run_id = None
    try:
        with mlflow.start_run(run_name="roadsight_automated_eval") as run:
            run_id = run.info.run_id
            mlflow.log_param("weights_file", weights_path.name)
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    mlflow.log_metric(k, float(v))
            if weights_path.exists():
                mlflow.log_artifact(str(weights_path), artifact_path="model")
    except Exception as exc:
        print(f"[Registry] Warning: MLflow logging skipped ({exc})")

    manifest = {
        "project": "RoadSight AI",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": run_id,
        "weights_path": str(weights_path),
        "metrics": metrics,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest