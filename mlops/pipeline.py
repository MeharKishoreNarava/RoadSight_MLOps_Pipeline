import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib import request

from mlops.config import (
    AUDIT_CSV_PATH,
    BASE_DIR,
    LINEAGE_LOG_PATH,
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_MANIFEST_PATH,
    MODEL_PATH,
)
from mlops.lineage import track_lineage_job

try:
    import mlflow
except ImportError:
    mlflow = None

MIN_AVG_ACCURACY_PCT = float(os.getenv("MIN_AVG_ACCURACY_PCT", "80.0"))
MIN_AVG_ROI_LUMINANCE = float(os.getenv("MIN_AVG_ROI_LUMINANCE", "40.0"))
MAX_NON_REFLECTIVE_RATIO = float(os.getenv("MAX_NON_REFLECTIVE_RATIO", "0.75"))


def summarize_audit_csv(csv_path: Path) -> Dict[str, Any]:
    if not csv_path.exists():
        return {
            "total_records": 0,
            "reflective_count": 0,
            "non_reflective_count": 0,
            "non_reflective_ratio": 0.0,
            "avg_accuracy_pct": 0.0,
            "avg_roi_luminance": 0.0,
        }

    total = 0
    reflective = 0
    non_reflective = 0
    acc_sum = 0.0
    acc_count = 0
    lum_sum = 0.0
    lum_count = 0

    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            total += 1
            label = (
                row.get("class_name")
                or row.get("label")
                or row.get("class")
                or row.get("status")
                or row.get("reflectivity")
                or ""
            ).strip().lower()

            if "non" in label:
                non_reflective += 1
            elif "reflect" in label:
                reflective += 1

            acc_raw = row.get("accuracy_pct") or row.get("confidence") or row.get("conf") or ""
            try:
                acc_sum += float(acc_raw)
                acc_count += 1
            except (TypeError, ValueError):
                pass

            lum_raw = row.get("roi_luminance") or ""
            try:
                lum_sum += float(lum_raw)
                lum_count += 1
            except (TypeError, ValueError):
                pass

    non_ref_ratio = round(non_reflective / total, 4) if total > 0 else 0.0
    return {
        "total_records": total,
        "reflective_count": reflective,
        "non_reflective_count": non_reflective,
        "non_reflective_ratio": non_ref_ratio,
        "avg_accuracy_pct": round(acc_sum / acc_count, 2) if acc_count > 0 else 0.0,
        "avg_roi_luminance": round(lum_sum / lum_count, 2) if lum_count > 0 else 0.0,
    }


def evaluate_gate_and_drift(summary: Dict[str, Any], model_exists: bool) -> Dict[str, Any]:
    reasons = []
    drift_flags = []

    if not model_exists:
        reasons.append("missing_best_pt")
    if summary["total_records"] <= 0:
        reasons.append("empty_audit_csv")
    if summary["avg_accuracy_pct"] < MIN_AVG_ACCURACY_PCT:
        reasons.append(f"low_accuracy_pct<{MIN_AVG_ACCURACY_PCT}")
        drift_flags.append("accuracy_drop")

    if summary["avg_roi_luminance"] < MIN_AVG_ROI_LUMINANCE:
        drift_flags.append("low_roi_luminance_drift")
        reasons.append(f"roi_luminance<{MIN_AVG_ROI_LUMINANCE}")

    if summary["non_reflective_ratio"] > MAX_NON_REFLECTIVE_RATIO:
        drift_flags.append("high_non_reflective_ratio")

    gate_passed = len(reasons) == 0
    retrain_recommended = len(drift_flags) > 0 or not gate_passed

    return {
        "gate_passed": gate_passed,
        "promotion_status": "APPROVED_FOR_PROMOTION" if gate_passed else "BLOCKED_BY_GATE",
        "retrain_recommended": retrain_recommended,
        "drift_detected": len(drift_flags) > 0,
        "drift_flags": drift_flags,
        "gate_reasons": reasons,
        "thresholds": {
            "min_avg_accuracy_pct": MIN_AVG_ACCURACY_PCT,
            "min_avg_roi_luminance": MIN_AVG_ROI_LUMINANCE,
            "max_non_reflective_ratio": MAX_NON_REFLECTIVE_RATIO,
        },
    }


def _is_http_reachable(uri: str) -> bool:
    if not uri.startswith(("http://", "https://")):
        return True
    try:
        with request.urlopen(uri.rstrip("/"), timeout=2) as resp:
            return resp.status < 500
    except Exception:
        return False


def log_to_mlflow(
    summary: Dict[str, Any], gate_eval: Dict[str, Any], model_version: str
) -> None:
    if mlflow is None:
        print("[MLflow] Skipped (mlflow package not installed in .venv).")
        return

    requested_uri = (
        os.getenv("MLFLOW_TRACKING_URI") or MLFLOW_TRACKING_URI or ""
    ).strip()
    local_sqlite_uri = f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"

    if requested_uri.startswith(("http://", "https://")) and not _is_http_reachable(requested_uri):
        print(f"[MLflow] Server unreachable at {requested_uri}; using local store {local_sqlite_uri}")
        tracking_uri = local_sqlite_uri
    else:
        tracking_uri = requested_uri or local_sqlite_uri

    try:
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        with mlflow.start_run(run_name="roadsight_pipeline_run"):
            mlflow.log_param("model_path", str(MODEL_PATH))
            mlflow.log_param("model_version", model_version)
            mlflow.log_param("model_exists", MODEL_PATH.exists())
            mlflow.log_param("audit_csv_path", str(AUDIT_CSV_PATH))
            mlflow.log_param("promotion_status", gate_eval["promotion_status"])
            mlflow.log_param("drift_flags", ",".join(gate_eval["drift_flags"]) or "none")

            mlflow.log_metric("total_records", float(summary["total_records"]))
            mlflow.log_metric("reflective_count", float(summary["reflective_count"]))
            mlflow.log_metric("non_reflective_count", float(summary["non_reflective_count"]))
            mlflow.log_metric("non_reflective_ratio", float(summary["non_reflective_ratio"]))
            mlflow.log_metric("avg_accuracy_pct", float(summary["avg_accuracy_pct"]))
            mlflow.log_metric("avg_roi_luminance", float(summary["avg_roi_luminance"]))
            mlflow.log_metric("gate_passed", 1.0 if gate_eval["gate_passed"] else 0.0)
            mlflow.log_metric("drift_detected", 1.0 if gate_eval["drift_detected"] else 0.0)

            if MODEL_MANIFEST_PATH.exists():
                mlflow.log_artifact(str(MODEL_MANIFEST_PATH))
        print(f"[MLflow] Logged run to {tracking_uri} (experiment: {MLFLOW_EXPERIMENT_NAME})")
    except Exception as exc:
        print(f"[MLflow] Warning — could not log run to {tracking_uri}: {exc}")


def run_pipeline() -> Dict[str, Any]:
    model_exists = MODEL_PATH.exists()
    model_version = os.getenv("MODEL_VERSION", "best.pt-v1")

    with track_lineage_job(
        job_name="roadsight_reflectivity_pipeline",
        input_datasets=[str(AUDIT_CSV_PATH), str(MODEL_PATH)],
        output_datasets=[str(MODEL_MANIFEST_PATH), str(LINEAGE_LOG_PATH)],
    ) as run_id:
        summary = summarize_audit_csv(AUDIT_CSV_PATH)
        gate_eval = evaluate_gate_and_drift(summary, model_exists=model_exists)

        manifest: Dict[str, Any] = {
            "run_id": run_id,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "model_path": str(MODEL_PATH),
            "model_version": model_version,
            "model_available": model_exists,
            "audit_csv_path": str(AUDIT_CSV_PATH),
            "summary": summary,
            "gate_evaluation": gate_eval,
        }

        MODEL_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(MODEL_MANIFEST_PATH, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        log_to_mlflow(summary, gate_eval, model_version=model_version)
        print(
            f"[Pipeline] Completed run {run_id} | status={gate_eval['promotion_status']} "
            f"| drift={gate_eval['drift_detected']} | summary={summary}"
        )

        if os.getenv("STRICT_GATE", "0") == "1" and not gate_eval["gate_passed"]:
            raise RuntimeError(f"Evaluation gate failed: {gate_eval['gate_reasons']}")

        return manifest


def _count_csv_data_rows(csv_path: Path) -> int:
    if not csv_path.exists():
        return 0
    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as f:
        lines = [line for line in f if line.strip()]
    return max(0, len(lines) - 1)


def watch_audit_csv(batch_size: int = 5, poll_seconds: int = 5) -> None:
    last_row_count = _count_csv_data_rows(AUDIT_CSV_PATH)
    print(
        f"[BatchTrigger] Watching {AUDIT_CSV_PATH} (current_rows={last_row_count}, "
        f"trigger_every={batch_size} new rows, poll={poll_seconds}s). Press Ctrl+C to stop."
    )
    while True:
        time.sleep(poll_seconds)
        current_rows = _count_csv_data_rows(AUDIT_CSV_PATH)
        if current_rows - last_row_count >= batch_size:
            print(f"[BatchTrigger] Detected {current_rows - last_row_count} new audit rows; running pipeline.")
            run_pipeline()
            last_row_count = _count_csv_data_rows(AUDIT_CSV_PATH)


def main() -> Tuple[Dict[str, Any], int]:
    parser = argparse.ArgumentParser(description="RoadSight AI MLOps Pipeline")
    parser.add_argument("--watch", action="store_true", help="Watch CSV for new batch rows")
    parser.add_argument("--batch-size", type=int, default=5, help="New rows before auto-trigger")
    parser.add_argument("--poll-seconds", type=int, default=5, help="Polling interval in seconds")
    args = parser.parse_args()

    if args.watch:
        watch_audit_csv(batch_size=args.batch_size, poll_seconds=args.poll_seconds)
        return {}, 0

    try:
        manifest = run_pipeline()
        return manifest, 0
    except RuntimeError as exc:
        print(f"[Pipeline] {exc}")
        return {}, 1


if __name__ == "__main__":
    _, exit_code = main()
    raise SystemExit(exit_code)
