import csv
from pathlib import Path
from typing import Any, Dict

from mlops.config import AUDIT_CSV_PATH, MODEL_WEIGHTS_PATH


def evaluate_audit_and_model(
    audit_csv: Path = AUDIT_CSV_PATH,
    weights_path: Path = MODEL_WEIGHTS_PATH,
) -> Dict[str, Any]:
    model_exists = weights_path.exists()
    model_size_mb = round(weights_path.stat().st_size / (1024 * 1024), 2) if model_exists else 0.0

    total_rows = 0
    reflective_count = 0
    non_reflective_count = 0
    luminance_values = []

    if audit_csv.exists():
        with open(audit_csv, mode="r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                total_rows += 1
                label = (row.get("label") or row.get("status") or "").strip().lower()
                if "non" in label:
                    non_reflective_count += 1
                elif "reflect" in label:
                    reflective_count += 1

                for key in ("luminance", "mean_roi_luminance", "roi_luminance"):
                    raw_val = row.get(key)
                    if raw_val not in (None, ""):
                        try:
                            luminance_values.append(float(raw_val))
                            break
                        except ValueError:
                            pass

    mean_luminance = round(sum(luminance_values) / len(luminance_values), 2) if luminance_values else 0.0
    non_reflective_ratio = round(non_reflective_count / total_rows, 4) if total_rows > 0 else 0.0

    return {
        "model_exists": model_exists,
        "model_size_mb": model_size_mb,
        "total_audit_records": total_rows,
        "reflective_count": reflective_count,
        "non_reflective_count": non_reflective_count,
        "non_reflective_ratio": non_reflective_ratio,
        "mean_roi_luminance": mean_luminance,
    }