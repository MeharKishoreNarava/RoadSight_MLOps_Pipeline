from pathlib import Path
from mlops.pipeline import evaluate_gate_and_drift, summarize_audit_csv


def test_summarize_audit_csv_parses_reflectivity_and_metrics(tmp_path: Path):
    csv_file = tmp_path / "mra_reflectivity_audit.csv"
    csv_file.write_text(
        "timestamp,filename,model,class_name,accuracy_pct,roi_luminance\n"
        "2026-12-02 14:03:31,img_1.jpg,best.pt,Reflective,90.0,60.0\n"
        "2026-12-02 14:03:45,img_2.jpg,best.pt,Non-Reflective,86.0,50.0\n",
        encoding="utf-8",
    )

    summary = summarize_audit_csv(csv_file)
    assert summary["total_records"] == 2
    assert summary["reflective_count"] == 1
    assert summary["non_reflective_count"] == 1
    assert summary["avg_accuracy_pct"] == 88.0
    assert summary["avg_roi_luminance"] == 55.0


def test_gate_blocks_low_accuracy_and_flags_luminance_drift():
    summary = {
        "total_records": 4,
        "reflective_count": 1,
        "non_reflective_count": 3,
        "non_reflective_ratio": 0.75,
        "avg_accuracy_pct": 72.5,
        "avg_roi_luminance": 28.0,
    }
    result = evaluate_gate_and_drift(summary, model_exists=True)
    assert result["gate_passed"] is False
    assert result["promotion_status"] == "BLOCKED_BY_GATE"
    assert result["drift_detected"] is True
    assert "low_roi_luminance_drift" in result["drift_flags"]
