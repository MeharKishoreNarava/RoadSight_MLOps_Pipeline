from typing import Dict

from prometheus_client import Counter, Gauge

REFLECTIVE_SIGNS_TOTAL = Counter(
    "roadsight_reflective_signs_total",
    "Total number of reflective traffic signs detected",
)
NON_REFLECTIVE_SIGNS_TOTAL = Counter(
    "roadsight_non_reflective_signs_total",
    "Total number of non-reflective traffic signs detected",
)
INFERENCE_REQUESTS_TOTAL = Counter(
    "roadsight_inference_requests_total",
    "Total number of traffic sign inference requests processed",
)
MEAN_ROI_LUMINANCE = Gauge(
    "roadsight_mean_roi_luminance",
    "Mean luminance of detected traffic sign ROIs",
)


def record_detection_metrics(label: str, luminance: float = 0.0) -> None:
    INFERENCE_REQUESTS_TOTAL.inc()
    normalized = (label or "").strip().lower()
    if "non" in normalized:
        NON_REFLECTIVE_SIGNS_TOTAL.inc()
    elif "reflect" in normalized:
        REFLECTIVE_SIGNS_TOTAL.inc()

    if luminance > 0:
        MEAN_ROI_LUMINANCE.set(float(luminance))


def evaluate_monitoring_health(summary: Dict[str, float], min_luminance: float = 60.0) -> Dict[str, bool]:
    mean_lum = float(summary.get("mean_roi_luminance", 0.0))
    non_ref = float(summary.get("non_reflective_count", 0.0))
    return {
        "low_luminance_risk": mean_lum > 0 and mean_lum < min_luminance,
        "non_reflective_signs_present": non_ref > 0,
    }