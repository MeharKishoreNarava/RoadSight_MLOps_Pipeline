import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "best.pt"
AUDIT_CSV_PATH = BASE_DIR / "mra_reflectivity_audit.csv"
LINEAGE_LOG_PATH = BASE_DIR / "mlops" / "lineage_events.jsonl"
MODEL_MANIFEST_PATH = BASE_DIR / "mlops" / "model_manifest.json"
ALERTS_LOG_PATH = BASE_DIR / "monitoring" / "received_alerts.jsonl"

# Read raw env values so setting OPENLINEAGE_URL="" explicitly disables forwarding
_raw_openlineage_url = os.getenv("OPENLINEAGE_URL")
OPENLINEAGE_URL = (
    _raw_openlineage_url.strip()
    if _raw_openlineage_url is not None
    else "http://127.0.0.1:5002"
)
OPENLINEAGE_NAMESPACE = os.getenv("OPENLINEAGE_NAMESPACE", "roadsight_mlops")
OPENLINEAGE_DATA_NAMESPACE = os.getenv("OPENLINEAGE_DATA_NAMESPACE", "roadsight_data")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "RoadSight_AI_Reflectivity")

RUNNING_IN_DOCKER = os.getenv("RUNNING_IN_DOCKER", "0") == "1"