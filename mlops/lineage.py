import json
import os
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib import request

from mlops.config import (
    LINEAGE_LOG_PATH,
    OPENLINEAGE_DATA_NAMESPACE,
    OPENLINEAGE_NAMESPACE,
)

_MARQUEZ_WARNED = False


def make_dataset_payload(
    name: str, namespace: str = OPENLINEAGE_DATA_NAMESPACE
) -> Dict[str, Any]:
    return {
        "namespace": namespace,
        "name": name,
    }


def forward_to_marquez(
    event: Dict[str, Any], marquez_url: Optional[str] = None
) -> bool:
    """Sends an OpenLineage RunEvent to Marquez API only when explicitly configured."""
    global _MARQUEZ_WARNED

    if os.getenv("SKIP_MARQUEZ", "").strip().lower() in {"1", "true", "yes"}:
        return False

    env_url = os.getenv("OPENLINEAGE_URL")
    target_url = (env_url if env_url is not None else (marquez_url or "")).strip()
    if not target_url:
        return False

    endpoint = f"{target_url.rstrip('/')}/api/v1/lineage"
    payload = json.dumps(event).encode("utf-8")
    req = request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=2) as resp:
            return 200 <= resp.status < 300
    except Exception as exc:
        if not _MARQUEZ_WARNED:
            print(f"[Lineage] Marquez skipped/unreachable ({endpoint}): {exc}")
            _MARQUEZ_WARNED = True
        return False


def emit_run_event(
    event_type: str,
    job_name: str,
    run_id: str,
    inputs: Optional[List[Dict[str, Any]]] = None,
    outputs: Optional[List[Dict[str, Any]]] = None,
    log_path: Path = LINEAGE_LOG_PATH,
) -> Dict[str, Any]:
    event = {
        "eventType": event_type,
        "eventTime": datetime.now(timezone.utc).isoformat(),
        "producer": "roadsight-ai-mlops",
        "schemaURL": "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent",
        "run": {"runId": run_id},
        "job": {
            "namespace": OPENLINEAGE_NAMESPACE,
            "name": job_name,
        },
        "inputs": inputs or [],
        "outputs": outputs or [],
    }

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")

    forward_to_marquez(event)
    return event


@contextmanager
def track_lineage_job(
    job_name: str,
    input_datasets: Optional[Iterable[str]] = None,
    output_datasets: Optional[Iterable[str]] = None,
):
    """Context manager emitting START, COMPLETE, and FAIL OpenLineage events."""
    run_id = str(uuid.uuid4())
    inputs = [make_dataset_payload(name) for name in (input_datasets or [])]
    outputs = [make_dataset_payload(name) for name in (output_datasets or [])]

    emit_run_event("START", job_name=job_name, run_id=run_id, inputs=inputs, outputs=[])
    try:
        yield run_id
    except Exception:
        emit_run_event(
            "FAIL", job_name=job_name, run_id=run_id, inputs=inputs, outputs=outputs
        )
        raise
    else:
        emit_run_event(
            "COMPLETE", job_name=job_name, run_id=run_id, inputs=inputs, outputs=outputs
        )
