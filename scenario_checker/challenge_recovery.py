"""Explicit transport-failure recovery, preserving the original experiment."""
from copy import deepcopy
from pathlib import Path
import shutil
from threading import Lock

import openai

from .api import ApiConfig, now, sha256
from .challenge import run_challenge
from .schema import read_json, write_json


class BoundedConfig:
    """Share a hard network-request cap across workers; stop after connectivity loss."""
    def __init__(self, config, ledger_path, limit):
        self.config, self.path, self.limit = config, Path(ledger_path), limit
        self.api_key, self.base_url = config.api_key, config.base_url
        self.lock, self.stopped = Lock(), False
        self.ledger = {"maximum_new_requests": limit, "requests": []}
        write_json(self.path, self.ledger)

    def client(self):
        owner, inner = self, self.config.client()
        class Responses:
            def create(self, **kwargs):
                with owner.lock:
                    if owner.stopped:
                        raise RuntimeError("Recovery stopped after a transport failure; no request sent")
                    if len(owner.ledger["requests"]) >= owner.limit:
                        raise RuntimeError("Combined 48-request ceiling reached; no request sent")
                    record = {"number": len(owner.ledger["requests"]) + 1, "started_at": now(), "status": "submitted"}
                    owner.ledger["requests"].append(record)
                    write_json(owner.path, owner.ledger)
                try:
                    result = inner.responses.create(**kwargs)
                    with owner.lock:
                        record.update(status="completed", response_id=result.id, finished_at=now())
                        write_json(owner.path, owner.ledger)
                    return result
                except Exception as error:
                    with owner.lock:
                        owner.stopped = isinstance(error, openai.APIConnectionError)
                        causes, cause = [], error
                        for _ in range(5):
                            if cause is None:
                                break
                            causes.append({"type": type(cause).__name__, "message": str(cause).replace(owner.api_key, "[REDACTED]")[:500]})
                            cause = cause.__cause__
                        record.update(status="failed", causes=causes, finished_at=now())
                        write_json(owner.path, owner.ledger)
                    raise
        class Client:
            responses = Responses()
            def close(self):
                inner.close()
        return Client()


def recover_challenge(original, output, workers=2):
    original, output = Path(original).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError("Recovery must use a fresh output directory")
    plan = read_json(original / "plan.json")
    old_state = read_json(original / "state.json")
    retry_ids = []
    for job in plan["jobs"]:
        status = old_state["jobs"][job["id"]]["status"]
        if status == "completed":
            continue
        if status != "failed":
            raise ValueError("Only reviewed connection failures may enter this recovery batch")
        failures = [read_json(p) for p in (original / "trials" / job["id"] / "trajectory").glob("round_*/call.json") if read_json(p)["status"] == "failed"]
        if not failures or any(r.get("error", {}).get("type") != "APIConnectionError" for r in failures):
            raise ValueError("Recovery eligibility must be a transport failure, never a model score")
        retry_ids.append(job["id"])
    original_calls = len(list(original.glob("trials/*/trajectory/round_*/call.json")))
    remaining = 48 - original_calls
    if remaining <= 0:
        raise ValueError("No request budget remains")
    recovered_plan = deepcopy(plan)
    recovered_plan["created_at"] = now()
    recovered_plan["recovery"] = {
        "original_directory": str(original), "original_plan_sha256": sha256((original / "plan.json").read_bytes()),
        "original_state_sha256": sha256((original / "state.json").read_bytes()),
        "failed_jobs_to_restart": retry_ids, "original_request_attempts": original_calls,
        "maximum_new_requests": remaining, "combined_request_ceiling": 48,
        "reason": "Original batch interrupted by APIConnectionError. Unauthenticated endpoint and authenticated model lookup succeeded afterward. Restart all and only transport-failed trajectories under unchanged scientific settings. Completed trajectories copied byte-for-byte; abandoned partial candidates retained in original directory. No replacement based on scores. New batch stops sending after another connection failure.",
    }
    recovered_plan["source_hashes"][str(Path(__file__).resolve())] = sha256(Path(__file__).read_bytes())
    state = {"status": "prepared", "jobs": {}}
    for job in plan["jobs"]:
        if job["id"] in retry_ids:
            state["jobs"][job["id"]] = {"status": "pending", "source": "transport_recovery"}
        else:
            source = original / "trials" / job["id"]
            shutil.copytree(source, output / "trials" / job["id"])
            state["jobs"][job["id"]] = {**old_state["jobs"][job["id"]], "source": "reused_completed", "source_directory": str(source)}
    write_json(output / "plan.json", recovered_plan)
    write_json(output / "state.json", state)
    config = BoundedConfig(ApiConfig.from_env(), output / "request_budget.json", remaining)
    return run_challenge(output, workers=workers, config=config)
