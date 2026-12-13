from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from nccl_guard.analysis.statistics import summarize_launches
from nccl_guard.benchmark import BENCHMARK_SEMANTICS_VERSION, run_single
from nccl_guard.evidence.writer import verify_run
from nccl_guard.status import Status


def _eligible_record(path: Path, warmup: int, measured: int) -> dict[str, Any] | None:
    """Use finalized evidence, never a cached metric from the resume file."""
    try:
        manifest = json.loads((path / "sha256_manifest.json").read_text(encoding="utf-8"))
        required = {"verdict.json", "metrics.json", "correctness.json"}
        if (
            not isinstance(manifest, dict)
            or not required.issubset(manifest)
            or not verify_run(path)
        ):
            return None
        verdict = json.loads((path / "verdict.json").read_text(encoding="utf-8"))
        checks = json.loads((path / "correctness.json").read_text(encoding="utf-8"))
        metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
        if (
            verdict["status"] != Status.PASS
            or verdict["performance_claim"] is not True
            or checks["finite_loss"] is not True
            or checks["finite_gradients"] is not True
            or metrics["warmup_updates"] != warmup
            or metrics["measured_updates"] != measured
            or metrics["benchmark_semantics_version"] != BENCHMARK_SEMANTICS_VERSION
        ):
            return None
        for key in ("tokens_per_second", "update_time_mean_s", "loss", "grad_norm"):
            value = metrics[key]
            if type(value) not in (int, float) or not math.isfinite(value):
                return None
        if metrics["tokens_per_second"] <= 0 or metrics["update_time_mean_s"] <= 0:
            return None
        return {
            "run_id": path.name,
            "status": Status.PASS,
            "tokens_per_second": metrics["tokens_per_second"],
            "update_time_mean_s": metrics["update_time_mean_s"],
            "temperature_before_after": [
                metrics.get("telemetry_before"),
                metrics.get("telemetry_after"),
            ],
        }
    except (KeyError, TypeError, OSError, ValueError, OverflowError):
        return None


def run_dense_launch_blocks(
    root: Path, *, launches: int = 3, warmup: int = 10, measured: int = 50
) -> tuple[Status, Path]:
    """Run/resume independent launch blocks without overwriting finalized evidence."""
    if launches < 1 or warmup < 0 or measured < 1:
        raise ValueError("launches and measured must be positive and warmup nonnegative")
    seen: set[str] = set()
    output = root / "evidence/local_dense_launch_blocks.json"
    records: list[dict[str, Any]] = []
    if output.exists():
        previous = json.loads(output.read_text(encoding="utf-8"))
        if (
            previous.get("warmup_updates") == warmup
            and previous.get("measured_updates") == measured
            and previous.get("benchmark_semantics_version") == BENCHMARK_SEMANTICS_VERSION
        ):
            for cached in previous.get("launches", []):
                if not isinstance(cached, dict) or cached.get("status") != Status.PASS:
                    continue
                run_id = cached.get("run_id")
                if not isinstance(run_id, str) or run_id in seen or Path(run_id).name != run_id:
                    continue
                run_path = root / "artifacts" / run_id
                if run_id in {"", ".", ".."} or run_path.is_symlink():
                    continue
                saved = _eligible_record(run_path, warmup, measured)
                if saved is not None:
                    records.append(saved)
                    seen.add(run_id)

    while len(records) < launches:
        status, run_path, _ = run_single(root, warmup=warmup, measured=measured)
        record = _eligible_record(run_path, warmup, measured)
        if status is Status.PASS and (record is None or run_path.name in seen):
            status = Status.FAIL
        if status is Status.PASS and record is not None:
            seen.add(run_path.name)
            records.append(record)
        else:
            records.append({"run_id": run_path.name, "status": status})
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(
                {
                    "status": "INCOMPLETE_RESUMABLE",
                    "warmup_updates": warmup,
                    "measured_updates": measured,
                    "benchmark_semantics_version": BENCHMARK_SEMANTICS_VERSION,
                    "launches": records,
                },
                indent=2,
                default=str,
            )
            + "\n",
            encoding="utf-8",
        )
        if status is not Status.PASS:
            return status, output

    values = [float(record["tokens_per_second"]) for record in records]
    value = {
        "status": "PASS",
        "warmup_updates": warmup,
        "measured_updates": measured,
        "benchmark_semantics_version": BENCHMARK_SEMANTICS_VERSION,
        "launches": records,
        "tokens_per_second": summarize_launches(values),
        "statistical_unit": "independent process/function launch block",
        "claim_note": "single-configuration characterization; not a comparative speed claim",
    }
    output.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")
    return Status.PASS, output
