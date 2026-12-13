from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from nccl_guard.data.core import SampleSchedule
from nccl_guard.hashing import file_sha256


def _validated_ranks(payload: dict[str, Any], *, restarted: bool) -> dict[int, dict[str, Any]]:
    """Check the fixed recovery worker protocol independently on both runs."""
    rows = payload.get("ranks")
    world = payload.get("world_size")
    if (
        payload.get("status") != "PASS"
        or payload.get("same_world_size_recovery") is not True
        or type(world) is not int
        or world < 1
        or not isinstance(rows, list)
        or len(rows) != world
    ):
        return {}
    schedule = SampleSchedule(41, 6, world)
    ranks: dict[int, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, dict):
            return {}
        rank = row.get("rank")
        restarts = row.get("restart_count")
        loss = row.get("last_loss")
        if (
            type(rank) is not int
            or rank not in range(world)
            or rank in ranks
            or type(restarts) is not int
            or restarts != int(restarted)
            or row.get("finite_loss") is not True
            or isinstance(loss, bool)
            or not isinstance(loss, (float, int))
            or not math.isfinite(loss)
            or row.get("no_duplicate_or_skip") is not True
            or row.get("global_step") != schedule.updates
            or row.get("data_cursor") != world * schedule.updates
            or row.get("consumed_sample_ids")
            != [step[0] for step in schedule.for_dp_rank(rank, world)]
            or any(
                not isinstance(row.get(key), str) or not row[key]
                for key in (
                    "model_fingerprint",
                    "optimizer_fingerprint",
                    "scheduler_fingerprint",
                    "rng_fingerprint",
                )
            )
        ):
            return {}
        ranks[rank] = row
    return ranks


def compare(reference: Path, recovered: Path) -> dict[str, object]:
    ref = json.loads((reference / "recovery.json").read_text(encoding="utf-8"))
    got = json.loads((recovered / "recovery.json").read_text(encoding="utf-8"))
    ref_ranks = _validated_ranks(ref, restarted=False)
    got_ranks = _validated_ranks(got, restarted=True)
    rank_checks: dict[str, bool] = {}
    for rank, expected in ref_ranks.items():
        actual = got_ranks.get(rank, {})
        rank_checks[str(rank)] = (
            actual.get("global_step") == expected["global_step"]
            and actual.get("data_cursor") == expected["data_cursor"]
            and actual.get("consumed_sample_ids") == expected["consumed_sample_ids"]
            and actual.get("model_fingerprint") == expected["model_fingerprint"]
            and actual.get("optimizer_fingerprint") == expected["optimizer_fingerprint"]
            and actual.get("scheduler_fingerprint") == expected["scheduler_fingerprint"]
            and actual.get("rng_fingerprint") == expected["rng_fingerprint"]
            and math.isclose(
                float(actual.get("last_loss", math.inf)),
                float(expected["last_loss"]),
                rel_tol=1e-6,
                abs_tol=1e-7,
            )
        )
    result: dict[str, object] = {
        "status": "PASS"
        if rank_checks and ref_ranks.keys() == got_ranks.keys() and all(rank_checks.values())
        else "FAIL",
        "rank_checks": rank_checks,
        "verified": [
            "global_step",
            "data_cursor",
            "sample_ids_no_duplicate_or_skip",
            "model_state_fingerprint",
            "optimizer_state_fingerprint",
            "scheduler_state_fingerprint",
            "rng_state_fingerprint",
            "subsequent_loss",
        ],
        "world_size_changing_recovery": "NOT_VERIFIED",
    }
    comparison = recovered / "reference_comparison.json"
    comparison.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    hashes = {
        item.name: file_sha256(item)
        for item in sorted(recovered.iterdir())
        if item.is_file() and item.name != "sha256_manifest.json"
    }
    (recovered / "sha256_manifest.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--recovered", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.reference, args.recovered)
    print(json.dumps(result))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
