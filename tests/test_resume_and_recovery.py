import json
import math
from pathlib import Path

import pytest

from nccl_guard import qualification
from nccl_guard.data.core import SampleSchedule
from nccl_guard.evidence.writer import RunWriter
from nccl_guard.recovery.compare import compare
from nccl_guard.status import Status


def _launch(root, verdict="PASS", throughput=1234, eligible=True):
    with RunWriter(root, "single") as writer:
        writer.json(
            "metrics.json",
            {
                "warmup_updates": 10,
                "measured_updates": 50,
                "benchmark_semantics_version": qualification.BENCHMARK_SEMANTICS_VERSION,
                "tokens_per_second": throughput,
                "update_time_mean_s": 0.1,
                "loss": 1,
                "grad_norm": 2,
            },
        )
        writer.json("correctness.json", {"finite_loss": True, "finite_gradients": True})
        writer.finalize({"status": verdict, "performance_claim": eligible})
    return writer.path


def test_resume_checks_each_unique_artifact(tmp_path: Path, monkeypatch):
    good = _launch(tmp_path)
    paths = [
        good,
        good,
        _launch(tmp_path, verdict="FAIL"),
        _launch(tmp_path, eligible=False),
        _launch(tmp_path, throughput=math.nan),
        _launch(tmp_path, throughput=None),
    ]
    evidence = tmp_path / "evidence/local_dense_launch_blocks.json"
    evidence.parent.mkdir()
    evidence.write_text(
        json.dumps(
            {
                "warmup_updates": 10,
                "measured_updates": 50,
                "benchmark_semantics_version": qualification.BENCHMARK_SEMANTICS_VERSION,
                "launches": [
                    {"run_id": path.name, "status": "PASS", "tokens_per_second": 9999}
                    for path in paths
                ],
            }
        )
    )
    monkeypatch.setattr(
        qualification,
        "run_single",
        lambda root, **kwargs: (Status.PASS, _launch(root, throughput=2345), {}),
    )
    status, output = qualification.run_dense_launch_blocks(tmp_path, launches=2)
    assert status == Status.PASS
    assert [r["tokens_per_second"] for r in json.loads(output.read_text())["launches"]] == [
        1234,
        2345,
    ]


def _recovery(restart):
    ranks = []
    for rank in range(2):
        ranks.append(
            {
                "rank": rank,
                "restart_count": restart,
                "global_step": 6,
                "data_cursor": 12,
                "consumed_sample_ids": [
                    row[0] for row in SampleSchedule(41, 6, 2).for_dp_rank(rank, 2)
                ],
                "no_duplicate_or_skip": True,
                "finite_loss": True,
                "last_loss": 1.0,
                "model_fingerprint": "m",
                "optimizer_fingerprint": "o",
                "scheduler_fingerprint": "s",
                "rng_fingerprint": "r",
            }
        )
    return {"ranks": ranks, "status": "PASS", "world_size": 2, "same_world_size_recovery": True}


@pytest.mark.parametrize(
    "defect", ["missing", "extra", "duplicate", "status", "restart", "order", "loss", None]
)
def test_elastic_comparison_fails_closed(tmp_path, defect):
    reference, recovered = tmp_path / "ref", tmp_path / "got"
    reference.mkdir()
    recovered.mkdir()
    ref, got = _recovery(0), _recovery(1)
    if defect == "missing":
        got["ranks"].pop()
        ref["ranks"].pop()
    if defect == "extra":
        got["ranks"].append({"rank": 2})
    if defect == "duplicate":
        for case in (ref, got):
            case["ranks"][1] = case["ranks"][0]
    if defect == "status":
        got["status"] = "FAIL"
    if defect == "restart":
        got["ranks"][0]["restart_count"] = 0
    if defect == "order":
        for case in (ref, got):
            case["ranks"][0]["consumed_sample_ids"].reverse()
    if defect == "loss":
        for case in (ref, got):
            case["ranks"][0]["last_loss"] = math.inf
    (reference / "recovery.json").write_text(json.dumps(ref))
    (recovered / "recovery.json").write_text(json.dumps(got))
    assert compare(reference, recovered)["status"] == ("PASS" if defect is None else "FAIL")
