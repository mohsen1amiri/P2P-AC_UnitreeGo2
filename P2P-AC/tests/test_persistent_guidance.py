"""Integration tests for persistent and advantage-gated P2P-AC."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from p2pac.algos.schedule import P2PConfig
from p2pac.runtime.records import load_steps


REPO = Path(__file__).resolve().parents[1]


# ============================================================
# 1. SCHEDULE VERIFICATION
# ============================================================

@pytest.mark.parametrize(
    "advantage_gate,persistent_imitation,kappa0",
    [
        (True, False, 10.0),
        (False, True, 10.0),
        (False, True, 5.0),
    ],
)
def test_persistent_schedule(
    advantage_gate,
    persistent_imitation,
    kappa0,
):
    cfg = P2PConfig(
        t_p=400,
        t_d=0,
        kappa0=kappa0,
        advantage_gate=advantage_gate,
        persistent_imitation=persistent_imitation,
    )

    assert cfg.persistent_guidance

    for t in [0, 399, 400, 1000, 5000000]:
        assert cfg.kappa(t) == kappa0
        assert cfg.queries_planner(t)
        assert cfg.executes_planner(t) == (t < 400)
        assert cfg.routes_to_planner_buffer(t) == (t < 400)

    assert cfg.phase(399) == 0
    assert cfg.phase(400) == 2


def test_legacy_schedule_preserved():
    cfg = P2PConfig(
        t_p=400,
        t_d=200,
        kappa0=10.0,
    )

    assert not cfg.persistent_guidance
    assert cfg.kappa(0) == 10.0
    assert cfg.kappa(400) == 10.0
    assert cfg.kappa(500) == 5.0
    assert cfg.kappa(600) == 0.0
    assert cfg.kappa(1000000) == 0.0
    assert not cfg.queries_planner(600)


# ============================================================
# 2. END-TO-END TRAINING TESTS
# ============================================================

@pytest.mark.parametrize(
    "algo,gated,kappa0",
    [
        ("sac", True, 10.0),
        ("td3", True, 10.0),
        ("ddpg", True, 10.0),
        ("sac", False, 10.0),
        ("sac", False, 5.0),
    ],
    ids=[
        "gated-sac",
        "gated-td3",
        "gated-ddpg",
        "persistent-ungated-10",
        "persistent-ungated-5",
    ],
)
def test_persistent_training(tmp_path, algo, gated, kappa0):

    tp = 400
    total = 1500

    flag = (
        "--advantage-gate"
        if gated else "--persistent-imitation"
    )

    cmd = [
        sys.executable, "-m", "p2pac.train",
        "--backend", "kinematic",
        "--method", "p2p",
        "--algo", algo,
        "--seed", "0",
        "--experiment", "persistent_test",
        "--output-root", str(tmp_path),
        "--total-steps", str(total),
        "--t-p", str(tp),
        "--t-d", "0",
        "--kappa0", str(kappa0),
        flag,
        "--gate-tau", "1.0",
        "--buffer", "dual",
        "--buffer-size", "10000",
        "--planner-buffer-capacity", "2000",
        "--planner-batch-fraction", "0.5",
        "--batch-size", "64",
        "--net-arch", "32", "32",
        "--eval-mode", "snapshot",
        "--eval-every", "750",
        "--eval-episodes", "1",
        "--eval-final-episodes", "1",
        "--max-episode-steps", "200",
        "--checkpoint-every", "750",
        "--learner-log-every", "100",
        "--log-steps", "all",
    ]

    proc = subprocess.run(
        cmd,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert proc.returncode == 0, (
        proc.stdout + "\n" + proc.stderr
    )

    run = (
        tmp_path
        / "persistent_test"
        / f"p2p-{algo}"
        / "seed_0"
    )

    # --------------------------------------------------------
    # A. Verify successful training completion
    # --------------------------------------------------------

    status = json.loads(
        (run / "status.json").read_text()
    )

    assert status["state"] == "completed"
    assert int(status["step"]) == total

    assert (run / "final_model.zip").is_file()

    # --------------------------------------------------------
    # B. Verify environment-step semantics
    # --------------------------------------------------------

    d = load_steps(str(run))
    t = d["t"]

    np.testing.assert_array_equal(
        t, np.arange(total)
    )

    assert d["executed_by_planner"][t < tp].all()

    assert not d[
        "executed_by_planner"
    ][t >= tp].any()

    # Every transition retains a planner label.
    assert d["iota"].all()

    # The base imitation coefficient never decays.
    np.testing.assert_allclose(
        d["kappa"], kappa0
    )

    # --------------------------------------------------------
    # C. Verify learner diagnostics
    # --------------------------------------------------------

    rows = [
        json.loads(line)
        for line in (
            run / "logs/learner.jsonl"
        ).read_text().splitlines()
    ]

    early = [
        r for r in rows
        if r["timesteps"] < tp
        and "advantage_gate_mean" in r
    ]

    mature = [
        r for r in rows
        if r["timesteps"] >= tp + 200
        and "advantage_gate_mean" in r
    ]

    assert early, "Missing initial-phase diagnostics"
    assert mature, "Missing mature-phase diagnostics"

    for r in early:
        assert np.isclose(
            r["advantage_gate_mean"], 1.0
        )

        assert np.isclose(
            r["effective_imitation_weight"], kappa0
        )

    for r in mature:

        gate = r["advantage_gate_mean"]
        weight = r["effective_imitation_weight"]

        assert np.isfinite(gate)
        assert np.isfinite(weight)
        assert 0 <= gate <= 1

        assert np.isclose(
            weight,
            kappa0 * gate,
            atol=1e-6,
        )

        for key in [
            "critic_loss",
            "actor_loss_ac",
            "actor_loss_total",
            "imitation_loss",
        ]:
            assert np.isfinite(r[key]), key

        assert np.isclose(r["kappa"], kappa0)
        assert np.isclose(r["batch_frac_iota"], 1.0)

        assert np.isclose(
            r["batch_frac_planner_buffer"], 0.5
        )

        if gated:
            assert np.isfinite(
                r["planner_advantage_mean"]
            )
        else:
            assert np.isclose(gate, 1.0)
            assert np.isclose(weight, kappa0)

    if gated:
        assert any(
            0 < r["advantage_gate_mean"] < 1
            for r in mature
        ), "Gate did not produce an interior sigmoid value"

    # --------------------------------------------------------
    # D. Verify dual-buffer occupancy and planner counters
    # --------------------------------------------------------

    last = rows[-1]

    assert last["timesteps"] == total
    assert last["n_planner_buffer"] == tp
    assert last["n_online_buffer"] == total - tp

    assert last["n_planner_queries"] == total
    assert last["n_planner_executed_steps"] == tp

    assert last["n_planner_queries_after_removal"] == 0

    # --------------------------------------------------------
    # E. Verify phase-transition events
    # --------------------------------------------------------

    events = [
        json.loads(line)
        for line in (
            run / "events.jsonl"
        ).read_text().splitlines()
    ]

    expected = (
        "advantage_gate_activated"
        if gated else "persistent_imitation_mature"
    )

    names = [r["event"] for r in events]

    assert names.count(expected) == 1
    assert "planner_removed" not in names

    milestone = next(
        r for r in events
        if r["event"] == expected
    )

    assert milestone["step"] == tp

    # --------------------------------------------------------
    # F. Verify episode log availability
    # --------------------------------------------------------

    with (run / "logs/episodes.csv").open() as f:
        episodes = list(csv.DictReader(f))

    assert episodes, "Missing training episodes"

    print(
        f"\nPASS: {algo.upper()} | "
        f"gated={gated} | "
        f"kappa0={kappa0} | "
        f"final gate={last['advantage_gate_mean']:.4f} | "
        f"effective weight="
        f"{last['effective_imitation_weight']:.4f}"
    )
