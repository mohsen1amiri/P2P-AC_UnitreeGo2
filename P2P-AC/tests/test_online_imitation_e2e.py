"""End-to-end verification of H1 online imitation learning."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from p2pac.runtime.records import load_steps


REPO = Path(__file__).resolve().parents[1]


def test_online_imitation_from_scratch(tmp_path):

    total = 120

    cmd = [
        sys.executable,
        "-m", "p2pac.train",
        "--backend", "kinematic",
        "--method", "p2p",
        "--algo", "sac",
        "--experiment", "online_imitation_test",
        "--variant", "H1",
        "--output-root", str(tmp_path),
        "--seed", "0",
        "--learner-device", "cpu",
        "--total-steps", str(total),
        "--t-p", "20",
        "--t-d", "0",
        "--kappa0", "1",
        "--no-advantage-gate",
        "--persistent-imitation",
        "--no-execute-planner",
        "--actor-objective", "imitation_only",
        "--imitation-space", "logit",
        "--buffer", "dual",
        "--buffer-size", "512",
        "--planner-buffer-capacity", "128",
        "--planner-batch-fraction", "0.5",
        "--learning-starts", "10",
        "--batch-size", "16",
        "--net-arch", "16", "16",
        "--reap-iterations", "2",
        "--eval-mode", "snapshot",
        "--eval-every", "40",
        "--eval-episodes", "1",
        "--eval-final-episodes", "1",
        "--checkpoint-every", "40",
        "--learner-log-every", "20",
        "--max-episode-steps", "40",
        "--log-steps", "all",
    ]

    proc = subprocess.run(
        cmd,
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert proc.returncode == 0, (
        proc.stdout + "\n" + proc.stderr
    )

    root = (
        tmp_path
        / "online_imitation_test"
        / "p2p-sac__H1"
        / "seed_0"
    )

    status = json.loads(
        (root / "status.json").read_text()
    )

    assert status["state"] == "completed"
    assert status["step"] == total

    assert (root / "final_model.zip").is_file()

    data = load_steps(str(root))

    np.testing.assert_array_equal(
        data["t"],
        np.arange(total),
    )

    # Every state visited online receives a planner label.

    assert data["iota"].all()

    # The planner must never execute an action.

    assert not data[
        "executed_by_planner"
    ].any()

    np.testing.assert_allclose(
        data["kappa"],
        1.0,
    )

    rows = [
        json.loads(line)
        for line in (
            root / "logs/learner.jsonl"
        ).read_text().splitlines()
    ]

    assert rows

    for row in rows:

        assert row["rl_actor_update"] == 0.0
        assert row["critic_update"] == 0.0
        assert row["entropy_update"] == 0.0

        assert row["imitation_actor_update"] == 1.0

        assert "critic_loss" not in row
        assert "actor_loss_ac" not in row

        assert np.isfinite(
            row["imitation_loss"]
        )

        assert row["batch_frac_iota"] == 1.0

        assert (
            row["batch_frac_planner_buffer"]
            == 0.0
        )

    last = rows[-1]

    assert last["timesteps"] == total

    assert last["n_planner_queries"] == total

    assert last["n_planner_executed_steps"] == 0

    assert last["n_planner_buffer"] == 0

    assert last["n_online_buffer"] == total

    assert (
        root
        / "policies"
        / f"policy_step_{total:010d}.zip"
    ).is_file()

    print(
        "H1 verified: online planner supervision, "
        "zero planner execution, zero RL optimization."
    )
