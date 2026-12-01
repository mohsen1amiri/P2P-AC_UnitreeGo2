"""End-to-end matched checkpoint branching tests."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from p2pac.runtime.records import load_steps


REPO = Path(__file__).resolve().parents[1]


def digest(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def test_controlled_checkpoint_forking(tmp_path):

    prefix_steps = 120
    total_steps = 200
    tp = 20

    common = [
        sys.executable,
        "-m", "p2pac.train",
        "--backend", "kinematic",
        "--method", "p2p",
        "--algo", "sac",
        "--experiment", "fork_test",
        "--output-root", str(tmp_path),
        "--seed", "3",
        "--learner-device", "cpu",
        "--t-p", str(tp),
        "--t-d", "0",
        "--kappa0", "1",
        "--no-advantage-gate",
        "--persistent-imitation",
        "--execute-planner",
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

    def launch(extra, expected_success=True):

        proc = subprocess.run(
            common + extra,
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=300,
        )

        if expected_success:
            assert proc.returncode == 0, (
                proc.stdout + "\n" + proc.stderr
            )

        return proc

    def run_dir(variant):

        return (
            tmp_path
            / "fork_test"
            / f"p2p-sac__{variant}"
            / "seed_3"
        )

    # A. Create the immutable shared prefix.

    launch([
        "--variant", "parent",
        "--total-steps", str(prefix_steps),
    ])

    parent = run_dir("parent")

    status = json.loads(
        (parent / "status.json").read_text()
    )

    assert status["state"] == "completed"
    assert status["step"] == prefix_steps

    latest = (
        parent / "checkpoints" / "LATEST"
    ).read_text().strip()

    checkpoint = parent / "checkpoints" / latest

    names = (
        "model.zip",
        "replay_buffer.pkl",
        "trainer_state.pkl",
        "meta.json",
    )

    hashes = {
        name: digest(checkpoint / name)
        for name in names
    }

    prefix_data = load_steps(str(parent))

    np.testing.assert_array_equal(
        prefix_data["t"],
        np.arange(prefix_steps),
    )

    # B. Restore all three continuations from the same parent.

    fork_args = [
        "--fork-from", str(parent),
        "--fork-step", str(prefix_steps),
        "--total-steps", str(total_steps),
    ]

    branches = {
        "hybrid": [],
        "rl_only": [
            "--kappa0", "0",
            "--no-persistent-imitation",
            "--no-execute-planner",
        ],
        "imitation_only": [
            "--actor-objective", "imitation_only",
        ],
    }

    for mode, flags in branches.items():

        launch(
            fork_args
            + ["--variant", mode]
            + flags
        )

        child = run_dir(mode)

        status = json.loads(
            (child / "status.json").read_text()
        )

        assert status["state"] == "completed"
        assert status["step"] == total_steps

        source = json.loads(
            (
                child / "artifacts/fork_source.json"
            ).read_text()
        )

        assert source["parent_checkpoint"] == str(
            checkpoint
        )

        assert source["fork_step"] == prefix_steps
        assert source["continuation_mode"] == mode

        # The complete prefix must be preserved in every branch.

        data = load_steps(str(child))

        np.testing.assert_array_equal(
            data["t"],
            np.arange(total_steps),
        )

        for key in ("obs", "executed_action", "reward"):

            np.testing.assert_array_equal(
                data[key][:prefix_steps],
                prefix_data[key],
            )

        assert not data[
            "executed_by_planner"
        ][prefix_steps:].any()

        if mode == "rl_only":

            assert not data["iota"][prefix_steps:].any()

            np.testing.assert_allclose(
                data["kappa"][prefix_steps:], 0.0
            )

        else:

            assert data["iota"][prefix_steps:].all()

            np.testing.assert_allclose(
                data["kappa"][prefix_steps:], 1.0
            )

        rows = [
            json.loads(line)
            for line in (
                child / "logs/learner.jsonl"
            ).read_text().splitlines()
        ]

        mature = [
            row for row in rows
            if row["timesteps"] > prefix_steps
        ]

        assert mature

        if mode == "imitation_only":

            assert all(
                row["rl_actor_update"] == 0.0
                and row["critic_update"] == 0.0
                and row["entropy_update"] == 0.0
                for row in mature
            )

        else:

            assert all(
                "critic_loss" in row
                and "actor_loss_ac" in row
                for row in mature
            )

        expected_queries = (
            prefix_steps
            if mode == "rl_only"
            else total_steps
        )

        assert mature[-1]["n_planner_queries"] == (
            expected_queries
        )

        assert mature[-1][
            "n_planner_executed_steps"
        ] == tp

        policy_name = (
            f"policy_step_{prefix_steps:010d}.zip"
        )

        assert digest(
            child / "policies" / policy_name
        ) == digest(
            parent / "policies" / policy_name
        )

        assert (child / "final_model.zip").is_file()
        assert (child / "config.json").is_file()
        assert (child / "manifest.json").is_file()

    # C. Confirm that no branch modified the parent checkpoint.

    for name, old_hash in hashes.items():

        assert digest(
            checkpoint / name
        ) == old_hash

    # D. Reject an unmatched seed.

    invalid = launch(
        fork_args
        + ["--variant", "invalid_seed", "--seed", "9"],
        expected_success=False,
    )

    assert invalid.returncode != 0

    assert (
        "Incompatible parent/child configurations"
        in invalid.stderr
    )
