"""Local tests of cooperative checkpointing and Slurm orchestration."""

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from p2pac.runtime.records import load_steps


REPO = Path(__file__).resolve().parents[1]

RUNNER = (
    REPO
    / "p2pac_campaign/jobs/persistent_extensions_v2"
    / "run_group_v2.sh"
)


# ============================================================
# 1. SIMULATED HPC TRAINER
# ============================================================

FAKE_TRAINER = r'''
import json
import sys
import time
from pathlib import Path

args = sys.argv[1:]


def arg(name):
    return args[args.index(name) + 1]


variant = arg("--variant")

seed = arg("--seed")

total = int(arg("--total-steps"))

root = (
    Path(arg("--output-root"))
    / arg("--experiment")
    / ("p2p-sac__" + variant)
    / ("seed_" + seed)
)

root.mkdir(parents=True, exist_ok=True)

if variant == "failure":
    sys.exit(1)

if variant == "false_success":
    sys.exit(0)

if variant == "waiting":

    (root / "ready").touch()

    stop_file = Path(arg("--stop-file"))

    deadline = time.monotonic() + 30

    while not stop_file.exists():

        if time.monotonic() > deadline:
            sys.exit(2)

        time.sleep(0.05)

    state = "preempted"
    step = 50
    rc = 3

else:

    state = "completed"
    step = total
    rc = 0

name = f"step_{step:010d}"

ckpt = root / "checkpoints" / name
ckpt.mkdir(parents=True, exist_ok=True)

for filename in (
    "model.zip",
    "replay_buffer.pkl",
    "trainer_state.pkl",
):

    (ckpt / filename).write_text("test data")

(ckpt / "meta.json").write_text(
    json.dumps({"t": step})
)

(root / "checkpoints" / "LATEST").write_text(
    name
)

(root / "status.json").write_text(
    json.dumps({
        "state": state,
        "step": step,
        "last_checkpoint_step": step,
    })
)

if rc == 0:

    (root / "final_model.zip").write_text(
        "test model"
    )

    (root / "policies").mkdir(exist_ok=True)

    (
        root / "policies"
        / f"policy_step_{step:010d}.zip"
    ).write_text("test policy")

sys.exit(rc)
'''


def prepare_fake_runner(tmp_path, variant):

    fake = tmp_path / "fake_trainer.py"

    fake.write_text(FAKE_TRAINER)

    jobs = tmp_path / "jobs.txt"

    rows = []

    for seed in range(3):

        args = [
            "python", "-m", "p2pac.train",
            "--method", "p2p",
            "--algo", "sac",
            "--output-root", "runs",
            "--experiment", "runner_test",
            "--variant", variant,
            "--seed", str(seed),
            "--total-steps", "100",
        ]

        rows.append(shlex.join(args))

    jobs.write_text(
        "\n".join(rows) + "\n"
    )

    # Stub scontrol: no real Slurm command is executed.

    bin_dir = tmp_path / "bin"

    bin_dir.mkdir()

    scontrol = bin_dir / "scontrol"

    scontrol.write_text(
        '#!/bin/sh\n'
        'printf "%s\\n" "$*" > "$REQUEUE_RECORD"\n'
    )

    scontrol.chmod(0o755)

    requeue_record = (
        tmp_path / "requeue.txt"
    )

    env = dict(os.environ)

    env.update({
        "TEST_PYTHON": sys.executable,
        "TEST_TRAINER": str(fake),
        "REQUEUE_RECORD": str(requeue_record),
        "SLURM_ARRAY_JOB_ID": "999999",
        "SLURM_ARRAY_TASK_ID": "0",
        "PATH": (
            str(bin_dir)
            + os.pathsep
            + env.get("PATH", "")
        ),
    })

    command = [
        "bash",
        "-c",
        (
            'p2pac_run() { '
            '"$TEST_PYTHON" "$TEST_TRAINER" "$@"; '
            '}; '
            'export -f p2pac_run; '
            'exec "$@"'
        ),
        "test-runner",
        "bash",
        str(RUNNER),
        str(jobs),
        "0",
        "3",
        "0",
    ]

    return command, env, requeue_record


# ============================================================
# 2. SUCCESSFUL AND UNSUCCESSFUL JOB GROUPS
# ============================================================

@pytest.mark.parametrize(
    "variant, expected_rc",
    [
        ("success", 0),
        ("failure", 1),
        ("false_success", 1),
    ],
)
def test_runner_result_verification(
    tmp_path,
    variant,
    expected_rc,
):

    command, env, record = prepare_fake_runner(
        tmp_path, variant
    )

    proc = subprocess.run(
        command,
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert proc.returncode == expected_rc, (
        proc.stdout + "\n" + proc.stderr
    )

    assert not record.exists()


# ============================================================
# 3. COOPERATIVE REQUEUE
# ============================================================

def test_runner_cooperative_requeue(tmp_path):

    command, env, record = prepare_fake_runner(
        tmp_path,
        "waiting",
    )

    proc = subprocess.Popen(
        command,
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:

        deadline = time.monotonic() + 15

        parent = (
            tmp_path
            / "runs/runner_test/p2p-sac__waiting"
        )

        while not all(
            (parent / f"seed_{seed}" / "ready").exists()
            for seed in range(3)
        ):

            assert proc.poll() is None

            assert time.monotonic() < deadline

            time.sleep(0.05)

        proc.send_signal(signal.SIGUSR1)

        stdout, stderr = proc.communicate(
            timeout=30
        )

        assert proc.returncode == 0, (
            stdout + "\n" + stderr
        )

        assert record.read_text().strip() == (
            "requeue 999999_0"
        )

        assert "interrupted=3" in stdout

        for seed in range(3):

            status = json.loads(
                (
                    parent
                    / f"seed_{seed}"
                    / "status.json"
                ).read_text()
            )

            assert status["state"] == "preempted"

            assert status[
                "last_checkpoint_step"
            ] == 50

    finally:

        if proc.poll() is None:

            proc.terminate()

            proc.communicate(timeout=30)


# ============================================================
# 4. REAL KINEMATIC CHECKPOINT AND RESTORATION
# ============================================================

def test_real_cooperative_checkpoint_and_resume(
    tmp_path,
):

    stop_file = tmp_path / "STOP"

    stop_file.touch()

    common = [
        sys.executable, "-m", "p2pac.train",
        "--backend", "kinematic",
        "--method", "p2p",
        "--algo", "sac",
        "--experiment", "stop_test",
        "--output-root", str(tmp_path / "runs"),
        "--seed", "0",
        "--learner-device", "cpu",
        "--total-steps", "80",
        "--t-p", "20",
        "--t-d", "0",
        "--kappa0", "1",
        "--persistent-imitation",
        "--no-advantage-gate",
        "--buffer", "dual",
        "--buffer-size", "512",
        "--planner-buffer-capacity", "128",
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

    root = (
        tmp_path
        / "runs/stop_test/p2p-sac/seed_0"
    )

    first = subprocess.run(
        common + [
            "--stop-file", str(stop_file)
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert first.returncode == 3, (
        first.stdout + "\n" + first.stderr
    )

    status = json.loads(
        (root / "status.json").read_text()
    )

    assert status["state"] == "preempted"

    assert "cooperative stop requested" in first.stdout

    assert (
        root / "checkpoints/LATEST"
    ).is_file()

    # Simulate the next Slurm allocation, which receives
    # a new stop-file path that does not yet exist.

    stop_file.unlink()

    second = subprocess.run(
        common + [
            "--stop-file",
            str(tmp_path / "NEW_STOP"),
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=180,
    )

    assert second.returncode == 0, (
        second.stdout + "\n" + second.stderr
    )

    status = json.loads(
        (root / "status.json").read_text()
    )

    assert status["state"] == "completed"

    assert status["step"] == 80

    events = [
        json.loads(line)
        for line in (
            root / "events.jsonl"
        ).read_text().splitlines()
    ]

    assert any(
        event["event"] == "resumed"
        for event in events
    )

    data = load_steps(str(root))

    assert list(data["t"]) == list(range(80))
