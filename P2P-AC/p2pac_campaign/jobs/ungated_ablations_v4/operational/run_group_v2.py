"""Cooperative Slurm training-group runner.

Runs on the HPC host and uses the exported p2pac_run
container-launch function.

No third-party Python packages are required on the host.
"""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def log(message):

    print(
        f"[campaign-v2] {message}",
        flush=True,
    )


def arg_value(args, name):

    if args.count(name) != 1:
        raise RuntimeError(
            f"Expected exactly one {name}"
        )

    return args[args.index(name) + 1]


def read_json(path):

    with Path(path).open() as f:
        return json.load(f)


def run_directory(args):

    if "--run-dir" in args:

        return Path(
            arg_value(args, "--run-dir")
        ).resolve()

    output = Path(
        arg_value(args, "--output-root")
    )

    experiment = arg_value(
        args, "--experiment"
    )

    method = arg_value(args, "--method")
    algo = arg_value(args, "--algo")
    variant = arg_value(args, "--variant")
    seed = arg_value(args, "--seed")

    name = f"{method}-{algo}"

    if variant:
        name += f"__{variant}"

    return (
        output / experiment / name / f"seed_{seed}"
    ).resolve()


def require_file(path):

    path = Path(path)

    if not path.is_file():
        raise RuntimeError(f"Missing file: {path}")

    if path.stat().st_size <= 0:
        raise RuntimeError(f"Empty file: {path}")


def verify_result(args, exit_code, *, cooperative_stop=False, initial_latest=None):

    root = run_directory(args)

    total = int(
        arg_value(args, "--total-steps")
    )

    status = read_json(
        root / "status.json"
    )

    # Isaac/container shutdown can mask EXIT_PREEMPTED
    # as exit zero. Accept this only after a requested
    # cooperative stop and verified fresh checkpoint.
    masked_preemption = (
        exit_code == 0
        and cooperative_stop
        and status.get("state") == "preempted"
    )

    if masked_preemption:
        exit_code = 3

    if exit_code == 0:

        if status.get("state") != "completed":
            raise RuntimeError(
                f"Exit 0 but run not completed: {root}"
            )

        if int(status.get("step", -1)) != total:
            raise RuntimeError(
                f"Incorrect completion step: {root}"
            )

        require_file(
            root / "final_model.zip"
        )

        require_file(
            root / "policies"
            / f"policy_step_{total:010d}.zip"
        )

    elif exit_code == 3:

        if status.get("state") != "preempted":
            raise RuntimeError(
                f"Exit 3 without preempted status: {root}"
            )

    else:

        raise RuntimeError(
            f"Unexpected process exit: {exit_code}"
        )

    latest = (
        root / "checkpoints" / "LATEST"
    ).read_text().strip()

    if not latest.startswith("step_"):
        raise RuntimeError(
            f"Invalid checkpoint pointer: {latest}"
        )

    if Path(latest).name != latest:
        raise RuntimeError(
            f"Invalid checkpoint path: {latest}"
        )

    checkpoint = root / "checkpoints" / latest

    for name in (
        "model.zip",
        "replay_buffer.pkl",
        "trainer_state.pkl",
        "meta.json",
    ):

        require_file(checkpoint / name)

    meta = read_json(
        checkpoint / "meta.json"
    )

    step = int(meta["t"])

    if latest != f"step_{step:010d}":
        raise RuntimeError(
            "Checkpoint name and metadata disagree"
        )

    if not 0 <= step <= total:
        raise RuntimeError(
            f"Invalid checkpoint step: {step}"
        )

    if int(
        status.get("last_checkpoint_step", -1)
    ) != step:

        raise RuntimeError(
            "Status and checkpoint metadata disagree"
        )

    if masked_preemption:
        if meta.get("tag") != "preemption":
            raise RuntimeError(
                "Masked preemption requires a preemption checkpoint"
            )

        if latest == initial_latest or step <= 0:
            raise RuntimeError(
                "No fresh preemption checkpoint"
            )

        if int(status.get("step", -1)) not in (step, step + 1):
            raise RuntimeError(
                "Preempted status step and checkpoint disagree"
            )

    if exit_code == 0 and step != total:

        raise RuntimeError(
            "Final checkpoint is not at target step"
        )

    if masked_preemption:
        log("Cooperative preemption verified despite raw exit=0")

    log(
        f"VERIFIED exit={exit_code} "
        f"checkpoint={step} run={root}"
    )

    return exit_code


def main():

    if len(sys.argv) != 5:

        raise SystemExit(
            "Usage: run_group_v2.py "
            "JOBS_FILE GROUP K STAGGER"
        )

    jobs_file = Path(sys.argv[1])

    group = int(sys.argv[2])
    k = int(sys.argv[3])
    stagger = float(sys.argv[4])

    if group < 0 or k <= 0 or stagger < 0:
        raise ValueError(
            "Invalid group, K or stagger"
        )

    lines = [
        line.strip()
        for line in jobs_file.read_text().splitlines()
        if line.strip()
    ]

    start = group * k

    selected = lines[start:start + k]

    if len(selected) != k:
        raise RuntimeError(
            "Incomplete or nonexistent GPU group"
        )

    commands = [
        shlex.split(line)
        for line in selected
    ]

    for args in commands:

        if args[:3] != [
            "python", "-m", "p2pac.train"
        ]:

            raise RuntimeError(
                "Unexpected training command"
            )

        if "--stop-file" in args:
            raise RuntimeError(
                "Stop-file path must be assigned "
                "by the runner"
            )

    roots = [
        run_directory(args)
        for args in commands
    ]

    if len(set(roots)) != k:
        raise RuntimeError(
            "Duplicate run directories"
        )


    for args, root in zip(commands, roots):
        if not root.exists():
            continue

        status = read_json(root / "status.json")

        if status.get("state") == "completed":
            verify_result(args, 0)
            continue

        latest = (root / "checkpoints/LATEST").read_text().strip()

        if not latest.startswith("step_") or Path(latest).name != latest:
            raise RuntimeError("Invalid checkpoint pointer")

        checkpoint = root / "checkpoints" / latest

        for name in (
            "model.zip", "replay_buffer.pkl",
            "trainer_state.pkl", "meta.json",
        ):
            require_file(checkpoint / name)

        meta = read_json(checkpoint / "meta.json")
        step = int(meta["t"])

        if latest != f"step_{step:010d}":
            raise RuntimeError("Checkpoint metadata mismatch")

        if not 0 <= step <= int(arg_value(args, "--total-steps")):
            raise RuntimeError("Invalid checkpoint step")

        if "--resume" in args:
            args[args.index("--resume") + 1] = "must"
        else:
            args.extend(["--resume", "must"])

    # The stop file must reside inside the worktree
    # because the container binds this directory.

    control_root = (
        Path.cwd()
        / "p2pac_campaign"
        / "logs"
        / "ungated_ablations_v4"
        / "control"
    )

    control_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    control_dir = Path(
        tempfile.mkdtemp(
            prefix="group_",
            dir=control_root,
        )
    )

    stop_file = control_dir / "STOP"

    stop_requested = False
    stop_announced = False

    def request_stop(signum, frame):

        nonlocal stop_requested

        stop_requested = True

    signal.signal(
        signal.SIGUSR1,
        request_stop,
    )

    signal.signal(
        signal.SIGTERM,
        request_stop,
    )

    active = {}
    initial_latest = {}
    next_task = 0
    completed = 0
    interrupted = 0
    failed = False

    next_launch = time.monotonic()

    log(f"Group: {group}")
    log(f"Tasks: {k}")
    log(f"Stop file: {stop_file}")

    try:

        while active or next_task < k:

            if (
                stop_requested or failed
            ) and not stop_announced:

                stop_file.touch()

                stop_announced = True

                log(
                    "Cooperative stop requested; "
                    "waiting for trainers"
                )

            if (
                not stop_requested
                and not failed
                and next_task < k
                and time.monotonic() >= next_launch
            ):

                args = commands[next_task]

                log(
                    f"Starting task {next_task + 1}/{k}: "
                    f"{run_directory(args)}"
                )

                pointer = roots[next_task] / "checkpoints" / "LATEST"

                initial_latest[next_task] = (
                    pointer.read_text().strip()
                    if pointer.is_file()
                    else None
                )

                process = subprocess.Popen(
                    [
                        "bash",
                        "-c",
                        'p2pac_run "$@"',
                        "p2pac-v2",
                        *args,
                        "--stop-file",
                        str(stop_file),
                    ]
                )

                active[next_task] = process

                next_task += 1

                next_launch = (
                    time.monotonic() + stagger
                )

            for index, process in list(
                active.items()
            ):

                rc = process.poll()

                if rc is None:
                    continue

                del active[index]

                log(
                    f"Task {index} "
                    f"pid={process.pid} exit={rc}"
                )

                try:

                    rc = verify_result(
                        commands[index],
                        rc,
                        cooperative_stop=(
                            stop_requested
                            and stop_announced
                            and not failed
                        ),
                        initial_latest=initial_latest[index],
                    )

                    if rc == 0:

                        completed += 1

                    elif rc == 3:

                        interrupted += 1
                        stop_requested = True

                except Exception as exc:

                    failed = True

                    log(
                        f"ERROR task {index}: {exc}"
                    )

            if not active and (
                stop_requested or failed
            ):

                break

            if active or next_task < k:

                time.sleep(0.25)

        log(
            f"Summary: completed={completed}, "
            f"interrupted={interrupted}, "
            f"not_started={k-next_task}, "
            f"failed={failed}"
        )

        # A real failure must never release afterok
        # dependencies or trigger endless requeue loops.

        if failed:
            return 1

        # All processes completed and passed verification.

        if completed == k:

            log("All training tasks verified completed")

            return 0

        # Some tasks were interrupted or not yet started.

        if stop_requested:

            array_id = os.environ.get(
                "SLURM_ARRAY_JOB_ID"
            )

            task_id = os.environ.get(
                "SLURM_ARRAY_TASK_ID"
            )

            if array_id and task_id is not None:

                job = f"{array_id}_{task_id}"

                log(f"Requesting requeue: {job}")

                result = subprocess.run(
                    ["scontrol", "requeue", job],
                    check=False,
                )

                return result.returncode

            log(
                "No Slurm array context; "
                "returning preempted exit code"
            )

            return 3

        log("ERROR: incomplete group")

        return 1

    finally:

        # Never remove the stop file while a trainer
        # may still need to read it.

        if not active:

            shutil.rmtree(
                control_dir,
                ignore_errors=True,
            )

        else:

            stop_file.touch()


if __name__ == "__main__":

    sys.exit(main())
