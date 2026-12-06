"""Regression tests for masked cooperative-preemption exit codes."""

import importlib.util
import json
import os
import shlex
import sys
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


RUNNER = (
    Path(__file__).resolve().parents[1]
    / "p2pac_campaign/jobs/persistent_extensions_v2"
    / "run_group_v2.py"
)

spec = importlib.util.spec_from_file_location(
    "v2_masked_preemption_runner", RUNNER
)

runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class MaskedPreemptionTests(unittest.TestCase):

    def setUp(self):

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

        self.base = Path(self.tmp.name)
        self.root = self.base / "run"

        self.args = [
            "python", "-m", "p2pac.train",
            "--run-dir", str(self.root),
            "--total-steps", "1000",
        ]

    def write_state(
        self,
        step=500,
        tag="preemption",
        state="preempted",
        status_step=None,
    ):

        latest = f"step_{step:010d}"

        checkpoint = (
            self.root / "checkpoints" / latest
        )

        checkpoint.mkdir(
            parents=True, exist_ok=True
        )

        for name in (
            "model.zip",
            "replay_buffer.pkl",
            "trainer_state.pkl",
        ):
            (checkpoint / name).write_bytes(b"test")

        (checkpoint / "meta.json").write_text(
            json.dumps({
                "t": step,
                "tag": tag,
            })
        )

        (
            self.root / "checkpoints/LATEST"
        ).write_text(latest)

        (self.root / "status.json").write_text(
            json.dumps({
                "state": state,
                "step": (
                    step if status_step is None
                    else status_step
                ),
                "last_checkpoint_step": step,
            })
        )

        if state == "completed":

            (
                self.root / "final_model.zip"
            ).write_bytes(b"test")

            policies = self.root / "policies"
            policies.mkdir(exist_ok=True)

            (
                policies
                / f"policy_step_{step:010d}.zip"
            ).write_bytes(b"test")

        return latest

    def test_masked_preemption_accepted(self):

        self.write_state()

        self.assertEqual(
            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
            ),
            3,
        )

    def test_normal_preemption_preserved(self):

        self.write_state()

        self.assertEqual(
            runner.verify_result(self.args, 3),
            3,
        )

    def test_normal_completion_preserved(self):

        self.write_state(
            step=1000,
            tag="final",
            state="completed",
        )

        self.assertEqual(
            runner.verify_result(self.args, 0),
            0,
        )

    def test_unsolicited_exit_zero_rejected(self):

        self.write_state()

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 0,
                cooperative_stop=False,
            )

    def test_stale_checkpoint_rejected(self):

        old = self.write_state()

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
                initial_latest=old,
            )

    def test_new_checkpoint_after_resume_accepted(self):

        old = self.write_state(step=300)

        self.write_state(step=500)

        self.assertEqual(
            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
                initial_latest=old,
            ),
            3,
        )

    def test_periodic_checkpoint_rejected(self):

        self.write_state(tag="")

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
            )

    def test_missing_checkpoint_artifact_rejected(self):

        latest = self.write_state()

        (
            self.root / "checkpoints"
            / latest / "replay_buffer.pkl"
        ).unlink()

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
            )

    def test_inconsistent_status_step_rejected(self):

        self.write_state(status_step=600)

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
            )

    def test_one_step_boundary_accepted(self):

        self.write_state(status_step=501)

        self.assertEqual(
            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
            ),
            3,
        )

    def test_genuine_failure_not_hidden(self):

        self.write_state()

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 1,
                cooperative_stop=True,
            )

    def test_running_status_not_accepted(self):

        self.write_state(state="running")

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
            )

    def test_failed_status_not_accepted(self):

        self.write_state(state="failed")

        with self.assertRaises(RuntimeError):

            runner.verify_result(
                self.args, 0,
                cooperative_stop=True,
            )

    def test_incomplete_final_run_rejected(self):

        self.write_state(
            step=500,
            tag="final",
            state="completed",
        )

        with self.assertRaises(RuntimeError):

            runner.verify_result(self.args, 0)

    def test_supervisor_requests_requeue(self):

        jobs = self.base / "jobs.txt"

        jobs.write_text(
            shlex.join(self.args) + "\n"
        )

        handlers = {}
        owner = self

        class FakeProcess:

            pid = 12345

            def __init__(self, command):

                self.stop = Path(command[-1])
                self.calls = 0

            def poll(self):

                self.calls += 1

                if self.calls == 1:

                    handlers[runner.signal.SIGUSR1](
                        runner.signal.SIGUSR1,
                        None,
                    )

                    return None

                assert self.stop.is_file()

                owner.write_state()

                # Reproduce the observed HPC defect.
                return 0

        old_cwd = os.getcwd()

        try:

            os.chdir(self.base)

            with (
                patch.object(
                    runner.signal,
                    "signal",
                    side_effect=lambda sig, handler:
                        handlers.__setitem__(sig, handler),
                ),
                patch.object(
                    runner.subprocess,
                    "Popen",
                    side_effect=FakeProcess,
                ),
                patch.object(
                    runner.subprocess,
                    "run",
                    return_value=SimpleNamespace(
                        returncode=0
                    ),
                ) as fake_slurm,
                patch.object(
                    runner.time, "sleep"
                ),
                patch.object(
                    sys, "argv",
                    [
                        "runner", str(jobs),
                        "0", "1", "0",
                    ],
                ),
                patch.dict(
                    os.environ,
                    {
                        "SLURM_ARRAY_JOB_ID": "999",
                        "SLURM_ARRAY_TASK_ID": "0",
                    },
                ),
            ):

                self.assertEqual(
                    runner.main(), 0
                )

                fake_slurm.assert_called_once_with(
                    [
                        "scontrol",
                        "requeue",
                        "999_0",
                    ],
                    check=False,
                )

        finally:

            os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
