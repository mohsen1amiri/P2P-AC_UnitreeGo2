"""Controlled branching from an immutable completed SAC prefix."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from p2pac.config import config_dict, diff_configs
from p2pac.runtime.rundir import (
    RunDir,
    read_json,
    write_json_atomic,
)


def prepare_fork(cfg, child: RunDir) -> str:
    """Validate a completed parent and import its training history.

    The parent checkpoint is loaded directly and is never modified.
    The child writes subsequent checkpoints into its own directory.
    """

    parent = RunDir(cfg.fork_from)

    if os.path.realpath(parent.root) == os.path.realpath(
        child.root
    ):
        raise RuntimeError(
            "Parent and child run directories must differ"
        )

    parent_cfg = read_json(parent.config_path)

    if not parent_cfg:
        raise RuntimeError(
            f"Missing parent configuration: {parent.root}"
        )

    if not parent.is_completed():
        raise RuntimeError(
            f"Parent training is not completed: {parent.root}"
        )

    t = int(cfg.fork_step)

    if int(parent.status().get("step", -1)) != t:
        raise RuntimeError(
            "Parent completion step differs from fork_step"
        )

    if int(parent_cfg.get("total_steps", -1)) != t:
        raise RuntimeError(
            "Parent training budget differs from fork_step"
        )

    if (
        parent_cfg.get("method") != "p2p"
        or parent_cfg.get("algo") != "sac"
        or parent_cfg.get("actor_objective", "hybrid")
        != "hybrid"
        or parent_cfg.get("advantage_gate", False)
        or not parent_cfg.get("persistent_imitation", False)
        or parent_cfg.get("kappa0") != 1.0
        or parent_cfg.get("fork_from") is not None
        or not parent_cfg.get("execute_planner", False)
        or parent_cfg.get("t_d") != 0
        or parent_cfg.get("t_p", t + 1) > t
    ):
        raise RuntimeError(
            "Parent must be a fresh hybrid ungated "
            "persistent P2P-SAC run with kappa0=1"
        )

    # Classify the requested scientific intervention.

    if (
        cfg.actor_objective == "hybrid"
        and cfg.kappa0 == 0.0
        and not cfg.persistent_imitation
        and not cfg.advantage_gate
        and not cfg.execute_planner
    ):
        mode = "rl_only"

    elif (
        cfg.actor_objective == "imitation_only"
        and cfg.kappa0 == 1.0
        and cfg.persistent_imitation
        and not cfg.advantage_gate
        and cfg.execute_planner
    ):
        mode = "imitation_only"

    elif (
        cfg.actor_objective == "hybrid"
        and cfg.kappa0 == 1.0
        and cfg.persistent_imitation
        and not cfg.advantage_gate
        and cfg.execute_planner
    ):
        mode = "hybrid"

    else:
        raise RuntimeError(
            "Invalid controlled continuation configuration"
        )

    # All other scientific configuration values must match.

    allowed = {
        "stop_file",
        "config_hash",
        "experiment",
        "variant",
        "output_root",
        "run_dir",
        "total_steps",
        "fork_from",
        "fork_step",
        "actor_objective",
        "kappa0",
        "persistent_imitation",
        "execute_planner",
    }

    differences = diff_configs(
        parent_cfg,
        config_dict(cfg),
        ignore=allowed,
    )

    if differences:
        raise RuntimeError(
            f"Incompatible parent/child configurations: "
            f"{differences}"
        )

    checkpoint = parent.latest_checkpoint()

    if checkpoint is None:
        raise RuntimeError(
            "Parent checkpoint not found"
        )

    checkpoint = os.path.abspath(checkpoint)

    metadata = read_json(
        os.path.join(checkpoint, "meta.json")
    )

    if not metadata or int(metadata["t"]) != t:
        raise RuntimeError(
            "Parent checkpoint is not at the required step"
        )

    required = (
        "model.zip",
        "replay_buffer.pkl",
        "trainer_state.pkl",
        "meta.json",
    )

    for name in required:
        path = Path(checkpoint) / name

        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(
                f"Incomplete parent checkpoint: {path}"
            )

    policy_name = f"policy_step_{t:010d}.zip"

    if not Path(
        parent.path("policies", policy_name)
    ).is_file():
        raise RuntimeError(
            "Missing policy snapshot at fork_step"
        )

    # Copy the prefix history, not the parent's checkpoint tree.
    # Copies are used rather than hard links so subsequent writes
    # cannot affect the original parent files.

    for directory in (
        "logs/steps",
        "logs/sb3",
        "policies",
    ):
        src = parent.path(directory)
        dst = child.path(directory)

        if os.path.isdir(src):
            shutil.copytree(
                src,
                dst,
                dirs_exist_ok=True,
            )

    for name in (
        "logs/episodes.csv",
        "logs/learner.jsonl",
        "eval/starts.json",
        "artifacts/planner_buffer.npz",
    ):
        src = parent.path(name)

        if os.path.isfile(src):
            shutil.copy2(src, child.path(name))

    # Keep parent provenance separately from the child's event log.

    for name in (
        "config.json",
        "manifest.json",
        "events.jsonl",
    ):
        src = parent.path(name)

        if os.path.isfile(src):
            shutil.copy2(
                src,
                child.path(
                    "artifacts",
                    f"fork_parent_{name}",
                ),
            )

    provenance = {
        "parent_run": parent.root,
        "parent_checkpoint": checkpoint,
        "fork_step": t,
        "seed": cfg.seed,
        "continuation_mode": mode,
        "parent_checkpoint_metadata": metadata,
        "matched_environment_reset": True,
    }

    write_json_atomic(
        child.path("artifacts", "fork_source.json"),
        provenance,
    )

    child.event(
        "checkpoint_fork",
        step=t,
        parent_run=parent.root,
        parent_checkpoint=checkpoint,
        continuation_mode=mode,
    )

    print(
        f"[p2pac] fork from {checkpoint} "
        f"at step {t}, mode={mode}",
        flush=True,
    )

    return checkpoint
