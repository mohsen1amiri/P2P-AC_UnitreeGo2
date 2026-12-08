
import sys
import json
import hashlib
import subprocess

from pathlib import Path

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=repo,
        text=True,
    ).strip()

spec = json.loads(sys.argv[1])

worktree = Path.cwd().resolve()

require(
    worktree == Path(spec["worktree"]).resolve(),
    "Incorrect production worktree"
)

repo = Path(
    subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=worktree,
        text=True,
    ).strip()
)

require(
    repo / "P2P-AC" == worktree,
    "Unexpected repository layout"
)

require(
    git("rev-parse", "HEAD")
    == spec["scientific_revision"],
    "Incorrect scientific revision"
)

# Allow only the explicitly tested operational
# backports, never arbitrary scientific changes.

expected_changes = spec["allowed_tracked_changes"]

actual_changes = set(
    git(
        "diff", "--name-only",
        "--no-renames", "HEAD", "--"
    ).splitlines()
)

require(
    actual_changes == set(expected_changes),
    "Unexpected tracked changes: "
    + repr(sorted(actual_changes))
)

require(
    not git("diff", "--cached", "--name-only"),
    "Unexpected staged modifications"
)

for relative, digest in expected_changes.items():

    path = repo / relative

    require(
        path.is_file() and sha(path) == digest,
        "Operational source mismatch: " + relative
    )

for relative, digest in spec["campaign_files"].items():

    path = worktree / relative

    require(
        path.is_file() and sha(path) == digest,
        "Campaign file mismatch: " + relative
    )

task = int(sys.argv[2])

require(
    0 <= task < spec["group_count"],
    "Invalid array task"
)

commands = (
    worktree / spec["command_file"]
).read_text().splitlines()

require(
    len(commands) == spec["learner_count"],
    "Incorrect training command count"
)

selected = commands[task * 3:(task + 1) * 3]

require(
    len(selected) == 3,
    "Incomplete GPU group"
)

for command in selected:

    require(
        command.startswith("python -m p2pac.train "),
        "Unexpected command prefix"
    )

print("Scientific revision:", spec["scientific_revision"])
print("Authorized operational files:", len(expected_changes))
print("Scientific and operational integrity: VERIFIED")
print("Array task:", task)

for command in selected:
    print("TRAIN:", command)
