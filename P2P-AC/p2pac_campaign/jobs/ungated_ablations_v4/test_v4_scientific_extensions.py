import math
import copy
import random

import numpy as np
import pytest
import torch as th

from p2pac.config import build_parser, resolve
from p2pac.algos import p2p_config_from_args
from p2pac.algos.schedule import P2PConfig
from p2pac.algos.buffers import PlannerReplayBuffer
from p2pac.algos.p2p import (
    actor_gradient_diagnostics,
    StatAccumulator,
)

from test_buffers_schedule_losses import (
    OBS, ACT, _add,
)

from test_imitation_only import (
    make_model, make_batch,
)


# ----------------------------------------------------------
# J16: independent online-label cutoff
# ----------------------------------------------------------

def test_j16_exact_schedule():

    cfg = P2PConfig(
        t_p=100000,
        t_d=0,
        kappa0=10.0,
        execute_planner=True,
        persistent_imitation=True,
        advantage_gate=False,
        planner_label_until=150000,
    )

    assert cfg.executes_planner(99999)
    assert not cfg.executes_planner(100000)

    assert cfg.queries_planner(99999)
    assert cfg.queries_planner(100000)
    assert cfg.queries_planner(149999)

    assert not cfg.queries_planner(150000)
    assert not cfg.queries_planner(4999999)

    assert cfg.routes_to_planner_buffer(99999)
    assert not cfg.routes_to_planner_buffer(100000)

    for t in (0, 100000, 150000, 4999999):
        assert cfg.kappa(t) == 10.0

    assert cfg.persistent_guidance
    assert cfg.uses_planner


def test_default_schedule_unchanged():

    cfg = P2PConfig(
        t_p=100000,
        t_d=0,
        kappa0=10.0,
        persistent_imitation=True,
    )

    assert cfg.planner_label_until is None

    for t in (0, 100000, 150000, 4999999):
        assert cfg.queries_planner(t)
        assert cfg.kappa(t) == 10.0


def test_j16_cli_translation():

    cfg = resolve(build_parser().parse_args([
        "--method", "p2p",
        "--algo", "sac",
        "--persistent-imitation",
        "--t-d", "0",
        "--planner-label-until", "150000",
    ]))

    actual = p2p_config_from_args(cfg)

    assert actual.planner_label_until == 150000
    assert actual.queries_planner(149999)
    assert not actual.queries_planner(150000)
    assert actual.kappa(150000) == 10.0


@pytest.mark.parametrize(
    "extra",
    [
        ["--planner-label-until", "99999"],
        ["--planner-label-until", "5000000"],
        ["--planner-label-until", "-1"],
        [
            "--planner-label-until", "150000",
            "--advantage-gate",
        ],
        [
            "--planner-label-until", "150000",
            "--no-persistent-imitation",
        ],
        [
            "--planner-label-until", "150000",
            "--no-execute-planner",
        ],
    ]
)
def test_invalid_label_cutoff_rejected(extra):

    with pytest.raises(SystemExit):

        resolve(build_parser().parse_args([
            "--method", "p2p",
            "--algo", "sac",
            "--persistent-imitation",
        ] + extra))


# ----------------------------------------------------------
# Replay sampling, including both exact endpoints
# ----------------------------------------------------------

@pytest.mark.parametrize(
    "rho, expected",
    [
        (0.0, 0),
        (0.25, 64),
        (0.50, 128),
        (0.75, 192),
        (1.0, 256),
    ],
)
def test_complete_replay_fraction_sweep(rho, expected):

    buf = PlannerReplayBuffer(
        1000, OBS, ACT,
        device="cpu",
        planner_capacity=100,
        planner_fraction=rho,
    )

    for t in range(10):
        _add(buf, t, True)

    initial = buf.sample(256)

    assert initial.from_planner_buffer.sum().item() == 256

    for t in range(10, 20):
        _add(buf, t, False)

    for _ in range(10):

        data = buf.sample(256)

        assert data.observations.shape == (256, 4)
        assert data.planner_actions.shape == (256, 2)

        assert (
            data.from_planner_buffer.sum().item()
            == expected
        )

        assert buf.last_batch_stats["k_planner"] == expected

        planner = data.from_planner_buffer[:, 0] == 1
        online = ~planner

        if planner.any():
            assert th.all(data.observations[planner, 0] < 10)

        if online.any():
            assert th.all(data.observations[online, 0] >= 10)


def test_rho_one_fallback_without_planner_data():

    buf = PlannerReplayBuffer(
        1000, OBS, ACT,
        device="cpu",
        planner_capacity=100,
        planner_fraction=1.0,
    )

    _add(buf, 10, False)

    batch = buf.sample(32)

    assert batch.from_planner_buffer.sum().item() == 0
    assert batch.observations.shape[0] == 32


@pytest.mark.parametrize("rho", [-0.01, 1.01, float("nan")])
def test_invalid_replay_fraction_rejected(rho):

    with pytest.raises(ValueError):

        PlannerReplayBuffer(
            1000, OBS, ACT,
            device="cpu",
            planner_capacity=100,
            planner_fraction=rho,
        )


# ----------------------------------------------------------
# Analytical gradient tests
# ----------------------------------------------------------

@pytest.mark.parametrize(
    "mode",
    ["hybrid", "rl_only", "il_only", "zero_il"],
)
def test_gradient_component_geometry(mode):

    actor = th.nn.Linear(
        2, 1, bias=False
    ).double()

    p = actor.weight

    rl = 3.0 * p[0, 0] + 4.0 * p[0, 1]
    il = -6.0 * p[0, 0] - 8.0 * p[0, 1]

    if mode == "rl_only":
        il = None

    elif mode == "il_only":
        rl = None

    elif mode == "zero_il":
        il = 0.0 * p.sum()

    parameter_before = p.detach().clone()

    p.grad = th.full_like(p, 7.0)
    grad_before = p.grad.clone()

    rng_before = th.get_rng_state().clone()

    result = actor_gradient_diagnostics(
        actor, rl, il
    )

    assert result["grad_diag_samples"] == 1
    assert result["grad_diag_finite"] == 1

    assert th.equal(p.detach(), parameter_before)
    assert th.equal(p.grad, grad_before)
    assert th.equal(th.get_rng_state(), rng_before)

    if mode == "hybrid":

        assert result["grad_rl_norm"] == pytest.approx(5)
        assert result["grad_imitation_weighted_norm"] == pytest.approx(10)
        assert result["grad_imitation_to_rl_ratio"] == pytest.approx(2)
        assert result["grad_cosine_similarity"] == pytest.approx(-1)
        assert result["grad_dot_product"] == pytest.approx(-50)
        assert result["grad_combined_norm"] == pytest.approx(5)
        assert result["grad_ratio_defined"] == 1
        assert result["grad_cosine_defined"] == 1

    elif mode == "il_only":

        assert result["grad_rl_norm"] == 0
        assert result["grad_imitation_weighted_norm"] == pytest.approx(10)
        assert result["grad_combined_norm"] == pytest.approx(10)
        assert result["grad_dot_product"] == 0
        assert result["grad_ratio_defined"] == 0
        assert result["grad_cosine_defined"] == 0

        assert math.isnan(result["grad_imitation_to_rl_ratio"])
        assert math.isnan(result["grad_cosine_similarity"])

    else:

        assert result["grad_rl_norm"] == pytest.approx(5)
        assert result["grad_imitation_weighted_norm"] == 0
        assert result["grad_imitation_to_rl_ratio"] == 0
        assert result["grad_combined_norm"] == pytest.approx(5)
        assert result["grad_dot_product"] == 0
        assert result["grad_ratio_defined"] == 1
        assert result["grad_cosine_defined"] == 0

        assert math.isnan(result["grad_cosine_similarity"])

    # Verify against the actual combined backward gradient.
    p.grad = None

    active = [x for x in (rl, il) if x is not None]
    sum(active).backward()

    assert p.grad.norm().item() == pytest.approx(
        result["grad_combined_norm"]
    )


def test_undefined_gradient_statistics_are_not_false_zeros():

    actor = th.nn.Linear(2, 1, bias=False)

    stats = StatAccumulator()

    result = actor_gradient_diagnostics(
        actor,
        None,
        actor.weight.sum(),
    )

    stats.add(**result)

    row = stats.pop()

    assert row["grad_diag_samples"] == 1
    assert row["grad_diag_finite"] == 1
    assert row["grad_rl_norm"] == 0

    assert row["grad_ratio_defined"] == 0
    assert row["grad_cosine_defined"] == 0

    assert "grad_imitation_to_rl_ratio" not in row
    assert "grad_cosine_similarity" not in row


# ----------------------------------------------------------
# Actual SAC optimization with and without diagnostics
# ----------------------------------------------------------

def assert_identical(a, b):

    if isinstance(a, th.Tensor):
        assert isinstance(b, th.Tensor)
        assert th.equal(a, b)

    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)

    elif isinstance(a, dict):

        assert set(a) == set(b)

        for key in a:
            assert_identical(a[key], b[key])

    elif isinstance(a, (tuple, list)):

        assert len(a) == len(b)

        for x, y in zip(a, b):
            assert_identical(x, y)

    else:
        assert a == b


def make_controlled_model(mode, interval):

    model = make_model()

    if mode == "il_only":

        model.p2p = P2PConfig(
            t_p=0,
            t_d=0,
            kappa0=1.0,
            execute_planner=False,
            persistent_imitation=True,
            actor_objective="imitation_only",
            grad_diag_every=interval,
        )

    else:

        model.p2p = P2PConfig(
            t_p=0,
            t_d=0,
            kappa0=0.0 if mode == "rl_only" else 10.0,
            execute_planner=False,
            persistent_imitation=(mode != "rl_only"),
            actor_objective="hybrid",
            grad_diag_every=interval,
        )

    return model


def model_state(model):

    return copy.deepcopy({
        "policy": model.policy.state_dict(),
        "actor_optimizer": model.actor.optimizer.state_dict(),
        "critic_optimizer": model.critic.optimizer.state_dict(),
        "entropy_optimizer": model.ent_coef_optimizer.state_dict(),
        "log_ent_coef": model.log_ent_coef.detach(),
        "n_updates": model._n_updates,
        "grads": [
            None if p.grad is None else p.grad.detach().clone()
            for p in model.policy.parameters()
        ],
    })


@pytest.mark.parametrize(
    "mode",
    ["hybrid", "rl_only", "il_only", "no_labels"],
)
def test_actual_sac_optimization_noninterference(mode):

    a = make_controlled_model(mode, 0)
    b = make_controlled_model(mode, 1)

    batch = make_batch()

    if mode == "no_labels":

        batch = batch._replace(
            planner_mask=th.zeros_like(batch.planner_mask)
        )

    a.replay_buffer.sample = lambda *args, **kwargs: batch
    b.replay_buffer.sample = lambda *args, **kwargs: batch

    try:

        assert_identical(model_state(a), model_state(b))

        def optimize(model):

            random.seed(12345)
            np.random.seed(12345)
            th.manual_seed(12345)

            model.train(
                gradient_steps=4,
                batch_size=32,
            )

            return {
                "model": model_state(model),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": th.get_rng_state().clone(),
            }

        before = optimize(a)
        measured = optimize(b)

        # Bitwise equality of the tested optimization states.
        assert_identical(before, measured)

        stats = b.learner_stats.pop()

        assert stats["grad_diag_samples"] == 4
        assert stats["grad_diag_finite"] == 1

        assert math.isfinite(stats["grad_combined_norm"])
        assert stats["grad_combined_norm"] > 0

        if mode == "hybrid":

            assert stats["grad_rl_norm"] > 0
            assert stats["grad_imitation_weighted_norm"] > 0
            assert stats["grad_ratio_defined"] == 1
            assert stats["grad_cosine_defined"] == 1

        elif mode == "il_only":

            assert stats["grad_rl_norm"] == 0
            assert stats["grad_imitation_weighted_norm"] > 0

            assert stats["grad_ratio_defined"] == 0
            assert stats["grad_cosine_defined"] == 0

            assert stats["rl_actor_update"] == 0
            assert stats["critic_update"] == 0
            assert stats["entropy_update"] == 0

        else:

            assert stats["grad_rl_norm"] > 0
            assert stats["grad_imitation_weighted_norm"] == 0

            assert stats["grad_cosine_defined"] == 0

        assert "grad_diag_samples" not in a.learner_stats.pop()

    finally:

        a.get_env().close()
        b.get_env().close()
