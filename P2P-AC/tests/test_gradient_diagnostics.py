"""Gradient diagnostics must not modify learning."""

import math

import gymnasium as gym
import pytest
import torch as th

from stable_baselines3.common.logger import configure

from p2pac.algos import (
    P2PSAC,
    P2PTD3,
    P2PDDPG,
    AnnotatedReplayBuffer,
)

from p2pac.algos.buffers import AnnotatedSamples

from p2pac.algos.p2p import (
    actor_gradient_diagnostics,
    StatAccumulator,
)

from p2pac.algos.schedule import P2PConfig

from p2pac.config import build_parser, resolve


# ============================================================
# A. ANALYTICAL GRADIENT GEOMETRY
# ============================================================

def test_known_gradient_geometry():

    actor = th.nn.Linear(
        2, 1, bias=False
    ).double()

    p = actor.weight

    rl = (
        3.0 * p[0, 0]
        + 4.0 * p[0, 1]
    )

    imitation = (
        -4.0 * p[0, 0]
        + 3.0 * p[0, 1]
    )

    result = actor_gradient_diagnostics(
        actor, rl, imitation
    )

    assert result["grad_rl_norm"] == pytest.approx(
        5.0
    )

    assert result[
        "grad_imitation_weighted_norm"
    ] == pytest.approx(5.0)

    assert result[
        "grad_imitation_to_rl_ratio"
    ] == pytest.approx(1.0)

    assert result[
        "grad_cosine_similarity"
    ] == pytest.approx(0.0)

    assert result[
        "grad_dot_product"
    ] == pytest.approx(0.0)

    assert result[
        "grad_combined_norm"
    ] == pytest.approx(math.sqrt(50.0))

    assert p.grad is None

    # The original graph must remain valid for optimization.

    (rl + imitation).backward()

    th.testing.assert_close(
        p.grad,
        th.tensor(
            [[-1.0, 7.0]],
            dtype=th.float64,
        ),
    )


# ============================================================
# B. ALIGNED AND OPPOSING GRADIENTS
# ============================================================

@pytest.mark.parametrize(
    "direction, expected_cosine, expected_norm",
    [
        (1.0, 1.0, 10.0),
        (-1.0, -1.0, 0.0),
    ],
)
def test_gradient_alignment(
    direction,
    expected_cosine,
    expected_norm,
):

    actor = th.nn.Linear(
        2, 1, bias=False
    ).double()

    p = actor.weight

    rl = (
        3.0 * p[0, 0]
        + 4.0 * p[0, 1]
    )

    imitation = direction * rl

    result = actor_gradient_diagnostics(
        actor, rl, imitation
    )

    assert result[
        "grad_cosine_similarity"
    ] == pytest.approx(expected_cosine)

    assert result[
        "grad_combined_norm"
    ] == pytest.approx(expected_norm)


# ============================================================
# C. ZERO-GRADIENT HANDLING
# ============================================================

def test_zero_gradient_is_not_false_alignment():

    actor = th.nn.Linear(
        2, 1, bias=False
    )

    rl = actor.weight.sum()

    imitation = (
        0.0 * actor.weight.sum()
    )

    result = actor_gradient_diagnostics(
        actor, rl, imitation
    )

    assert result[
        "grad_imitation_weighted_norm"
    ] == 0.0

    assert math.isnan(
        result["grad_cosine_similarity"]
    )


# ============================================================
# D. NON-FINITE GRADIENT HANDLING
# ============================================================

def test_nonfinite_gradients_are_flagged():

    actor = th.nn.Linear(
        2, 1, bias=False
    )

    rl = actor.weight.sum()

    imitation = (
        float("nan") * actor.weight.sum()
    )

    result = actor_gradient_diagnostics(
        actor, rl, imitation
    )

    assert result["grad_diag_samples"] == 1.0
    assert result["grad_diag_finite"] == 0.0

    assert "grad_rl_norm" not in result

    assert actor.weight.grad is None


# ============================================================
# E. UNUSED PARAMETERS
# ============================================================

def test_unused_parameters_contribute_zero():

    actor = th.nn.Linear(
        1, 1, bias=True
    ).double()

    rl = 3.0 * actor.weight.sum()

    imitation = 4.0 * actor.bias.sum()

    result = actor_gradient_diagnostics(
        actor, rl, imitation
    )

    assert result[
        "grad_rl_norm"
    ] == pytest.approx(3.0)

    assert result[
        "grad_imitation_weighted_norm"
    ] == pytest.approx(4.0)

    assert result[
        "grad_cosine_similarity"
    ] == pytest.approx(0.0)

    assert result[
        "grad_combined_norm"
    ] == pytest.approx(5.0)


# ============================================================
# F. EXISTING PARAMETER GRADIENTS ARE PRESERVED
# ============================================================

def test_existing_parameter_gradients_are_preserved():

    actor = th.nn.Linear(
        2, 1, bias=False
    ).double()

    actor.weight.grad = th.full_like(
        actor.weight, 7.0
    )

    before = actor.weight.grad.clone()

    rl = actor.weight.sum()

    imitation = (
        2.0 * actor.weight.sum()
    )

    actor_gradient_diagnostics(
        actor, rl, imitation
    )

    assert th.equal(
        before,
        actor.weight.grad,
    )


# ============================================================
# G. STATISTIC AGGREGATION
# ============================================================

def test_diagnostic_sample_counting():

    stats = StatAccumulator()

    stats.add(
        grad_diag_samples=1.0,
        grad_diag_finite=1.0,
        grad_rl_norm=2.0,
    )

    stats.add(
        grad_diag_samples=1.0,
        grad_diag_finite=1.0,
        grad_rl_norm=4.0,
    )

    stats.add(
        grad_diag_samples=1.0,
        grad_diag_finite=0.0,
    )

    result = stats.pop()

    assert result["grad_diag_samples"] == 3

    assert result[
        "grad_diag_finite"
    ] == pytest.approx(2.0 / 3.0)

    assert result[
        "grad_rl_norm"
    ] == pytest.approx(3.0)

    assert "grad_diag_samples" not in stats.pop()


# ============================================================
# H. CONFIGURATION VALIDATION
# ============================================================

def test_gradient_diagnostics_default_disabled():

    cfg = resolve(
        build_parser().parse_args([
            "--method", "p2p",
            "--algo", "sac",
        ])
    )

    assert cfg.grad_diag_every == 0

    assert P2PConfig().grad_diag_every == 0


def test_negative_diagnostic_interval_rejected():

    with pytest.raises(ValueError):

        P2PConfig(
            grad_diag_every=-1
        )

    with pytest.raises(SystemExit):

        resolve(
            build_parser().parse_args([
                "--method", "p2p",
                "--algo", "sac",
                "--grad-diag-every", "-1",
            ])
        )


# ============================================================
# I. ALGORITHMIC NON-INTERFERENCE
# ============================================================

@pytest.mark.parametrize(
    "algorithm",
    [
        P2PSAC,
        P2PTD3,
        P2PDDPG,
    ],
    ids=[
        "SAC",
        "TD3",
        "DDPG",
    ],
)
@pytest.mark.parametrize(
    "gated",
    [False, True],
    ids=[
        "ungated",
        "gated",
    ],
)
def test_diagnostics_do_not_change_learning(
    algorithm,
    gated,
):

    def make_model(interval):

        env = gym.make("Pendulum-v1")

        model = algorithm(
            "MlpPolicy",
            env,
            seed=3,
            device="cpu",
            buffer_size=1000,
            learning_starts=0,
            batch_size=32,
            learning_rate=3e-4,
            policy_kwargs=dict(
                net_arch=[32, 32]
            ),
            replay_buffer_class=AnnotatedReplayBuffer,
            p2p_config=P2PConfig(
                t_p=0,
                t_d=0,
                kappa0=1.0,
                execute_planner=False,
                advantage_gate=gated,
                persistent_imitation=not gated,
                grad_diag_every=interval,
            ),
        )

        model.set_logger(
            configure(None, [])
        )

        model.num_timesteps = 100

        return model

    generator = (
        th.Generator().manual_seed(7)
    )

    obs = th.randn(
        32,
        3,
        generator=generator,
    )

    batch = AnnotatedSamples(
        observations=obs,
        actions=th.zeros(32, 1),
        next_observations=obs.clone(),
        dones=th.zeros(32, 1),
        rewards=th.ones(32, 1),
        discounts=None,
        planner_actions=th.full(
            (32, 1), 0.6
        ),
        planner_mask=th.ones(32, 1),
        from_planner_buffer=th.zeros(
            32, 1
        ),
        goal=th.zeros(32, 1),
    )

    reference = make_model(0)
    measured = make_model(1)

    reference.replay_buffer.sample = (
        lambda *args, **kwargs: batch
    )

    measured.replay_buffer.sample = (
        lambda *args, **kwargs: batch
    )

    try:

        # Verify identical initial parameters.

        for key, value in (
            reference.policy.state_dict().items()
        ):
            assert th.equal(
                value,
                measured.policy.state_dict()[key],
            )

        # Reference optimization without diagnostics.

        th.manual_seed(12345)

        reference.train(
            gradient_steps=4,
            batch_size=32,
        )

        rng_reference = (
            th.get_rng_state().clone()
        )

        # Identical optimization with diagnostics enabled.

        th.manual_seed(12345)

        measured.train(
            gradient_steps=4,
            batch_size=32,
        )

        rng_measured = (
            th.get_rng_state().clone()
        )

        # No additional randomness may be consumed.

        assert th.equal(
            rng_reference,
            rng_measured,
        )

        # Actor, critic and target-network parameters
        # must all remain bitwise identical.

        ref = reference.policy.state_dict()
        obs = measured.policy.state_dict()

        for key in ref:

            assert th.equal(
                ref[key],
                obs[key],
            ), f"Diagnostics changed {key}"

        # Verify SAC entropy coefficient.

        if hasattr(reference, "log_ent_coef"):

            if reference.log_ent_coef is not None:

                assert th.equal(
                    reference.log_ent_coef,
                    measured.log_ent_coef,
                )

        # Verify update counters.

        assert (
            reference._n_updates
            == measured._n_updates
        )

        # Verify measured diagnostics.

        stats = measured.learner_stats.pop()

        assert stats["grad_diag_finite"] == 1.0

        expected_samples = (
            2 if algorithm is P2PTD3 else 4
        )

        assert (
            stats["grad_diag_samples"]
            == expected_samples
        )

        for key in (
            "grad_rl_norm",
            "grad_imitation_weighted_norm",
            "grad_imitation_to_rl_ratio",
            "grad_cosine_similarity",
            "grad_dot_product",
            "grad_combined_norm",
        ):
            assert math.isfinite(
                stats[key]
            ), key

        assert -1.0 <= (
            stats["grad_cosine_similarity"]
        ) <= 1.0

        assert stats["grad_rl_norm"] >= 0.0

        assert (
            stats["grad_imitation_weighted_norm"]
            >= 0.0
        )

        assert (
            stats["grad_combined_norm"]
            >= 0.0
        )

        # Disabled diagnostics must not generate metrics.

        assert "grad_rl_norm" not in (
            reference.learner_stats.pop()
        )

    finally:

        reference.get_env().close()
        measured.get_env().close()
