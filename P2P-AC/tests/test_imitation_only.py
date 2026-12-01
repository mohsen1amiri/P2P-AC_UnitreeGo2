"""Scientific tests for pure online imitation learning."""

import gymnasium as gym
import pytest
import torch as th

from stable_baselines3.common.logger import configure

from p2pac.algos import P2PSAC, AnnotatedReplayBuffer
from p2pac.algos.buffers import AnnotatedSamples
from p2pac.algos.schedule import P2PConfig
from p2pac.config import build_parser, resolve


def make_model():

    env = gym.make("Pendulum-v1")

    model = P2PSAC(
        "MlpPolicy",
        env,
        seed=3,
        device="cpu",
        buffer_size=1000,
        learning_starts=0,
        batch_size=32,
        learning_rate=3e-4,
        ent_coef="auto",
        policy_kwargs=dict(net_arch=[32, 32]),
        replay_buffer_class=AnnotatedReplayBuffer,
        p2p_config=P2PConfig(
            t_p=0,
            t_d=0,
            kappa0=1.0,
            execute_planner=False,
            persistent_imitation=True,
            actor_objective="imitation_only",
        ),
    )

    model.set_logger(configure(None, []))
    model.num_timesteps = 100

    return model


def make_batch():

    generator = th.Generator().manual_seed(7)

    n = 32

    obs = th.randn(
        n, 3, generator=generator
    )

    return AnnotatedSamples(
        observations=obs,
        actions=th.zeros(n, 1),
        next_observations=obs.clone(),
        dones=th.zeros(n, 1),
        rewards=th.ones(n, 1),
        discounts=None,
        planner_actions=th.full((n, 1), 0.6),
        planner_mask=th.ones(n, 1),
        from_planner_buffer=th.zeros(n, 1),
        goal=th.zeros(n, 1),
    )


def snapshot(module):

    return {
        key: value.detach().clone()
        for key, value in module.state_dict().items()
    }


def unchanged(before, module):

    after = module.state_dict()

    return all(
        th.equal(value, after[key])
        for key, value in before.items()
    )


def test_imitation_only_freezes_rl_components():

    model = make_model()

    batch = make_batch()

    model.replay_buffer.sample = (
        lambda *args, **kwargs: batch
    )

    critic_before = snapshot(model.critic)

    target_before = snapshot(model.critic_target)

    actor_before = snapshot(model.actor)

    log_std_before = snapshot(model.actor.log_std)

    alpha_before = model.log_ent_coef.detach().clone()

    try:

        model.train(
            gradient_steps=5,
            batch_size=32,
        )

        assert unchanged(
            critic_before, model.critic
        )

        assert unchanged(
            target_before, model.critic_target
        )

        assert unchanged(
            log_std_before, model.actor.log_std
        )

        assert th.equal(
            alpha_before,
            model.log_ent_coef.detach()
        )

        assert not unchanged(
            actor_before, model.actor
        )

        assert not model.critic.optimizer.state

        assert not model.ent_coef_optimizer.state

        assert model.actor.optimizer.state

        stats = model.learner_stats.pop()

        assert stats["rl_actor_update"] == 0.0
        assert stats["critic_update"] == 0.0
        assert stats["entropy_update"] == 0.0
        assert stats["imitation_actor_update"] == 1.0

        assert "critic_loss" not in stats

        assert "actor_loss_ac" not in stats

        assert stats["n_updates_in_window"] == 5

    finally:
        model.get_env().close()


def test_imitation_only_independent_of_rewards_and_critic():

    first = make_model()
    second = make_model()

    batch = make_batch()

    changed_batch = batch._replace(
        rewards=th.full_like(batch.rewards, 1000000.0),
        dones=th.ones_like(batch.dones),
    )

    first.replay_buffer.sample = (
        lambda *args, **kwargs: batch
    )

    second.replay_buffer.sample = (
        lambda *args, **kwargs: changed_batch
    )

    with th.no_grad():

        for parameter in second.critic.parameters():
            parameter.add_(100.0)

        for parameter in second.critic_target.parameters():
            parameter.sub_(100.0)

        second.log_ent_coef.add_(5.0)

    try:

        first.train(3, batch_size=32)
        second.train(3, batch_size=32)

        p1 = first.actor.state_dict()
        p2 = second.actor.state_dict()

        assert all(
            th.equal(p1[key], p2[key])
            for key in p1
        ), "Imitation-only updates depend on RL quantities"

    finally:

        first.get_env().close()
        second.get_env().close()


def test_imitation_only_requires_labels():

    model = make_model()

    batch = make_batch()

    batch = batch._replace(
        planner_mask=th.zeros_like(
            batch.planner_mask
        )
    )

    model.replay_buffer.sample = (
        lambda *args, **kwargs: batch
    )

    try:

        with pytest.raises(
            RuntimeError,
            match="no planner labels",
        ):

            model.train(1, batch_size=32)

    finally:

        model.get_env().close()


def test_default_objective_is_hybrid():

    cfg = resolve(
        build_parser().parse_args([
            "--method", "p2p",
            "--algo", "sac",
        ])
    )

    assert cfg.actor_objective == "hybrid"

    assert P2PConfig().actor_objective == "hybrid"


def test_invalid_imitation_only_configuration():

    with pytest.raises(ValueError):

        P2PConfig(
            actor_objective="imitation_only",
            kappa0=10.0,
        )

    with pytest.raises(SystemExit):

        resolve(
            build_parser().parse_args([
                "--method", "p2p",
                "--algo", "td3",
                "--actor-objective", "imitation_only",
                "--persistent-imitation",
                "--kappa0", "1",
            ])
        )
