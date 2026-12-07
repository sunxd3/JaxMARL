"""Observers: the exact observer, blocked-move predictions, and the cue observer."""

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl import make
from jaxmarl.policies import rollout, type_posterior, uniform_population
from jaxmarl.policies.observe import EXACT, BayesObserver, BayesParams, watch
from jaxmarl.policies.overcooked_v2 import events
from jaxmarl.policies.overcooked_v2.common import MOVE_DELTAS
from jaxmarl.policies.overcooked_v2.cue import CueObserver, CueParams
from jaxmarl.policies.overcooked_v2.soup import CAUTION_LEVELS, make_population


def _setup(max_steps):
    env = make("overcooked_v2", layout="cramped_room", max_steps=max_steps)
    population = make_population(
        env, roles=["flex", "lazy"], cautions=list(CAUTION_LEVELS)
    )
    return env, population, {seat: population for seat in env.agents}


def test_exact_observer_is_the_posterior_online():
    """Before move t+1 the observer believes what ``type_posterior`` gives after move t;
    it starts again from the prior at every episode."""
    env, population, seats = _setup(max_steps=50)
    traj = jax.jit(lambda key: rollout(env, seats, key, 120))(jax.random.PRNGKey(3))
    observer = BayesObserver(env, seats, readout={"type": jnp.eye(len(population))})
    judged = jax.jit(lambda t: watch(observer, EXACT, env, t))(traj)
    for seat in env.agents:
        online = np.exp(np.asarray(judged[seat].traits["type"]))
        offline = np.exp(np.asarray(type_posterior(population, env, traj, seat)))
        done = np.asarray(traj.done)
        assert done.sum() == 2
        np.testing.assert_allclose(
            online[1:][~done[:-1]], offline[:-1][~done[:-1]], atol=1e-5
        )
        np.testing.assert_allclose(
            online[1:][done[:-1]], 1.0 / len(population), atol=1e-6
        )
        np.testing.assert_allclose(online[0], 1.0 / len(population), atol=1e-6)


def test_forgetting_returns_to_the_prior():
    env, population, seats = _setup(max_steps=200)
    traj = jax.jit(lambda key: rollout(env, seats, key, 200))(jax.random.PRNGKey(4))
    observer = BayesObserver(env, seats, readout={"type": jnp.eye(len(population))})
    run = jax.jit(lambda p: watch(observer, p, env, traj))
    exact = np.exp(np.asarray(run(EXACT)["agent_1"].traits["type"]))
    leaky = np.exp(
        np.asarray(
            run(BayesParams(jnp.array(0.5), jnp.array(1.0)))["agent_1"].traits["type"]
        )
    )
    assert exact[-1].max() > 0.9
    assert leaky[-1].max() < exact[-1].max()


def test_blocked_matches_the_env():
    """A move onto free floor fails exactly when ``blocked`` says the other player stopped it."""
    env = make("overcooked_v2", layout="cramped_room", max_steps=400)
    seats = {seat: uniform_population(env, seat) for seat in env.agents}
    traj = jax.jit(lambda key: rollout(env, seats, key, 400))(jax.random.PRNGKey(0))
    state = jax.tree.map(lambda x: x[:-1], traj.state)
    action = traj.action[:-1]
    pos = jnp.stack([traj.state.agents.pos.y, traj.state.agents.pos.x], -1)
    target = pos[:-1] + MOVE_DELTAS[jnp.clip(action, 0, 3)]
    h, w = env.height, env.width
    cell = jnp.clip(target, 0, jnp.array([h - 1, w - 1]))
    floor = (
        (target >= 0).all(-1)
        & (target[..., 0] < h)
        & (target[..., 1] < w)
        & (jax.vmap(lambda g, c: g[c[:, 0], c[:, 1], 0])(state.grid, cell) == 0)
    )
    arrived = (pos[1:] == target).all(-1)
    is_move = (action < 4) & floor & ~np.asarray(traj.done[:-1])[:, None]
    b = jax.vmap(events.blocked)(state, action)
    assert int((b & is_move).sum()) >= 10, "the run should include blocked moves"
    np.testing.assert_array_equal(np.asarray(arrived)[is_move], ~np.asarray(b)[is_move])


def test_predicted_blocks_match_the_rate():
    env, population, seats = _setup(max_steps=400)
    observer = BayesObserver(env, seats, expected_blocked=events.expected_blocked)

    def run(key):
        traj = rollout(env, seats, key, 400)
        predicted = watch(observer, EXACT, env, traj)["agent_1"].p_blocked
        return predicted.sum(), jax.vmap(events.blocked)(traj.state, traj.action)[
            :, 1
        ].sum()

    predicted, actual = jax.jit(jax.vmap(run))(
        jax.random.split(jax.random.PRNGKey(5), 8)
    )
    predicted, actual = float(predicted.sum()), float(actual.sum())
    assert actual >= 30
    assert abs(predicted - actual) < 3 * np.sqrt(actual), (predicted, actual)


def test_cue_observer_tells_cautious_from_reckless():
    env = make("overcooked_v2", layout="cramped_room", max_steps=400)
    population = make_population(env, roles=["flex"], cautions=list(CAUTION_LEVELS))
    cue = CueObserver(env, ["agent_1"])
    params = CueParams(jnp.array(4.0), jnp.array(20.0))
    levels = jnp.array(list(CAUTION_LEVELS.values()))

    def judged(name):
        seats = {seat: population.only(name) for seat in env.agents}

        def run(key):
            traj = rollout(env, seats, key, 400)
            caution = watch(cue, params, env, traj)["agent_1"].traits["caution"][-1]
            return jnp.exp(caution) @ levels

        return float(
            jax.jit(jax.vmap(run))(jax.random.split(jax.random.PRNGKey(6), 8)).mean()
        )

    assert judged("flex/cautious") > judged("flex/reckless") + 0.2
