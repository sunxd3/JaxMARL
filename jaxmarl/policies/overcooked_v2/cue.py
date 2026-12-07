"""A cue-counting observer for soup players: the heuristic hypothesis about judging caution.

It tracks one cue per watched seat: how much more often the player stands still when it is
close to the other player (2 steps apart, so one step would make them neighbours) than when it is not.  Its caution estimate
is that excess, rescaled to [0, 1] and shrunk towards the middle level while there is little
evidence; its caution judgment is a softmax over the distance from that estimate to each
level.  It knows nothing about roles, so a lazy player close to the other looks cautious.

Its move prediction stands still at the rate it has counted for the current situation and
spreads the rest evenly over the other moves.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

from jaxmarl.policies.base import Seen
from jaxmarl.policies.observe import Judgment, ObserverPolicy
from jaxmarl.policies.overcooked_v2.common import NUM_ACTIONS, STAY
from jaxmarl.policies.overcooked_v2.soup import CAUTION_LEVELS

NEAR = 2  # steps apart at which a single step would make the players neighbours


class CueParams(NamedTuple):
    prior_count: (
        jax.Array
    )  # pseudo-observations pulling the estimate to the middle level
    sharpness: jax.Array  # how sharply the judgment follows the estimate


class _Counts(NamedTuple):
    near: jax.Array  # moves made while close, and how many of them stood still
    wait_near: jax.Array
    far: jax.Array
    wait_far: jax.Array
    was_near: jax.Array  # whether the players are close in the current state
    was_far: jax.Array
    surprise: jax.Array


class CueObserver(ObserverPolicy):
    def __init__(self, env, watched, levels=tuple(CAUTION_LEVELS)):
        if env.num_agents != 2:
            raise ValueError("CueObserver is written for two players")
        self.env = env
        self.watched = tuple(seat for seat in env.agents if seat in watched)
        self.labels = tuple(levels)
        self.levels = jnp.array([CAUTION_LEVELS[name] for name in self.labels])

    def init(self, params):
        zero = jnp.zeros(())
        return tuple(
            _Counts(zero, zero, zero, zero, jnp.array(False), jnp.array(False), zero)
            for _ in self.watched
        )

    def _rates(self, c: _Counts):
        wait_far = (c.wait_far + 1.0) / (c.far + 2.0)
        wait_near = (c.wait_near + 1.0) / (c.near + 2.0)
        return wait_near, wait_far

    def _action(self, c: _Counts):
        wait_near, wait_far = self._rates(c)
        p_stay = jnp.where(c.was_near, wait_near, wait_far)
        p = jnp.full((NUM_ACTIONS,), (1.0 - p_stay) / (NUM_ACTIONS - 1))
        return jnp.log(p.at[STAY].set(p_stay))

    def step(self, params: CueParams, mem, seen: Seen):
        state, _ = seen.view
        pos = jnp.stack([state.agents.pos.y, state.agents.pos.x], -1)
        apart = jnp.abs(pos[0] - pos[1]).sum()
        out = []
        for seat, c in zip(self.watched, mem):
            a = seen.last_action[self.env.agents.index(seat)]
            moved = a >= 0
            stayed = (a == STAY).astype(jnp.float32)
            surprise = jnp.where(moved, -self._action(c)[jnp.maximum(a, 0)], 0.0)
            near, far = c.was_near & moved, c.was_far & moved
            out.append(
                _Counts(
                    near=c.near + near,
                    wait_near=c.wait_near + near * stayed,
                    far=c.far + far,
                    wait_far=c.wait_far + far * stayed,
                    was_near=apart == NEAR,
                    was_far=apart > NEAR,
                    surprise=surprise,
                )
            )
        return tuple(out), jnp.zeros((NUM_ACTIONS,))

    def predict(self, params: CueParams, mem):
        out = {}
        for seat, c in zip(self.watched, mem):
            wait_near, wait_far = self._rates(c)
            excess = jnp.clip((wait_near - wait_far) / (1.0 - wait_far), 0.0, 1.0)
            middle = self.levels[len(self.levels) // 2]
            estimate = (c.near * excess + params.prior_count * middle) / (
                c.near + params.prior_count
            )
            caution = jax.nn.log_softmax(
                -params.sharpness * (estimate - self.levels) ** 2
            )
            out[seat] = Judgment(
                action=self._action(c),
                traits={"caution": caution},
                p_blocked=jnp.zeros(()),
                surprise=c.surprise,
            )
        return out
