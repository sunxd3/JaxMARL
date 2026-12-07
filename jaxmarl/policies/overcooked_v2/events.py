"""Blocked moves between the two Overcooked-V2 players: what happened, and what to expect.

A move is *blocked* when it would have taken the player onto a free floor cell but the other
player stopped it: both moved onto the same cell, the other stayed on that cell, or the two
tried to swap.  Bumping into a wall or counter is not a block.  The env neither reports
blocks nor penalises them.
"""

import jax
import jax.numpy as jnp

from jaxmarl.environments.overcooked_v2.common import StaticObject
from jaxmarl.policies.overcooked_v2.common import MOVE_DELTAS, NUM_ACTIONS


def blocked(state, actions):
    """bool[2]: whose move ``actions`` (int[2], ``env.agents`` order) the other player blocks."""
    pos = jnp.stack([state.agents.pos.y, state.agents.pos.x], -1)  # [2, (y, x)]
    height, width = state.grid.shape[:2]
    target = pos + MOVE_DELTAS[jnp.clip(actions, 0, 3)]
    inside = (target >= 0).all(-1) & (target[:, 0] < height) & (target[:, 1] < width)
    cell = jnp.clip(target, 0, jnp.array([height - 1, width - 1]))
    floor = state.grid[cell[:, 0], cell[:, 1], 0] == StaticObject.EMPTY
    moves = (actions < 4) & inside & floor
    new = jnp.where(moves[:, None], target, pos)
    meet = (new == new[::-1]).all(-1)
    swap = (new == pos[::-1]).all(-1) & (new[::-1] == pos).all(-1)
    return moves & (meet | swap)


def expected_blocked(state, logp):
    """float[2]: the chance that each player's next move is blocked, given independent
    move log-probabilities ``logp`` ``[2, A]`` for the two players."""
    a = jnp.arange(NUM_ACTIONS)
    table = jax.vmap(
        lambda i: jax.vmap(lambda j: blocked(state, jnp.stack([i, j])))(a)
    )(a)  # [A, A, 2]
    p = jnp.exp(logp)
    return jnp.einsum("a,b,abn->n", p[0], p[1], table.astype(p.dtype))
