"""Observers: agents that watch other seats and judge them.

An observer is a ``Policy`` whose memory is its belief about the seats it watches, so it
follows the same rules as any player: its belief depends only on what it saw.  ``predict``
reads its current judgments out of that memory.  Each observer is one hypothesis about how a
mind judges others; its ``params`` are the knobs that are fitted to a subject's judgments.

A *spectator* watches from outside: each step it sees the env state, every seat's
observation, every seat's action mask (``Seen.avail`` is ``[N, A]``) and every seat's
previous move (``Seen.last_action`` is ``[N]``).  ``watch`` runs an observer this way over a
recorded ``Traj``.  Seated observers, which see only their own seat, come later.

``BayesObserver`` is the ideal-observer family: Bayes over a ``Population`` of types, with a
memory knob (``retention``) and an evidence-weight knob (``beta``).  At ``EXACT`` it is the
exact posterior of ``type_posterior``, computed online.
"""

from typing import Any, Callable, Dict, NamedTuple, Optional, Sequence

import jax
import jax.numpy as jnp

from jaxmarl.policies.base import (
    Policy,
    Population,
    Seen,
    masked_log_probs,
    num_actions,
)
from jaxmarl.policies.play import Traj
from jaxmarl.policies.posterior import _episode_starts


class Judgment(NamedTuple):
    """An observer's judgments about one watched seat, made before that seat's next move."""

    action: jax.Array  # [A] log-probabilities of the seat's next move
    traits: Dict[str, jax.Array]  # trait -> [C] log-probabilities on its response scale
    p_blocked: jax.Array  # chance the next move is blocked by another player
    surprise: (
        jax.Array
    )  # -log p(the move the seat just made); 0 when it has not moved yet


class ObserverPolicy(Policy):
    """A policy that keeps judgments about the seats in ``self.watched``."""

    watched: Sequence[Any]

    def view(self, env, state, obs, seat):
        """A spectator sees the env state and every seat's observation."""
        return state, obs

    def predict(self, params, mem) -> Dict[Any, Judgment]:
        raise NotImplementedError


def watch(observer: ObserverPolicy, params, env, traj: Traj, me=None):
    """Run ``observer`` over a recorded run, step by step.

    Returns ``{seat: Judgment}`` with a leading ``[T]`` axis: row ``t`` holds the judgments
    made after seeing state ``t`` and before move ``t``.  The observer starts afresh at every
    episode.  ``me=None`` watches as a spectator.
    """
    if me is not None:
        raise NotImplementedError("seated observers are not built yet")
    start = _episode_starts(traj)
    previous = jnp.concatenate(
        [jnp.full((1, traj.action.shape[1]), -1, dtype=jnp.int32), traj.action[:-1]]
    )
    last_action = jnp.where(start[:, None], -1, previous).astype(jnp.int32)
    views = jax.vmap(lambda s, o: observer.view(env, s, o, me))(traj.state, traj.obs)

    def f(mem, x):
        view, avail, last, first = x
        fresh = observer.init(params)
        mem = jax.tree.map(lambda a, b: jax.lax.select(first, a, b), fresh, mem)
        mem, _ = observer.step(params, mem, Seen(view, avail, last))
        return mem, observer.predict(params, mem)

    _, judgments = jax.lax.scan(
        f, observer.init(params), (views, traj.avail, last_action, start)
    )
    return judgments


def name_readout(names: Sequence[str], part: int, labels: Sequence[str], sep="/"):
    """``[C, K]`` 0/1 matrix: type ``k`` has label ``c`` in part ``part`` of its name.

    ``name_readout(pop.names, 1, CAUTION_LEVELS)`` maps ``"flex/cautious"``-style types onto
    the caution scale.
    """
    return jnp.array(
        [[name.split(sep)[part] == label for name in names] for label in labels],
        dtype=jnp.float32,
    )


def _log_readout(matrix, log_post):
    return jnp.log(jnp.maximum(matrix @ jnp.exp(log_post), 1e-30))


class BayesParams(NamedTuple):
    retention: jax.Array  # share of past evidence kept each step; 1 keeps it all
    beta: jax.Array  # weight on each move's evidence (likelihood temperature)


EXACT = BayesParams(retention=jnp.array(1.0), beta=jnp.array(1.0))


class _Belief(NamedTuple):
    evidence: jax.Array  # [K] accumulated, weighted log-likelihood of each type
    type_mem: Any  # each type's policy memory, stacked [K, ...]
    logp: jax.Array  # [K, A] each type's log-probabilities of the seat's next move
    surprise: jax.Array


class BayesMem(NamedTuple):
    beliefs: tuple  # one _Belief per watched seat
    p_blocked: jax.Array  # [len(watched)]


class BayesObserver(ObserverPolicy):
    """Bayes over the types of each watched seat's population.

    ``model`` maps each watched seat to the population the observer believes plays it.
    ``readout`` maps a trait name to a ``[C, K]`` 0/1 matrix from types to that trait's
    labels (see ``name_readout``); every watched population must then have the same types.
    ``expected_blocked(state, logp[N, A]) -> [N]`` predicts blocked moves from every seat's
    predicted move; it is used only when every seat is watched.

    Update after a seat's move ``a``:  evidence <- retention * evidence + beta * log p_k(a),
    and the belief is the prior times exp(evidence).  ``EXACT`` gives the exact posterior.
    """

    def __init__(
        self,
        env,
        model: Dict[Any, Population],
        readout: Optional[Dict[str, jax.Array]] = None,
        expected_blocked: Optional[Callable] = None,
    ):
        self.env = env
        self.model = tuple((seat, model[seat]) for seat in env.agents if seat in model)
        self.watched = tuple(seat for seat, _ in self.model)
        self.readout = dict(readout or {})
        for name, matrix in self.readout.items():
            for _, pop in self.model:
                if matrix.shape[1] != len(pop):
                    raise ValueError(f"readout {name!r} needs {len(pop)} columns")
        everyone = set(self.watched) == set(env.agents)
        self.expected_blocked = expected_blocked if everyone else None

    def init(self, params):
        beliefs = []
        for seat, pop in self.model:
            k = len(pop)
            mems = [pop.policy.init(pop.get(i)) for i in range(k)]
            beliefs.append(
                _Belief(
                    evidence=jnp.zeros((k,)),
                    type_mem=jax.tree.map(lambda *xs: jnp.stack(xs), *mems),
                    logp=jnp.full(
                        (k, num_actions(self.env, seat)),
                        -jnp.log(num_actions(self.env, seat)),
                    ),
                    surprise=jnp.zeros(()),
                )
            )
        return BayesMem(tuple(beliefs), jnp.zeros((len(self.model),)))

    def _log_post(self, pop, belief):
        return jax.nn.log_softmax(jnp.log(pop.probs) + belief.evidence)

    def _action(self, pop, belief):
        return jax.nn.logsumexp(
            self._log_post(pop, belief)[:, None] + belief.logp, axis=0
        )

    def step(self, params: BayesParams, mem: BayesMem, seen: Seen):
        state, obs = seen.view
        beliefs = []
        for (seat, pop), belief in zip(self.model, mem.beliefs):
            i = self.env.agents.index(seat)
            a = seen.last_action[i]
            moved = a >= 0
            ll = belief.logp[:, jnp.maximum(a, 0)]
            surprise = -jax.nn.logsumexp(self._log_post(pop, belief) + ll)
            evidence = params.retention * belief.evidence + params.beta * ll
            view = pop.policy.view(self.env, state, obs, seat)
            avail = seen.avail[i]
            type_mem, logits = jax.vmap(
                lambda p, m: pop.policy.step(p, m, Seen(view, avail, a))
            )(pop.params, belief.type_mem)
            beliefs.append(
                _Belief(
                    evidence=jnp.where(moved, evidence, belief.evidence),
                    type_mem=type_mem,
                    logp=jax.vmap(lambda lg: masked_log_probs(lg, avail))(logits),
                    surprise=jnp.where(moved, surprise, 0.0),
                )
            )
        p_blocked = mem.p_blocked
        if self.expected_blocked is not None:
            actions = jnp.stack(
                [self._action(pop, b) for (_, pop), b in zip(self.model, beliefs)]
            )
            p_blocked = self.expected_blocked(state, actions)
        logits = jnp.zeros((num_actions(self.env, self.watched[0]),))
        return BayesMem(tuple(beliefs), p_blocked), logits

    def predict(self, params, mem: BayesMem):
        out = {}
        for j, ((seat, pop), belief) in enumerate(zip(self.model, mem.beliefs)):
            log_post = self._log_post(pop, belief)
            out[seat] = Judgment(
                action=self._action(pop, belief),
                traits={
                    name: _log_readout(m, log_post) for name, m in self.readout.items()
                },
                p_blocked=mem.p_blocked[j],
                surprise=belief.surprise,
            )
        return out
