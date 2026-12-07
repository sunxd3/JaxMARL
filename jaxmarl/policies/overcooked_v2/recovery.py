"""Model recovery for caution judgments: can the observer hypotheses be told apart?

python -m jaxmarl.policies.overcooked_v2.recovery

Three hypotheses about how a mind judges a soup player's caution:

* ideal  Bayes over the roles x caution population, exact (no free parameters);
* leaky  Bayes that forgets (``retention``) and weighs evidence (``beta``), fitted on a grid
         (``beta < 1`` is also the standard repair for an overconfident, misspecified model);
* cue    ``CueObserver``, which counts how often the player waits when close, fitted on a grid.

Synthetic subjects are drawn from each hypothesis at known parameters off the fitting grids,
and give a random rating some of the time (``--lapse``).  Each subject watches
the same clips and gives a caution rating (one of the levels, sampled from its judgment) at a
few probe times.  Every hypothesis is fitted to every subject, and the one with the best
two-fold cross-validated likelihood wins.  The hypotheses can be told apart if each
generator's subjects are recovered as their own hypothesis.

Clips are chosen by stimulus search: from many random episodes, keep those on which the
hypotheses' judgments disagree most.  The same recovery on random clips is the comparison.
"""

import argparse
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from jaxmarl import make
from jaxmarl.policies import rollout
from jaxmarl.policies.observe import BayesObserver, BayesParams, name_readout, watch
from jaxmarl.policies.overcooked_v2.cue import CueObserver, CueParams
from jaxmarl.policies.overcooked_v2.soup import CAUTION_LEVELS, make_population

SEAT = "agent_1"  # the player whose caution is rated
LEAKY_GRID = [
    BayesParams(jnp.array(r), jnp.array(b))
    for r, b in itertools.product([0.8, 0.9, 1.0], [0.3, 1.0, 3.0])
]
CUE_GRID = [
    CueParams(jnp.array(n), jnp.array(s))
    for n, s in itertools.product([1.0, 4.0, 16.0], [5.0, 20.0, 80.0])
]
IDEAL = LEAKY_GRID.index(BayesParams(jnp.array(1.0), jnp.array(1.0)))
# the generators' true parameters, deliberately off the fitting grids (except ideal's)
GENERATORS = {
    "ideal": ("bayes", BayesParams(jnp.array(1.0), jnp.array(1.0))),
    "leaky": ("bayes", BayesParams(jnp.array(0.95), jnp.array(0.6))),
    "cue": ("cue", CueParams(jnp.array(6.0), jnp.array(30.0))),
}
HYPOTHESES = {
    "ideal": ("bayes", [IDEAL]),
    "leaky": ("bayes", list(range(len(LEAKY_GRID)))),
    "cue": ("cue", list(range(len(CUE_GRID)))),
}


def judgments(env, pop, trajs, probes):
    """Caution judgments about ``SEAT`` at ``probes``: ``{"bayes": [G, clips, P, C], "cue": ...}``
    over the fitting grids, and ``{generator: [clips, P, C]}`` for the generators."""
    bayes = BayesObserver(
        env,
        {seat: pop for seat in env.agents},
        readout={"caution": name_readout(pop.names, 1, tuple(CAUTION_LEVELS))},
    )
    cue = CueObserver(env, [SEAT])

    def run(observer, grid):
        @jax.jit
        def one(params):
            j = jax.vmap(lambda t: watch(observer, params, env, t))(trajs)
            return j[SEAT].traits["caution"][:, probes]

        return jnp.stack([one(p) for p in grid])

    observers = {"bayes": bayes, "cue": cue}
    grids = {"bayes": run(bayes, LEAKY_GRID), "cue": run(cue, CUE_GRID)}
    truth = {g: run(observers[f], [p])[0] for g, (f, p) in GENERATORS.items()}
    return grids, truth


def disagreement(truth):
    """Per clip: mean Jensen-Shannon divergence between the generators' judgments."""
    p = [jnp.exp(r) for r in truth.values()]
    total = 0.0
    for a, b in itertools.combinations(range(len(p)), 2):
        m = 0.5 * (p[a] + p[b])

        def kl(x):
            return jnp.sum(x * (jnp.log(jnp.maximum(x, 1e-30)) - jnp.log(m)), -1)

        total = total + 0.5 * (kl(p[a]) + kl(p[b]))
    return total.mean(-1)


def recover(J, truth, key, subjects, lapse):
    """Confusion matrix ``[generator, winner]`` (fractions) over ``subjects`` per generator.

    A subject rates from its generator's judgment, except that with probability ``lapse``
    it picks a level at random.  Every hypothesis is fitted with the same lapse rate."""
    names = list(HYPOTHESES)
    clips = J["bayes"].shape[1]
    fold = np.arange(clips) % 2
    confusion = np.zeros((len(GENERATORS), len(names)))

    def with_lapse(logp):
        return jnp.log((1 - lapse) * jnp.exp(logp) + lapse / logp.shape[-1])

    for g, generator in enumerate(GENERATORS):
        rate = with_lapse(truth[generator])  # [clips, P, C]
        keys = jax.random.split(jax.random.fold_in(key, g), subjects)
        ratings = jax.vmap(lambda k: jax.random.categorical(k, rate))(
            keys
        )  # [S, clips, P]
        ratings = np.asarray(ratings)
        scores = []
        for family_h, grid in HYPOTHESES.values():
            # loglik[s, point, clip] of each subject's ratings under each grid point
            Jh = np.asarray(with_lapse(J[family_h][np.array(grid)]))  # [G, clips, P, C]
            ll = np.take_along_axis(Jh[None], ratings[:, None, :, :, None], axis=-1)[
                ..., 0
            ].sum(-1)  # [S, G, clips]
            cv = 0.0
            for f in (0, 1):
                best = ll[:, :, fold == f].sum(-1).argmax(-1)  # [S]
                cv = cv + ll[np.arange(subjects), best][:, fold != f].sum(-1)
            scores.append(cv)
        # ties go to the simpler hypothesis, which comes first in HYPOTHESES
        winner = np.argmax(np.stack(scores, -1) + 1e-6 * -np.arange(len(names)), -1)
        confusion[g] = np.bincount(winner, minlength=len(names)) / subjects
    return confusion


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layout", default="cramped_room")
    parser.add_argument(
        "--roles", nargs="+", default=["runner", "plater", "flex", "lazy"]
    )
    parser.add_argument("--steps", type=int, default=60, help="length of a clip")
    parser.add_argument("--candidates", type=int, default=256)
    parser.add_argument(
        "--clips", type=int, default=32, help="clips each subject rates"
    )
    parser.add_argument("--probes", type=int, nargs="+", default=[19, 39, 59])
    parser.add_argument("--subjects", type=int, default=50)
    parser.add_argument(
        "--lapse", type=float, default=0.1, help="chance of a random rating"
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = make("overcooked_v2", layout=args.layout, max_steps=args.steps)
    pop = make_population(env, roles=args.roles, cautions=list(CAUTION_LEVELS))
    seats = {seat: pop for seat in env.agents}
    key = jax.random.PRNGKey(args.seed)
    trajs = jax.jit(jax.vmap(lambda k: rollout(env, seats, k, args.steps)))(
        jax.random.split(key, args.candidates)
    )
    J, truth = judgments(env, pop, trajs, jnp.array(args.probes))
    score = np.asarray(disagreement(truth))
    chosen = np.argsort(-score)[: args.clips]
    random = np.arange(args.clips)  # the candidates are random episodes already

    names = list(HYPOTHESES)
    print(
        f"{args.layout}, roles {args.roles} x {list(CAUTION_LEVELS)}, {args.clips} clips of "
        f"{args.steps} steps, ratings at {args.probes}, {args.subjects} subjects per generator, "
        f"lapse {args.lapse}"
    )
    for label, pick in [("random clips", random), ("chosen clips", chosen)]:
        Jp = {k: v[:, pick] for k, v in J.items()}
        tp = {k: v[pick] for k, v in truth.items()}
        confusion = recover(
            Jp, tp, jax.random.fold_in(key, 1), args.subjects, args.lapse
        )
        print(f"\n{label} (mean disagreement {score[pick].mean():.3f})")
        print("generator \\ winner " + " ".join(f"{n:>6s}" for n in names))
        for g, row in zip(GENERATORS, confusion):
            print(f"{g:18s} " + " ".join(f"{x:6.2f}" for x in row))
        diagonal = np.diag(confusion).min()
        print(
            f"worst recovery {diagonal:.2f}: {'GO' if diagonal >= 0.8 else 'NO-GO'} (threshold 0.80)"
        )


if __name__ == "__main__":
    main()
