# Policies

`jaxmarl.policies` provides programmed players with known types. Each type is a fixed policy, and the exact probability of every move it makes is recorded. Use them as partners or opponents whose type a learner has to work out, and as ground truth: the exact posterior over a player's type can be computed from any recorded run.

| Family | Env | Types |
| --- | --- | --- |
| `overcooked_v2.soup` | Overcooked-V2, full view, 2 players | runner, plater, flex, lazy; optionally × reckless, slightly_cautious, cautious |
| `coin_game.reciprocity` | Coin Game | cooperator, defector, tit_for_tat, grim |

![Soup players: a runner and a plater](imgs/policies_overcooked.gif){ width=240px }
![Reciprocity players: a defector against tit-for-tat](imgs/policies_coin_game.gif){ width=420px }

The GIFs come from `python -m jaxmarl.policies.overcooked_v2.demo` and `python -m jaxmarl.policies.coin_game.demo`, which also print the posterior over each player's type.

## Concepts

- **Policy**: code only. `step(params, mem, seen)` returns the new memory and the logits of the next move.
- **Type**: the `params` of a policy. A **Population** is one policy, a stacked set of types with names, and a prior over them.
- **Seat**: an entry of `env.agents`. Each seat played by a population draws a type from the prior at the start of every episode.

Every policy follows four rules, which make replay and the exact posterior possible:

1. No randomness: `step` returns logits, and the runner makes the only random draw.
2. Memory depends only on what the seat saw and did.
3. Hidden choices, such as a goal, are summed over inside `step`, never sampled.
4. A policy reads only its `view`, by default the env's observation for the seat.

## Roll out and infer the type

```python
import jax
from jaxmarl import make
from jaxmarl.policies import rollout, type_posterior
from jaxmarl.policies.coin_game.reciprocity import make_population

env = make("coin_game")
population = make_population(env)
seats = {"0": population.only("defector"), "1": population}  # seat 1 draws a type

traj = jax.jit(lambda key: rollout(env, seats, key, 100))(jax.random.PRNGKey(0))
log_post = type_posterior(population, env, traj, "1")  # [T, K]
print(traj.type_idx[-1, 1], jax.numpy.exp(log_post[-1]))
```

`rollout` returns a `Traj`: states, observations, moves, the exact log-probabilities of every seat's move, rewards, and the type playing each seat. It can be `vmap`-ed over keys.

## Train against a population

`FixedSeats` is a `MultiAgentEnv` in which some seats are played by populations; only the other seats are exposed, so JaxMARL wrappers and training scripts run on it unchanged.

```python
import jax
from jaxmarl import make
from jaxmarl.policies import FixedSeats
from jaxmarl.policies.overcooked_v2.soup import make_population

base = make("overcooked_v2", layout="cramped_room")
env = FixedSeats(base, {"agent_1": make_population(base)})
obs, state = env.reset(jax.random.PRNGKey(0))  # env.agents == ["agent_0"]
truth = env.seat_state(state, "agent_1")  # type_idx and next-move logp, for evaluation
```

## Cautious players

`make_population(env, roles=..., cautions=...)` crosses soup roles with caution levels, named like `"flex/cautious"`. A cautious player stands still instead of stepping next to the other player, with probability 0, 0.4 or 0.8. On `cramped_room`, two flex players block each other on 7.7%, 1.9% and 0.6% of moves from reckless to cautious, and all three levels deliver soup.

## Observers

An observer is a `Policy` whose memory is its belief about the seats it watches. `predict` returns a `Judgment` per watched seat: the next move's log-probabilities, traits on fixed response scales (such as caution), the chance the next move is blocked, and the surprise at the last move. Each observer is a hypothesis about how a mind judges others, and its `params` are the knobs fitted to a subject.

```python
import jax
from jaxmarl import make
from jaxmarl.policies import rollout
from jaxmarl.policies.observe import EXACT, BayesObserver, name_readout, watch
from jaxmarl.policies.overcooked_v2 import events
from jaxmarl.policies.overcooked_v2.soup import CAUTION_LEVELS, make_population

env = make("overcooked_v2", layout="cramped_room", max_steps=60)
pop = make_population(env, roles=["flex", "lazy"], cautions=list(CAUTION_LEVELS))
seats = {seat: pop for seat in env.agents}
traj = rollout(env, seats, jax.random.PRNGKey(0), 60)

observer = BayesObserver(
    env, seats,
    readout={"caution": name_readout(pop.names, 1, tuple(CAUTION_LEVELS))},
    expected_blocked=events.expected_blocked,
)
judged = watch(observer, EXACT, env, traj)  # {seat: Judgment}, each with a leading [T] axis
```

- `BayesObserver` with `BayesParams(retention, beta)`: Bayes over a population. `EXACT` is the exact posterior of `type_posterior`, computed online; `retention < 1` forgets and `beta` weighs evidence.
- `overcooked_v2.cue.CueObserver` with `CueParams(prior_count, sharpness)`: judges caution from how much more a player waits when 2 steps from the other player than when far from it.
- `watch` runs any observer as a spectator over a recorded run. Seated observers are not built yet.
- `python -m jaxmarl.policies.overcooked_v2.recovery` checks that the observers can be told apart from caution ratings (model recovery).

## Add a policy family

Subclass `Policy`, write a `make_population(env)` that stacks the types' params, and add a case to `tests/policies/conftest.py`. The conformance tests then check that recorded probabilities are distributions, that `replay` reproduces them (rule 2), and that `FixedSeats` leaves the env unchanged.

## API

::: jaxmarl.policies.base.Policy
    options:
        show_root_heading: true

::: jaxmarl.policies.base.Population
    options:
        show_root_heading: true

::: jaxmarl.policies.play.rollout
    options:
        show_root_heading: true

::: jaxmarl.policies.play.FixedSeats
    options:
        show_root_heading: true

::: jaxmarl.policies.play.Traj
    options:
        show_root_heading: true

::: jaxmarl.policies.posterior.type_posterior
    options:
        show_root_heading: true

::: jaxmarl.policies.posterior.replay
    options:
        show_root_heading: true

::: jaxmarl.policies.observe.watch
    options:
        show_root_heading: true

::: jaxmarl.policies.observe.BayesObserver
    options:
        show_root_heading: true

::: jaxmarl.policies.observe.Judgment
    options:
        show_root_heading: true
