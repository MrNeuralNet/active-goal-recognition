# active-goal-recognition

A pet project exploring **active goal recognition**: how an observer should *act* to work out
another agent's hidden goal, combining Bayesian and decision-theoretic reasoning with planning and,
later, reinforcement learning.

This repository is a **starter scaffold**, not a finished project. It has a small grid world,
an actor with a hidden goal, a Bayesian observer and a first "active" sensing policy to compare
against a passive one.

## The idea

Plain goal recognition watches an agent and infers its goal from what it does. In the **active**
version the observer's own choices decide what it gets to see: where to point a sensor, where to
stand, when to ask. Good choices reveal the goal sooner.

The starter setup:

- **Actor**: moves in a grid towards one of several candidate goals. It is noisily rational: it
  prefers moves that shorten the distance to its goal, with a Boltzmann (softmax) choice so that
  it sometimes takes other moves.
- **Observer**: keeps a posterior over the candidate goals, P(goal | observations), updated with
  Bayes' rule using the same actor model.
- **Sensing**: each step the observer chooses one region to watch. It only sees the actor's move
  if the actor is inside that region. Unseen steps are still informative, because "not seen in
  region X" rules out some moves.
- **Active policy**: pick the region with the largest expected information gain (expected drop in
  posterior entropy) for the next step. The passive baseline picks a region at random.

## Layout

```
goalrec/
  world.py       grid world, candidate goals, shortest-path distances
  actor.py       noisily rational actor with a hidden goal
  observer.py    Bayesian posterior over goals with partial observations
  sensing.py     sensor regions, information-gain and random sensing policies
  experiment.py  run an episode and record the posterior over time
examples/
  compare_policies.py  active vs. random sensing over many episodes
tests/
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python examples/compare_policies.py
pytest
```

## Roadmap

- [ ] Plan several steps ahead instead of one (POMDP-style lookahead)
- [ ] Let the observer move as well as sense, with a cost for each action
- [ ] Learn the sensing policy with reinforcement learning and compare with the greedy rule
- [ ] Actors that know they are watched, including deceptive ones (links to TrustDynamics)
- [ ] Goals that are not just locations, such as plans over sub-goals
- [ ] Plots of the posterior over time

## Status

Early exploration. Nothing here is a result yet.
