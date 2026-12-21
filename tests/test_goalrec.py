import numpy as np

from goalrec.actor import move_probabilities
from goalrec.observer import Observer, entropy
from goalrec.sensing import quadrant_regions
from goalrec.world import GridWorld

WORLD = GridWorld(6, 6, goals=[(0, 0), (5, 5)])


def test_move_probabilities_sum_to_one_and_favour_goal():
    p = move_probabilities(WORLD, (2, 2), (0, 0), beta=3.0)
    assert np.isclose(p.sum(), 1.0)
    assert p[0] > p[1]  # up (towards goal) beats down


def test_full_view_update_moves_belief_toward_true_goal():
    obs = Observer(WORLD, beta=3.0)
    everything = {(r, c) for r in range(6) for c in range(6)}
    obs.update((3, 3), everything, (2, 3))  # moved up, towards (0, 0)
    assert obs.posterior[0] > 0.5


def test_unseen_observation_is_still_valid_probability():
    obs = Observer(WORLD)
    obs.update((3, 3), quadrant_regions(WORLD)[0], "unseen")
    assert np.isclose(obs.posterior.sum(), 1.0)


def test_sensing_never_increases_expected_entropy():
    obs = Observer(WORLD)
    for region in quadrant_regions(WORLD):
        assert obs.expected_entropy((3, 3), region) <= entropy(obs.posterior) + 1e-9
