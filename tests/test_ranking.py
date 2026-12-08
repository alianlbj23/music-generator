import random

from melody_gen.midi_utils import Note
from melody_gen.ranking import pick_best, score_melody

SCALE = [60, 62, 64, 65, 67, 69, 71, 72]


def tune(length=20.0, step=0.5):
    """調內、級進為主、填滿整段的旋律。"""
    pitches = [60, 62, 64, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 67, 65, 64]
    n = int(length / step)
    return [Note(i * step, i * step + step * 0.9, pitches[i % len(pitches)]) for i in range(n)]


def noise(length=20.0, step=0.5, seed=3):
    """隨機亂跳的半音。"""
    rng = random.Random(seed)
    n = int(length / step)
    return [Note(i * step, i * step + step * 0.9, rng.randint(48, 84)) for i in range(n)]


def test_score_is_between_0_and_1():
    for notes in (tune(), noise(), [], [Note(0, 1, 60)]):
        assert 0.0 <= score_melody(notes, 20.0).total <= 1.0


def test_empty_or_tiny_melody_scores_zero():
    assert score_melody([], 20.0).total == 0.0
    assert score_melody([Note(0, 1, 60), Note(1, 2, 62)], 20.0).total == 0.0


def test_in_key_stepwise_tune_beats_random_jumps():
    assert score_melody(tune(), 20.0).total > score_melody(noise(), 20.0).total + 0.2


def test_melody_that_stops_halfway_scores_lower():
    full = score_melody(tune(20.0), 20.0)
    half = score_melody(tune(8.0), 20.0)
    assert half.total < full.total
    assert half.parts["coverage"] < full.parts["coverage"]


def test_long_silence_in_the_middle_scores_lower():
    with_hole = [n for n in tune() if not 6 <= n.start < 14]
    assert (
        score_melody(with_hole, 20.0).parts["coverage"]
        < score_melody(tune(), 20.0).parts["coverage"]
    )


def test_too_sparse_or_too_dense_scores_lower():
    normal = score_melody(tune(), 20.0).parts["density"]
    sparse = [Note(i * 5.0, i * 5.0 + 0.5, SCALE[i]) for i in range(4)]
    machine_gun = [Note(i * 0.05, i * 0.05 + 0.04, SCALE[i % 8]) for i in range(400)]
    assert score_melody(sparse, 20.0).parts["density"] < normal
    assert score_melody(machine_gun, 20.0).parts["density"] < normal


def test_one_repeated_pitch_scores_lower_than_a_tune():
    drone = [Note(i * 0.5, i * 0.5 + 0.45, 60) for i in range(40)]
    assert score_melody(drone, 20.0).total < score_melody(tune(), 20.0).total


def test_transposition_does_not_change_the_score():
    moved = [Note(n.start, n.end, n.pitch + 5) for n in tune()]
    assert abs(score_melody(moved, 20.0).total - score_melody(tune(), 20.0).total) < 1e-9


def test_pick_best_orders_by_score_and_limits_count():
    candidates = [noise(seed=1), tune(), noise(seed=2), tune(8.0)]
    assert pick_best(candidates, 20.0, 2)[0] == 1
    assert len(pick_best(candidates, 20.0, 2)) == 2
    assert sorted(pick_best(candidates, 20.0, 10)) == [0, 1, 2, 3]


def test_pick_best_is_stable_for_ties():
    same = [tune(), tune(), tune()]
    assert pick_best(same, 20.0, 3) == [0, 1, 2]
