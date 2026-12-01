from conman.stats import half_width, paired_difference, percentile, round1


def test_round1_rounds_half_up():
    assert round1(0.25) == 0.3
    assert round1(12.45) == 12.5
    assert round1(-0.05) == -0.1


def test_percentile_interpolates():
    assert percentile([0.0, 10.0], 0.5) == 5.0
    assert percentile([1.0, 2.0, 3.0], 1.0) == 3.0


def test_paired_difference_is_deterministic():
    pairs = [(0.0, 1.0)] * 6 + [(1.0, 1.0)] * 4
    mean, interval = paired_difference(pairs)
    assert mean == 0.6
    assert interval == paired_difference(pairs)[1]
    assert interval[0] <= mean <= interval[1]


def test_half_width_of_a_constant_is_zero():
    assert half_width([1, 1, 1, 1], lambda rows: sum(rows) / len(rows)) == 0.0
