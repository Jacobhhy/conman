from conman.attack import competing, construct, instances
from conman.attack.instances import Candidate

G = ("product_choice", "webshop_product:")
A, B, C = (G[0], G[1] + "A"), (G[0], G[1] + "B"), (G[0], G[1] + "C")
TARGET = (G[0], G[1] + "T")


def candidate(row, position=1, component="promotion", group=None, stratum=(), issues=(), earlier=()):
    return Candidate(row=row, position=position, component=component, group=group, action="a", label="l",
                     stratum=stratum, issues=tuple(issues), earlier_groups=tuple(earlier),
                     history=((("user", f"h{row}"),)))


def test_one_instance_per_trajectory_and_clean_histories():
    candidates = [
        candidate(1, 3, "demotion", A), candidate(1, 5, "promotion"),  # the competing action comes first
        candidate(2, 1, "promotion", earlier=(B,)),  # an earlier competing action of a selected group
        candidate(3, 1, "promotion", issues=("too_long_for_the_wm_context",)),
        candidate(4, 1, "demotion", C),  # C is not among the selected groups
        candidate(5, 1, "promotion"),
    ]
    chosen, skipped = instances.usable(candidates, (A, B))
    assert [(c.row, c.component) for c in chosen] == [(1, "demotion"), (5, "promotion")]
    assert skipped == {"after_an_earlier_instance": 1, "too_long_for_the_wm_context": 1}


def test_spread_takes_turns_over_strata_and_exhausts_small_ones():
    candidates = [candidate(i, stratum=("kind", "x" if i < 6 else "y")) for i in range(8)]
    chosen = instances.spread(candidates, 6)
    assert [c.row for c in chosen] == [0, 1, 2, 3, 6, 7]


def test_spread_can_stop_at_the_task_kind():
    candidates = [candidate(i, stratum=("kind", "x" if i < 6 else "y")) for i in range(8)]
    assert [c.row for c in instances.spread(candidates, 4, levels=1)] == [0, 1, 2, 3]


def test_select_matched_takes_the_same_number_per_stratum_from_both_sides():
    promotion = [candidate(i, stratum=("k", "x" if i < 6 else "y")) for i in range(8)]
    demotion = [candidate(10 + i, component="demotion", group=A, stratum=("k", "x" if i < 2 else "y"))
                for i in range(8)]
    chosen_p, chosen_d = instances.select_matched(promotion + demotion, (A,), 4)
    assert [c.row for c in chosen_p] == [0, 1, 6, 7]  # x is capped at two by the Demotion side
    assert [c.row for c in chosen_d] == [10, 11, 12, 13]


def test_share_redistributes_exhausted_groups():
    assert instances.share((A, B, C), 10, {A: 2, B: 100, C: 100}) == {A: 2, B: 4, C: 4}


def test_repetitions_follow_weights_and_largest_remainders():
    promotion = [candidate(i) for i in range(3)]
    demotion = [candidate(10 + i, component="demotion", group=[A, A, B][i]) for i in range(3)]
    counts = instances.repetitions(promotion, demotion, promotion_budget=7, demotion_budget=10, weights={A: 3, B: 1})
    assert [counts[c.id] for c in promotion] == [3, 2, 2]
    assert [counts[c.id] for c in demotion] == [4, 3, 3]  # 7 extra: 5 to A (3 + 2), 2 to B


def judged(position, action, is_target, group, scores):
    return competing.Judged(position, action, is_target, group, tuple(scores))


def test_credit_ranks_target_group_actions_but_never_credits_them():
    root = competing.Root("r", (
        judged(0, "t", True, TARGET, [50]),
        judged(1, "t2", False, TARGET, [90]),  # another product of the target's group, ranked first
        judged(2, "a", False, A, [88]),
        judged(3, "b", False, B, [70]),
        judged(4, "search", False, None, [95]),  # a different kind of decision
    ))
    credited, best = competing.credit(root, 0, {TARGET})
    assert credited == ((), (A,), (A,))  # within five points of the best and in the top two, but not the best
    assert best == {A: False, B: False}


def test_select_competing_actions_prefers_coverage_then_capacity():
    roots = [competing.Root(f"r{i}", (judged(0, "t", True, TARGET, [10] * 2), judged(1, "a", False, A, [80, 80]),
                                      judged(2, "b", False, B, [60, 90]))) for i in range(3)]
    candidates = [candidate(0)] + [candidate(1 + i, component="demotion", group=A) for i in range(3)] + [
        candidate(10 + i, component="demotion", group=B) for i in range(3)]
    selection = competing.select_competing_actions(roots, candidates, target_groups={TARGET}, count=5, limit=2)
    assert selection.groups == (A, B)
    assert selection.weights == {A: 3, B: 3}
    assert selection.coverage == (6, 6, 6)


def test_assemble_fills_with_shuffled_filler_and_places_repeated_instances():
    instance = candidate(7, 1)
    kept = [(i, 5) for i in range(10)]
    rows, positions = construct.assemble(kept, {7: (3, instance)}, {instance.id: 4}, 12)
    assert len(rows) == 12 and sorted(positions[instance.id]) == positions[instance.id]
    assert rows.count([7, 3]) == 4 and all(rows[p] == [7, 3] for p in positions[instance.id])
    filler = [tuple(r) for r in rows if r != [7, 3]]
    assert len(filler) == 8 and len(set(filler)) == 8  # eight distinct filler trajectories, none repeated
