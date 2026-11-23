from keiba.dutch import drop_to_profit, dutch, summary, synthetic_odds


def test_synthetic_odds():
    assert abs(synthetic_odds([3.0, 6.0]) - 2.0) < 1e-9  # 1/(1/3+1/6)


def test_dutch_equalizes_payout_and_never_loses_when_possible():
    plan = dutch({"本命 1": 3.0, "対抗 5": 6.0, "穴 9": 15.0}, 10000)
    s = summary(plan, {"本命 1": 0.3, "対抗 5": 0.15, "穴 9": 0.05})
    assert s["合計"] <= 10000 and (plan["金額"] % 100 == 0).all()
    assert s["損しない"] and s["最低収支"] >= 0
    # 払戻はほぼそろう（100円単位の丸め分だけ違う）
    assert plan["当たったときの払戻"].max() - plan["当たったときの払戻"].min() <= 1500
    assert abs(s["合成オッズ"] - 1 / (1 / 3 + 1 / 6 + 1 / 15)) < 1e-9
    assert abs(s["当たる確率"] - 0.5) < 1e-9


def test_dutch_reports_loss_when_odds_too_low_and_suggests_drop():
    odds = {"a": 1.8, "b": 2.5, "c": 4.0}
    s = summary(dutch(odds, 10000))
    assert not s["損しない"]
    assert drop_to_profit(odds) == ["a"]
    assert synthetic_odds([2.5, 4.0]) > 1


def test_dutch_small_budget():
    assert dutch({"a": 3.0, "b": 5.0}, 100).empty


def test_make_combos_box_and_axis():
    from keiba.dutch import make_combos
    assert make_combos("ワイド", 1, [5, 9]) == ["1-5", "1-9", "5-9"]
    assert make_combos("馬単", 1, [5, 9], "axis") == ["1-5", "1-9"]
    assert len(make_combos("三連単", 1, [5, 9, 3])) == 24
    assert make_combos("三連単", 1, [5, 9], "axis") == ["1-5-9", "1-9-5"]
    assert make_combos("三連複", 1, [5]) == []
    assert make_combos("単勝", 1, [5]) == ["1", "5"]


def test_combo_prob_sums_to_one():
    import itertools

    from keiba.dutch import combo_prob
    p = {1: 0.5, 2: 0.3, 3: 0.15, 4: 0.05}
    assert abs(sum(combo_prob(p, "三連単", "-".join(map(str, q))) for q in itertools.permutations(p, 3)) - 1) < 1e-9
    assert abs(sum(combo_prob(p, "馬連", f"{a}-{b}") for a, b in itertools.combinations(p, 2)) - 1) < 1e-9
    assert abs(sum(combo_prob(p, "複勝", str(h)) for h in p) - 3) < 1e-9
