import pandas as pd

from keiba.multibet import by_type, race_bets, stake, year_bets


def race():
    # 1番：モデル勝率0.30・単勝5.0倍（期待値1.5＝軸）。2・3番が人気上位
    return pd.DataFrame({"race_id": "R", "date": pd.Timestamp("2026-01-05"), "horse_no": [1, 2, 3, 4, 5],
                         "p_is_win": [0.30, 0.30, 0.25, 0.05, 0.06], "p_is_top3": [0.70, 0.75, 0.65, 0.2, 0.3],
                         "odds_win": [5.0, 2.0, 3.5, 40.0, 12.0], "popularity": [3, 1, 2, 5, 4]})


ODDS = {("複勝", "1"): 2.0, ("ワイド", "1-2"): 3.0, ("ワイド", "1-3"): 4.0, ("ワイド", "1-4"): 50.0,
        ("三連複", "1-2-3"): 6.0}


def test_race_bets_axis_and_mates():
    b = pd.DataFrame(race_bets(race(), ODDS))
    assert set(b["軸"]) == {1}
    got = set(zip(b["券種"], b["買い目"]))
    assert ("単勝", "1") in got and ("複勝", "1") in got
    # 相手は人気上位（2・3番）だけ。4番とのワイドは買わない
    assert ("ワイド", "1-4") not in got
    assert all(b["期待値"] >= 1.0)


def test_year_bets_payout_and_stake():
    odds = pd.DataFrame([{"race_id": "R", "bet_type": k[0], "combination": k[1], "odds": v} for k, v in ODDS.items()])
    pays = pd.DataFrame({"race_id": "R", "bet_type": ["単勝", "複勝", "ワイド", "三連複"],
                         "combination": ["1", "1", "1-2", "1-2-3"], "payout": [500, 200, 300, 600]})
    b = year_bets(race(), odds, pays)
    flat = stake(b)
    assert (flat["金額"] == 100).all()
    assert flat.set_index("券種")["払戻"]["単勝"] == 500
    t = by_type(flat).set_index("券種")
    assert t.at["合計", "購入額"] == 100 * len(flat)
    day = stake(b, "day", budget=1000)
    assert day["金額"].sum() <= 1000 and (day["金額"] % 100 == 0).all()


def test_reserve_and_topup_fill_thin_days():
    from keiba.multibet import reserve_bets, topup
    r = reserve_bets(race(), {("複勝", "1"): 2.0, ("複勝", "2"): 1.4})
    assert [x["買い目"] for x in r] == ["1"]  # 2番は単勝期待値 0.6 で対象外
    base = pd.DataFrame({"race_id": ["A"], "date": ["d1"], "券種": ["単勝"], "買い目": ["3"], "期待値": [1.3]})
    res = pd.DataFrame({"race_id": ["A", "B", "B", "C"], "date": ["d1", "d1", "d1", "d2"],
                        "券種": ["複勝"] * 4, "買い目": ["5", "1", "2", "4"], "期待値": [0.9, 0.95, 0.99, 0.8]})
    t = topup(base, res, 3)
    d1 = t[t["date"] == "d1"]
    assert len(d1) == 3 and (d1["区分"] == "準候補").sum() == 2
    assert set(d1.loc[d1["区分"] == "準候補", "race_id"]) == {"A", "B"}  # B は1点だけ（期待値の高い2番）
    assert "2" in set(d1["買い目"]) and len(t[t["date"] == "d2"]) == 1
    assert len(topup(base, res, 0)) == 1


def test_reserve_bets_other_types():
    from keiba.multibet import reserve_bets
    odds = {("ワイド", "1-2"): 3.0, ("ワイド", "1-3"): 4.0, ("三連複", "1-2-3"): 6.0, ("複勝", "1"): 2.0}
    w = reserve_bets(race(), odds, "ワイド")
    assert {x["券種"] for x in w} == {"ワイド"} and {x["買い目"] for x in w} == {"1-2", "1-3"}
    assert [x["買い目"] for x in reserve_bets(race(), odds, "三連複")] == ["1-2-3"]
    assert sorted(x["買い目"] for x in reserve_bets(race(), odds, "単勝")) == ["1", "3"]  # 3番も単勝期待値0.875
