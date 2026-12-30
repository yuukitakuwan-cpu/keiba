import pandas as pd

from keiba.dayplan import allocate_day, settle, split_day

RULE = {"min_ev": 1.2, "max_odds": 20, "min_prob": 0.05, "cap": 0.3, "unit": 100, "watch_ev": 0.9}


def race(rid, horses, basis="market", start="10:00"):
    return {"race": {"race_id": rid, "venue": "東京", "race_no": int(rid[-2:]), "start_time": start,
                     "race_name": "テスト"},
            "basis": basis, "reason": "理由", "notes": [],
            "horses": [{"馬番": n, "馬名": f"馬{n}", "買い目用勝率": p, "単勝オッズ": o} for n, p, o in horses]}


def test_split_day_buy_watch_skip():
    races = [
        race("202605050601", [(1, 0.30, 5.0), (2, 0.10, 11.0), (3, 0.02, 80.0)]),  # 1: EV1.5 買い / 2: EV1.1 注目
        race("202605050602", [(1, 0.50, 1.7), (2, 0.04, 40.0)]),                   # 見送り
        race("202605050603", [(1, 0.30, 5.0)], basis="blend"),                     # オッズ入りモデル無し → 見送り
    ]
    buys, watch, skips = split_day(races, RULE)
    assert list(buys["馬番"]) == [1] and buys["race_id"].iloc[0] == "202605050601"
    assert list(watch["馬番"]) == [2]
    assert watch["買いになるオッズ"].iloc[0] == 12.0  # 1.2 / 0.10
    assert set(skips["race_id"]) == {"202605050602", "202605050603"}
    assert "最高" in skips.set_index("race_id").at["202605050602", "理由"]


def test_allocate_day_caps_and_units():
    buys = pd.DataFrame({"race_id": ["a", "b", "c"], "発走": ["10:00", "11:00", "12:00"], "レース": ["1R", "2R", "3R"],
                         "馬番": [1, 2, 3], "馬名": ["x", "y", "z"], "勝率": [0.3, 0.2, 0.1],
                         "オッズ": [5.0, 7.0, 13.0], "期待値": [1.5, 1.4, 1.3],
                         "ケリー": [0.125, 0.0667, 0.025]})
    p = allocate_day(buys, 10000, RULE)
    assert (p["金額"] % 100 == 0).all() and (p["金額"] >= 100).all()
    assert p["金額"].max() <= 3000 and p["金額"].sum() <= 10000
    assert p.set_index("race_id")["金額"]["a"] >= p.set_index("race_id")["金額"]["c"]
    # 1点だけなら予算の30%だけ使う
    one = allocate_day(buys.iloc[:1], 10000, RULE)
    assert one["金額"].tolist() == [3000]
    # 予算が少なく最低額で足りないときは期待値の低い方から外す
    small = allocate_day(buys, 200, RULE)
    assert small["金額"].sum() <= 200 and len(small) == 2
    assert allocate_day(buys.iloc[0:0], 10000, RULE).empty


def test_settle_uses_payouts():
    plan = pd.DataFrame({"race_id": ["a", "b", "c"], "馬番": [1, 2, 3], "金額": [300, 200, 100]})
    pay = pd.DataFrame({"bet_type": ["単勝", "複勝"], "combination": ["1", "2"], "payout": [450, 150]})
    res = {"a": {"pos": {1: 1}, "pay": pay}, "b": {"pos": {2: 2}, "pay": pay}}
    s = settle(plan, res)
    assert s["払戻"].tolist()[:2] == [1350.0, 0.0]
    assert s["結果"].tolist() == ["的中", "ハズレ", "結果待ち"]


def test_live_odds_falls_back_to_init_after_limit():
    import json

    from keiba.collect import Collector

    calls = []

    class FakeFetcher:
        def get_html(self, url, **kw):
            calls.append(url.split("action=")[1])
            if url.endswith("update"):
                n = sum(1 for c in calls if c == "update")
                if n > 1:
                    return json.dumps({"status": "limit", "data": "", "reason": "user update limit"})
            return json.dumps({"status": "middle", "data": {"official_datetime": "2026-11-23 10:00:00",
                                                            "odds": {"1": {"01": ["3.5", "", "1"]}}}})

    col = Collector.__new__(Collector)
    col.fetcher = FakeFetcher()
    assert col._live_odds("202605050601", 1)["rows"][0]["odds"] == 3.5   # update
    assert col._live_odds("202605050601", 1)["rows"][0]["odds"] == 3.5   # limit → init
    col._live_odds("202605050601", 1)                                    # 以後は init だけ
    assert calls == ["update", "update", "init", "init"]


def test_split_day_uses_multi_type_tickets_and_settles_them():
    r = race("202605050604", [(1, 0.30, 5.0), (2, 0.35, 2.0), (3, 0.25, 3.5)])
    r["bets"] = [{"券種": "単勝", "買い目": "1", "軸": 1, "推定確率": 0.30, "オッズ": 5.0, "期待値": 1.5, "ケリー": 0.125},
                 {"券種": "ワイド", "買い目": "1-2", "軸": 1, "推定確率": 0.45, "オッズ": 3.0, "期待値": 1.35,
                  "ケリー": 0.175}]
    buys, _, skips = split_day([r], RULE)
    assert list(zip(buys["券種"], buys["買い目"])) == [("単勝", "1"), ("ワイド", "1-2")]
    assert skips.empty and (buys["馬名"] == "馬1").all()
    plan = allocate_day(buys, 1000, RULE)
    pay = pd.DataFrame({"bet_type": ["単勝", "ワイド", "ワイド"], "combination": ["2", "1-2", "2-3"],
                        "payout": [200, 310, 150]})
    s = settle(plan, {"202605050604": {"pos": {2: 1, 1: 2}, "pay": pay}}).set_index("券種")
    assert s.at["単勝", "結果"] == "ハズレ" and s.at["ワイド", "結果"] == "的中"
    assert s.at["ワイド", "払戻"] == 310 * s.at["ワイド", "金額"] / 100


def test_allocate_day_adds_reserves_on_thin_days():
    from keiba.dayplan import day_reserves
    rule = {**RULE, "min_per_day": 3}
    r = race("202605050605", [(1, 0.30, 5.0), (2, 0.20, 4.5)])
    r["reserve"] = [{"券種": "複勝", "買い目": "2", "軸": 2, "推定確率": 0.5, "オッズ": 1.9, "期待値": 0.95,
                     "ケリー": 0.0}]
    r2 = race("202605050606", [(1, 0.20, 4.5)])
    r2["reserve"] = [{"券種": "複勝", "買い目": "1", "軸": 1, "推定確率": 0.45, "オッズ": 2.0, "期待値": 0.9,
                      "ケリー": 0.0}]
    buys, _, _ = split_day([r, r2], rule)
    plan = allocate_day(buys, 10000, rule, day_reserves([r, r2]))
    assert (plan["区分"] == "買い候補").sum() == 1 and (plan["区分"] == "準候補").sum() == 2
    assert (plan.loc[plan["区分"] == "準候補", "金額"] == 100).all()
    assert len(allocate_day(buys, 10000, {**rule, "min_per_day": 0}, day_reserves([r, r2]))) == 1


def test_started_races_are_not_bought():
    r = race("202605050607", [(1, 0.30, 5.0)])
    r["started"] = True
    buys, _, skips = split_day([r], RULE)
    assert buys.empty and "発走済み" in skips["理由"].iloc[0]


def test_late_additions_use_leftover_budget():
    r = race("202605050608", [(1, 0.30, 5.0), (2, 0.25, 6.0)])
    r["bets"] = [{"券種": "単勝", "買い目": "1", "軸": 1, "推定確率": 0.30, "オッズ": 5.0, "期待値": 1.5, "ケリー": 0.125},
                 {"券種": "単勝", "買い目": "2", "軸": 2, "推定確率": 0.25, "オッズ": 6.0, "期待値": 1.5, "ケリー": 0.1,
                  "直前追加": True}]
    buys, _, _ = split_day([r], {**RULE, "min_per_day": 0})
    plan = allocate_day(buys, 10000, {**RULE, "min_per_day": 0}).set_index("買い目")
    early_only = allocate_day(buys[~buys["直前"]], 10000, {**RULE, "min_per_day": 0}).set_index("買い目")
    assert plan.at["1", "金額"] == early_only.at["1", "金額"]  # 前の買い目の金額は変わらない
    assert plan.at["2", "区分"] == "直前追加" and plan["金額"].sum() <= 10000
