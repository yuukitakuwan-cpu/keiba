import pandas as pd

from keiba.results import monthly, race_table, simulate, summary

RULE = {"min_ev": 1.2, "max_odds": 20, "min_prob": 0.05, "cap": 0.3, "unit": 100, "watch_ev": 0.9}


def frame():
    rows = []
    # レースA：本命1番（1番人気）が勝つ。2番は期待値 0.25×6=1.5 で買い → ハズレ
    for n, p, o, mp, f, pay in ((1, 0.50, 1.8, 0.50, 1, 180), (2, 0.25, 6.0, 0.15, 2, 0), (3, 0.25, 4.0, 0.35, 3, 0)):
        rows.append(("A", "2026-01-05", n, p, o, mp, f, pay))
    # レースB：3番が期待値 0.30×5=1.5 で買い → 的中（払戻 520円）。本命は1番（勝率0.4）で外れ
    for n, p, o, mp, f, pay in ((1, 0.40, 2.0, 0.45, 2, 0), (2, 0.30, 3.0, 0.30, 3, 0), (3, 0.30, 5.0, 0.25, 1, 520)):
        rows.append(("B", "2026-02-07", n, p, o, mp, f, pay))
    d = pd.DataFrame(rows, columns=["race_id", "date", "horse_no", "p_is_win", "odds_win", "mkt_p", "finish_pos",
                                    "win_payout"])
    d["date"] = pd.to_datetime(d["date"])
    d["popularity"] = d.groupby("race_id")["odds_win"].rank().astype(int)
    d["horse_name"] = "馬" + d["horse_no"].astype(str)
    d["venue"], d["race_no"], d["race_name"], d["surface"], d["distance"] = "東京", 1, "テスト", "芝", 1600
    return d


def test_race_table_top_pick_and_favorite():
    t = race_table(frame()).set_index("race_id")
    assert t.at["A", "本命の着順"] == 1 and t.at["B", "本命の着順"] == 2
    assert t.at["B", "勝ち馬"].startswith("3 ")
    assert t.at["B", "勝ち馬の人気"] == 3


def test_simulate_flat_and_summary():
    d = frame()
    b = simulate(d, RULE, "flat", 100)
    assert list(zip(b["race_id"], b["horse_no"])) == [("A", 2), ("B", 3)]
    assert b["払戻"].tolist() == [0.0, 520.0]
    s = summary(race_table(d), b)
    assert s["購入額"] == 200 and s["払戻"] == 520 and s["収支"] == 320 and s["的中"] == 1
    assert s["本命の勝率"] == 0.5
    m = monthly(b)
    assert m["累計収支"].tolist() == [-100.0, 320.0]


def test_simulate_day_budget_uses_allocation():
    b = simulate(frame(), RULE, "day", budget=10000)
    # 1日1点なので予算の30%（3000円）ずつ
    assert b["金額"].tolist() == [3000, 3000]
    assert b["払戻"].tolist() == [0.0, 15600.0]
