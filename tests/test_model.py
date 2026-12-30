import numpy as np
import pandas as pd

from keiba.model import _prior_rate, adjust_valid_from


def _frame(n_days=10, per_day=2):
    rows = []
    for d in range(n_days):
        for r in range(per_day):
            for h in range(3):
                rows.append({"race_id": f"{d:02d}{r}", "date": pd.Timestamp("2026-07-01") + pd.Timedelta(days=d),
                             "sire_id": None, "jockey_id": f"j{h}", "is_win": int(h == 0),
                             "is_top3": 1, "_obs": 1})
    return pd.DataFrame(rows)


def test_prior_rate_all_keys_missing():
    # 血統を取得していない（sire_id が全部空）ときも落ちずに NaN を返す
    df = _frame()
    r = _prior_rate(df, ["sire_id"], "ss", rates=("top3",))
    assert list(r.columns) == ["ss_runs", "ss_top3"]
    assert r.isna().all().all()
    r = _prior_rate(df, ["jockey_id"], "j")
    assert r["j_win_rate"].notna().all()


def test_adjust_valid_from_short_data():
    df = _frame(n_days=10, per_day=2)  # 20 レース
    # 検証開始日がデータより前 → 古い7割で学習するようにずらす
    vf = adjust_valid_from(df, pd.Timestamp("2026-01-01"), min_train_races=300)
    assert vf == pd.Timestamp("2026-07-08")
    # 検証開始日がデータより後（検証が空）でもずらす
    assert adjust_valid_from(df, pd.Timestamp("2027-01-01"), 300) == pd.Timestamp("2026-07-08")
    # 学習が十分あればそのまま
    vf = pd.Timestamp("2026-07-09")
    assert adjust_valid_from(df, vf, min_train_races=10) == vf
    assert np.isfinite(vf.value)


def test_order_metrics_perfect_and_reversed():
    from keiba.model import order_metrics
    d = pd.DataFrame({"race_id": ["a"] * 5 + ["b"] * 5, "finish_pos": [1, 2, 3, 4, 5] * 2,
                      "s": [5, 4, 3, 2, 1, 1, 2, 3, 4, 5]})
    m = order_metrics(d, "s")
    assert m["order_races"] == 2
    assert abs(m["spearman"] - 0.0) < 1e-9          # +1 と -1 の平均
    assert m["top1_win"] == 0.5 and m["tierce_hit"] == 0.5 and m["trio_hit"] == 0.5
    assert abs(m["top3_overlap"] - (3 + 1) / 6) < 1e-9


def test_order_metrics_skips_small_fields_and_missing():
    from keiba.model import order_metrics
    d = pd.DataFrame({"race_id": ["a"] * 3 + ["b"] * 5, "finish_pos": [1, 2, 3, 1, 2, 3, 4, None],
                      "s": [3, 2, 1, 4, 3, 2, 1, 9]})
    m = order_metrics(d, "s")
    assert m["order_races"] == 1 and abs(m["spearman"] - 1) < 1e-9


def test_order_score_blends_market_and_falls_back():
    from keiba.model import order_score
    d = pd.DataFrame({"race_id": ["a"] * 3 + ["b"] * 3, "score": [3.0, 2.0, 1.0] * 2,
                      "odds_win": [10.0, 5.0, 2.0, np.nan, 5.0, 2.0]})
    s = order_score(d, market_weight=0.6)
    # a：オッズの方が重いので並びが逆になる / b：オッズが欠けているのでランキングの点数だけ
    assert s.iloc[2] > s.iloc[0]
    assert s.iloc[3] > s.iloc[4] > s.iloc[5]
    assert (order_score(d, market_weight=0) .iloc[:3].diff().dropna() < 0).all()


def test_past_window_matches_rolling():
    from keiba.model import past_window
    rng = np.random.default_rng(0)
    n = 3000
    d = pd.DataFrame({"h": np.sort(rng.integers(0, 300, n)), "x": rng.normal(size=n)})
    d.loc[rng.random(n) < 0.2, "x"] = np.nan
    g = d.groupby("h", sort=False)["x"]
    for k in (1, 3, 5):
        old_mean = g.transform(lambda s: s.shift(1).rolling(k, min_periods=1).mean())
        old_max = g.transform(lambda s: s.shift(1).rolling(k, min_periods=1).max())
        np.testing.assert_allclose(past_window(g, k, "mean"), old_mean, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(past_window(g, k, "max"), old_max, rtol=1e-9, atol=1e-12)


def test_add_market_features_and_bets():
    from keiba.betting import market_win_bets
    from keiba.model import add_market_features
    df = pd.DataFrame({"race_id": ["a"] * 3 + ["b"] * 2, "horse_no": [1, 2, 3, 1, 2],
                       "odds_win": [2.0, 4.0, None, 1.5, 3.0], "popularity": [np.nan] * 5,
                       "field_size": [3, 3, 3, 2, 2]})
    d = add_market_features(df)
    # オッズの無い馬は NaN、人気はオッズ順で補う
    assert np.isnan(d.loc[2, "mkt_p"])
    assert d.loc[0, "mkt_p"] == 0.5 / 0.75
    assert list(d["popularity"].iloc[:2]) == [1, 2]
    assert abs(d.loc[3, "mkt_p"] + d.loc[4, "mkt_p"] - 1) < 1e-9
    # 期待値 1.2 以上・オッズ20倍以下・勝率5%以上だけ同額で買う
    b = market_win_bets([1, 2, 3, 4], [0.5, 0.35, 0.04, 0.1], [2.0, 4.0, 40.0, 25.0], min_ev=1.2, max_odds=20)
    assert list(b["買い目"]) == ["2"]
    assert int(b["金額"].iloc[0]) == 100
    assert market_win_bets([], [], []).empty
