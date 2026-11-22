"""追加の特徴量：調教タイム（JRA-VAN の坂路・ウッド）とスピード指数。

どちらも「そのレースより前」の情報だけを使う。
- 調教：レース前日までの21日間の追い切り。タイムは「同じ日・同じトレセン・同じコース種別の平均」との差
  （その日の馬場の速さを打ち消す）。マイナスほど速い
- スピード指数：走破タイムを「その時点までの同じコース・距離の標準タイム」と「その日の馬場差」で補正した値。
  大きいほど速い。馬の特徴量は1つ前までの出走から作る
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import db

TRAINING_FEATURES = [
    "tr_n21", "tr_days_last", "tr_sakaro_best4f_rel", "tr_sakaro_best1f_rel", "tr_wood_best4f_rel",
    "tr_wood_best1f_rel", "tr_last1f_rel", "rel_tr_best4f",
]
SPEED_FEATURES = ["h_speed_last", "h_speed_mean3", "h_speed_best5", "rel_speed_best5", "rank_speed_best5"]


# ------------------------------------------------------------------ 調教
def load_trainings(engine, start: str | None = None) -> pd.DataFrame:
    """調教タイム。start を付けるとその日以降だけ（予想のときは直近だけ読めば足りる）。"""
    try:
        sql = "SELECT horse_id, date, kind, center, t4f, t1f FROM trainings"
        t = db.read_sql(engine, sql + " WHERE date >= :s", {"s": start}) if start else db.read_sql(engine, sql)
    except Exception:  # noqa: BLE001  （表がまだ無い古いDB）
        return pd.DataFrame(columns=["horse_id", "date", "kind", "center", "t4f", "t1f"])
    if t.empty:
        return t
    t["date"] = pd.to_datetime(t["date"])
    # 4F が 40〜75秒、1F が 10〜20秒 の範囲外は計測ミスとして捨てる
    t.loc[~t["t4f"].between(40, 75), "t4f"] = np.nan
    t.loc[~t["t1f"].between(10, 20), "t1f"] = np.nan
    g = t.groupby(["date", "kind", "center"])
    t["r4"] = t["t4f"] - g["t4f"].transform("mean")
    t["r1"] = t["t1f"] - g["t1f"].transform("mean")
    return t


def add_training_features(df: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    """df（race_id, horse_id, date を含む）に調教の特徴量を付ける。"""
    df = df.copy()
    for c in TRAINING_FEATURES:
        df[c] = np.nan
    if tr is None or tr.empty:
        return df
    tr = tr.sort_values(["horse_id", "date"]).reset_index(drop=True)

    # 各追い切りの時点で「その日を含む過去21日」の集計（馬ごとの時間窓）
    tr["one"] = 1.0
    for kind, pre in (("坂路", "sakaro"), ("ウッド", "wood")):
        m = tr["kind"] == kind
        tr[f"{pre}_r4"] = tr["r4"].where(m)
        tr[f"{pre}_r1"] = tr["r1"].where(m)
    roll = tr.groupby("horse_id", sort=False).rolling("21D", on="date", min_periods=1)
    agg = tr[["horse_id", "date"]].rename(columns={"date": "tr_date"})
    for out, col, fn in (("n21", "one", "sum"), ("sakaro4", "sakaro_r4", "min"), ("sakaro1", "sakaro_r1", "min"),
                         ("wood4", "wood_r4", "min"), ("wood1", "wood_r1", "min")):
        agg[out] = getattr(roll[col], fn)().to_numpy()  # tr は馬・日付順なので並びは同じ
    agg["last1"] = tr["r1"]
    # 同じ日に複数回あるときは最後の行（その日までの集計）を使う
    agg = agg.groupby(["horse_id", "tr_date"], as_index=False).last().sort_values("tr_date")

    left = df[["horse_id", "date"]].copy()
    left["_i"] = np.arange(len(df))
    left["key_date"] = left["date"] - pd.Timedelta(days=1)  # レース前日まで
    left = left.dropna(subset=["horse_id", "key_date"]).sort_values("key_date")
    m = pd.merge_asof(left, agg, left_on="key_date", right_on="tr_date", by="horse_id", direction="backward")
    gap = (m["date"] - m["tr_date"]).dt.days
    ok = gap.between(1, 21)
    idx = m["_i"].to_numpy()
    vals = {
        "tr_n21": m["n21"].where(ok, 0.0),
        "tr_days_last": gap.where(gap.between(1, 60)),
        "tr_sakaro_best4f_rel": m["sakaro4"].where(ok), "tr_sakaro_best1f_rel": m["sakaro1"].where(ok),
        "tr_wood_best4f_rel": m["wood4"].where(ok), "tr_wood_best1f_rel": m["wood1"].where(ok),
        "tr_last1f_rel": m["last1"].where(ok),
    }
    # 調教データが無い時期（JRA-VAN の収録前）は 0 ではなく欠損にする
    has_period = (m["date"] >= tr["date"].min() + pd.Timedelta(days=21))
    for c, v in vals.items():
        v = v.where(has_period)
        df.iloc[idx, df.columns.get_loc(c)] = v.to_numpy()
    best = df[["tr_sakaro_best4f_rel", "tr_wood_best4f_rel"]].min(axis=1)
    df["rel_tr_best4f"] = best - best.groupby(df["race_id"]).transform("mean")
    return df


# ------------------------------------------------------------------ スピード指数
def add_speed_features(df: pd.DataFrame) -> pd.DataFrame:
    """build_features の途中（time_behind などを作った後・馬の過去成績を作る前）で呼ぶ。

    df は date, race_id, horse_id, venue_code, surface, distance, time_sec, finish_pos, _obs を含む。
    """
    df = df.copy()
    obs = (df["_obs"] == 1) & df["time_sec"].notna() & (df["surface"] != "障害")
    # 1. 標準タイム：同じコース・距離の「過去の日」の勝ち時計の中央値（未来は使わない）
    win = df[obs & (df["finish_pos"] == 1)][["date", "venue_code", "surface", "distance", "time_sec"]]
    win = win.groupby(["venue_code", "surface", "distance", "date"], as_index=False)["time_sec"].median()
    win = win.sort_values("date")
    win["std"] = (win.groupby(["venue_code", "surface", "distance"])["time_sec"]
                  .transform(lambda s: s.expanding().median().shift(1)))
    win["n_prev"] = win.groupby(["venue_code", "surface", "distance"]).cumcount()
    win.loc[win["n_prev"] < 5, "std"] = np.nan
    df = df.merge(win[["venue_code", "surface", "distance", "date", "std"]],
                  on=["venue_code", "surface", "distance", "date"], how="left")
    # 2. 1000m あたりの秒差（プラスほど遅い）
    per_km = (df["time_sec"] - df["std"]) / df["distance"] * 1000
    # 3. 馬場差：その日・その競馬場・その馬場の勝ち馬の秒差の平均
    wmask = obs & (df["finish_pos"] == 1)
    var = per_km.where(wmask).groupby([df["date"], df["venue_code"], df["surface"]]).transform("mean")
    df["speed_fig"] = (-(per_km - var.fillna(0)) * 10).where(obs)
    df = df.drop(columns=["std"])
    return df


def _past_window(gcol, n: int, how: str) -> pd.Series:
    """1つ前から n 走前までの平均・最大（欠損は無視）。model.past_window と同じ（循環 import を避けて複製）。"""
    m = pd.concat([gcol.shift(k) for k in range(1, n + 1)], axis=1)
    return m.mean(axis=1) if how == "mean" else m.max(axis=1)


def add_horse_speed_history(df: pd.DataFrame) -> pd.DataFrame:
    """speed_fig から馬の過去の指数（1つ前までの出走）とレース内の相対値を作る。"""
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)["speed_fig"]
    prev = g.shift(1)
    df["h_speed_last"] = prev
    df["h_speed_mean3"] = _past_window(g, 3, "mean")
    df["h_speed_best5"] = _past_window(g, 5, "max")
    df = df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)
    gr = df.groupby("race_id")["h_speed_best5"]
    df["rel_speed_best5"] = df["h_speed_best5"] - gr.transform("mean")
    df["rank_speed_best5"] = gr.rank(ascending=False, method="min")
    return df
