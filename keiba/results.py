"""レース結果タブ：その年のレースごとに「モデルの予想」と「実際の結果」を並べ、
買い方のルールどおりに馬券を買っていた場合の収支を出す。

予想は walk-forward（その年より前のデータだけで学習したモデル）の勝率なので、後出しではない。
ただし買う判断には確定オッズを使っている（実際に買えるのは締切前のオッズ）点に注意。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import db
from .dayplan import allocate_day

WF_PRED = "data/backtest/market_wf_pred.pkl"


def load_year(engine, pred_path, year: int) -> pd.DataFrame:
    """その年の予想（1頭1行）に、レース名・馬名・着順・単勝の払戻を付ける。"""
    p = pd.read_pickle(pred_path)
    p = p[p["date"].dt.year == year].copy()
    if p.empty:
        return p
    start, end = f"{year}-01-01", f"{year}-12-31"
    info = db.read_sql(engine, "SELECT e.race_id, e.horse_no, e.finish_pos, h.name AS horse_name, r.venue, "
                               "r.race_no, r.race_name, r.surface, r.distance, r.start_time FROM entries e "
                               "JOIN races r ON r.race_id=e.race_id LEFT JOIN horses h ON h.horse_id=e.horse_id "
                               "WHERE r.date BETWEEN :s AND :e", {"s": start, "e": end})
    pay = db.read_sql(engine, "SELECT p.race_id, p.combination, p.payout FROM payouts p JOIN races r "
                              "ON r.race_id=p.race_id WHERE p.bet_type='単勝' AND r.date BETWEEN :s AND :e",
                      {"s": start, "e": end})
    pay = pay[pay["combination"].astype(str).str.fullmatch(r"\d+")]
    pay = pay.assign(horse_no=pay["combination"].astype(int)).groupby(["race_id", "horse_no"])["payout"].sum()
    info["horse_no"] = info["horse_no"].astype(int)
    p["horse_no"] = p["horse_no"].astype(int)
    p = p.merge(info, on=["race_id", "horse_no"], how="left")
    p["win_payout"] = p.set_index(["race_id", "horse_no"]).index.map(pay).to_numpy(dtype=float)
    p["win_payout"] = np.nan_to_num(p["win_payout"], nan=0.0)
    return p.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


def race_table(df: pd.DataFrame) -> pd.DataFrame:
    """1レース1行：モデルの本命（勝率1位）と1番人気、それぞれの着順と、勝ち馬。"""
    d = df[df["p_is_win"].notna()]
    top = d.loc[d.groupby("race_id")["p_is_win"].idxmax()].set_index("race_id")
    fav = d.loc[d.groupby("race_id")["mkt_p"].idxmax()].set_index("race_id")
    win = d[d["finish_pos"] == 1].drop_duplicates("race_id").set_index("race_id")
    t = pd.DataFrame({
        "日付": top["date"].dt.date, "レース": top["venue"].fillna("") + top["race_no"].astype("Int64").astype(str) + "R",
        "レース名": top["race_name"], "コース": top["surface"].fillna("") + top["distance"].astype("Int64").astype(str),
        "本命": top["horse_no"].astype(str) + " " + top["horse_name"].fillna(""),
        "本命の勝率": top["p_is_win"], "本命のオッズ": top["odds_win"], "本命の着順": top["finish_pos"],
        "1番人気": fav["horse_no"].astype(str) + " " + fav["horse_name"].fillna(""),
        "1番人気の着順": fav["finish_pos"].reindex(top.index),
        "勝ち馬": (win["horse_no"].astype(str) + " " + win["horse_name"].fillna("")).reindex(top.index),
        "勝ち馬の人気": win["popularity"].reindex(top.index),
    })
    t["本命の着順"] = t["本命の着順"].astype("Int64")
    t["1番人気の着順"] = t["1番人気の着順"].astype("Int64")
    t["勝ち馬の人気"] = t["勝ち馬の人気"].astype("Int64")
    return t.reset_index().sort_values(["日付", "race_id"]).reset_index(drop=True)


def bet_candidates(df: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """買い方のルール（単勝・期待値 min_ev 以上・オッズ max_odds 以下・勝率 min_prob 以上）に当てはまる馬。"""
    d = df[df["p_is_win"].notna() & (df["odds_win"] > 0)]
    ev = d["p_is_win"] * d["odds_win"]
    b = d[(ev >= rule["min_ev"]) & (d["odds_win"] <= rule["max_odds"]) & (d["p_is_win"] >= rule["min_prob"])].copy()
    b["期待値"] = ev[b.index]
    b["ケリー"] = ((b["p_is_win"] * b["odds_win"] - 1) / (b["odds_win"] - 1)).clip(lower=0)
    return b


def simulate(df: pd.DataFrame, rule: dict, mode: str = "flat", stake: int = 100,
             budget: float = 10000) -> pd.DataFrame:
    """買っていた場合の馬券の一覧（1点1行）。

    mode="flat"：1点 stake 円ずつ
    mode="day" ：1日の予算 budget を「今日の予想」と同じ配り方（ケリーの割合・1点は予算の30%まで）で配る
    """
    b = bet_candidates(df, rule)
    cols = ["race_id", "date", "venue", "race_no", "race_name", "horse_no", "horse_name", "p_is_win", "odds_win",
            "期待値", "ケリー", "finish_pos", "win_payout"]
    if b.empty:
        return pd.DataFrame(columns=cols + ["金額", "払戻"])
    b = b[cols]
    if mode == "day":
        parts = []
        for _, g in b.groupby("date"):
            x = g.rename(columns={"horse_no": "馬番"}).assign(発走=g["race_id"], レース=g["race_id"])
            a = allocate_day(x, budget, rule)
            parts.append(a.rename(columns={"馬番": "horse_no"}).drop(columns=["発走", "レース"]))
        b = pd.concat(parts, ignore_index=True) if parts else b.iloc[0:0].assign(金額=0)
    else:
        b = b.assign(金額=int(stake))
    b["払戻"] = b["win_payout"] * b["金額"] / 100
    return b.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


def summary(races: pd.DataFrame, bets: pd.DataFrame) -> dict:
    stake, back = float(bets["金額"].sum()), float(bets["払戻"].sum())
    done = races[races["本命の着順"].notna()]
    return {
        "レース数": len(races),
        "本命の勝率": float((done["本命の着順"] == 1).mean()) if len(done) else np.nan,
        "本命の複勝率": float((done["本命の着順"] <= 3).mean()) if len(done) else np.nan,
        "1番人気の勝率": float((done["1番人気の着順"] == 1).mean()) if len(done) else np.nan,
        "購入点数": len(bets), "的中": int((bets["払戻"] > 0).sum()),
        "購入額": stake, "払戻": back, "収支": back - stake,
        "回収率": back / stake if stake else np.nan,
    }


def monthly(bets: pd.DataFrame) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame(columns=["月", "点数", "的中", "購入額", "払戻", "収支", "回収率", "累計収支"])
    m = bets.assign(月=pd.to_datetime(bets["date"]).dt.strftime("%Y-%m")).groupby("月").agg(
        点数=("金額", "size"), 的中=("払戻", lambda s: int((s > 0).sum())), 購入額=("金額", "sum"),
        払戻=("払戻", "sum")).reset_index()
    m["収支"] = m["払戻"] - m["購入額"]
    m["回収率"] = m["払戻"] / m["購入額"]
    m["累計収支"] = m["収支"].cumsum()
    return m
