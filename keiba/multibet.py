"""複数の券種の買い方：単勝で期待値の高い馬（軸）から、複勝・ワイド・三連複に広げる。

組み合わせの確率は、オッズ入りモデルの勝率から Harville の式で出す。相手は人気上位の馬に限る
（市場の評価が確かな馬を相手にして、軸の「市場とのずれ」だけを取る）。

ルールは 2019〜2024年の walk-forward 予測で選び、2025年で確かめた（data/backtest/multi_exp.py）：
  券種    2019〜2024年   2025年
  単勝      111%          99%
  複勝      112%         111%
  ワイド    109%         118%
  三連複    109%         122%
  4つ合計   110%         116%
どの券種も年によって 70〜140% とぶれる。判断に確定オッズを使った結果なので、実際はもう少し下がる可能性がある。
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .betting import harville_tables, kelly_fraction

COMBO_TYPES = ("複勝", "ワイド", "三連複")

# 券種ごとのルール：軸の単勝期待値の下限、相手の数（人気上位）、その券種の期待値の下限
RULES = {
    "単勝": {"axis_ev": 1.2, "mates": 0, "min_ev": 1.2,
             "説明": "軸の単勝（期待値1.2以上・20倍以下・勝率5%以上）"},
    "複勝": {"axis_ev": 1.0, "mates": 0, "min_ev": 1.0,
             "説明": "軸（単勝期待値1.0以上）の複勝で、複勝の期待値が1.0以上"},
    "ワイド": {"axis_ev": 1.2, "mates": 3, "min_ev": 1.2,
               "説明": "軸（単勝期待値1.2以上）と人気上位3頭のワイドで、期待値1.2以上"},
    "三連複": {"axis_ev": 1.1, "mates": 2, "min_ev": 1.0,
               "説明": "軸（単勝期待値1.1以上）と人気上位2頭の三連複1点で、期待値1.0以上"},
}
BET_TYPES = tuple(RULES)
MAX_ODDS, MIN_PROB = 20.0, 0.05


def race_bets(g: pd.DataFrame, odds: dict, rules: dict = RULES) -> list[dict]:
    """1レース分（horse_no, p_is_win, p_is_top3, odds_win, popularity）→ 買い目の一覧（1点100円の前提）。

    odds：{(券種, 組み合わせ): 確定オッズ}（複勝・ワイドは下限）
    """
    g = g[g["odds_win"] > 0]
    if g.empty:
        return []
    ev_w = g["p_is_win"] * g["odds_win"]
    low = min(r["axis_ev"] for r in rules.values())
    axes = g[(ev_w >= low) & (g["odds_win"] <= MAX_ODDS) & (g["p_is_win"] >= MIN_PROB)]
    if axes.empty:
        return []
    pw = dict(zip(g["horse_no"].astype(int), g["p_is_win"]))
    t = harville_tables(pw)
    top3 = dict(zip(g["horse_no"].astype(int), g["p_is_top3"]))
    pop = g.sort_values("popularity")["horse_no"].astype(int).tolist()
    out = []
    for _, a in axes.iterrows():
        x, aev = int(a["horse_no"]), float(a["p_is_win"] * a["odds_win"])
        cands = []
        if "単勝" in rules:
            cands.append(("単勝", str(x), float(a["p_is_win"]), float(a["odds_win"])))
        if "複勝" in rules and ("複勝", str(x)) in odds:
            cands.append(("複勝", str(x), 0.5 * float(top3[x]) + 0.5 * t["複勝(H)"][str(x)], odds[("複勝", str(x))]))
        others = [h for h in pop if h != x]
        if "ワイド" in rules:
            for m in others[:rules["ワイド"]["mates"]]:
                c = "-".join(map(str, sorted((x, m))))
                if ("ワイド", c) in odds:
                    cands.append(("ワイド", c, t["ワイド"].get(c, 0.0), odds[("ワイド", c)]))
        if "三連複" in rules:
            for m1, m2 in itertools.combinations(others[:rules["三連複"]["mates"]], 2):
                c = "-".join(map(str, sorted((x, m1, m2))))
                if ("三連複", c) in odds:
                    cands.append(("三連複", c, t["三連複"].get(c, 0.0), odds[("三連複", c)]))
        for bt, combo, p, o in cands:
            r = rules[bt]
            if aev >= r["axis_ev"] and p * o >= r["min_ev"]:
                out.append({"券種": bt, "買い目": combo, "軸": x, "確率": p, "オッズ": o, "期待値": p * o,
                            "ケリー": kelly_fraction(p, o)})
    # 同じ買い目が2頭の軸から出たときは1点にまとめる
    seen, uniq = set(), []
    for b in sorted(out, key=lambda b: -b["期待値"]):
        if (b["券種"], b["買い目"]) not in seen:
            seen.add((b["券種"], b["買い目"]))
            uniq.append(b)
    return uniq


def year_bets(df: pd.DataFrame, odds: pd.DataFrame, pays: pd.DataFrame, rules: dict = RULES,
              reserve: bool = False) -> pd.DataFrame:
    """その年の予想（1頭1行）と確定オッズ・払戻 → 買い目（1点100円）と払戻。reserve=True なら準候補の元（複勝）。"""
    ob = {k: {(b, c): float(v) for b, c, v in zip(x["bet_type"], x["combination"], x["odds"]) if pd.notna(v)}
          for k, x in odds.groupby("race_id")} if len(odds) else {}
    pb = {k: {(b, c): float(v) for b, c, v in zip(x["bet_type"], x["combination"], x["payout"])}
          for k, x in pays.groupby("race_id")} if len(pays) else {}
    rows = []
    for rid, g in df[df["p_is_win"].notna()].groupby("race_id", sort=False):
        need_combo = any(bt in rules for bt in COMBO_TYPES)
        if rid not in pb or (need_combo and rid not in ob):
            continue
        found = race_bets(g, ob.get(rid, {}), rules)
        if reserve:
            found = [{**b, "区分": "準候補"} for b in reserve_bets(g, ob.get(rid, {}))]
        for b in found:
            rows.append({"race_id": rid, "date": g["date"].iloc[0], **b,
                         "払戻倍率": pb[rid].get((b["券種"], b["買い目"]), 0.0) / 100})
    cols = ["race_id", "date", "券種", "買い目", "軸", "確率", "オッズ", "期待値", "ケリー", "払戻倍率"]
    return pd.DataFrame(rows, columns=cols + (["区分"] if reserve else []))


def stake(bets: pd.DataFrame, mode: str = "flat", unit: int = 100, budget: float = 10000,
          cap: float = 0.3) -> pd.DataFrame:
    """金額を決めて払戻を出す。flat：1点 unit 円。day：1日の予算をケリーの割合で配る（1点は予算の cap まで）。"""
    b = bets.copy()
    if b.empty:
        return b.assign(金額=pd.Series(dtype=int), 払戻=pd.Series(dtype=float))
    if mode == "day":
        amt = pd.Series(0, index=b.index, dtype=int)
        main = b[b["区分"] != "準候補"] if "区分" in b else b
        for _, g in main.groupby("date"):
            g = g.sort_values("期待値", ascending=False)
            while True:
                w = g["ケリー"].clip(lower=1e-9).to_numpy()
                raw = np.minimum(w / w.sum() * budget, budget * cap)
                a = np.maximum(unit, np.floor(raw / unit) * unit).astype(int)
                if a.sum() <= budget or len(g) == 1:
                    break
                g = g.iloc[:-1]
            amt[g.index] = np.minimum(a, int(budget // unit * unit))
        if "区分" in b:  # 準候補は最低額（予算の残りがあるときだけ）
            for _, g in b[b["区分"] == "準候補"].groupby("date"):
                left = budget - amt[b["date"] == g["date"].iloc[0]].sum()
                k = int(max(0, left) // unit)
                amt[g.index[:k]] = unit
        b["金額"] = amt
        b = b[b["金額"] > 0]
    else:
        b["金額"] = int(unit)
    b["払戻"] = b["払戻倍率"] * b["金額"]
    return b.reset_index(drop=True)


def by_type(bets: pd.DataFrame) -> pd.DataFrame:
    """券種ごとの点数・的中・購入額・払戻・収支・回収率（最後に合計）。"""
    cols = ["券種", "点数", "的中", "購入額", "払戻", "収支", "回収率"]
    if bets.empty:
        return pd.DataFrame(columns=cols)
    g = bets.groupby("券種", sort=False).agg(点数=("金額", "size"), 的中=("払戻", lambda s: int((s > 0).sum())),
                                            購入額=("金額", "sum"), 払戻=("払戻", "sum"))
    g = g.reindex([t for t in BET_TYPES if t in g.index])
    g.loc["合計"] = g.sum()
    g["収支"] = g["払戻"] - g["購入額"]
    g["回収率"] = g["払戻"] / g["購入額"]
    return g.reset_index().rename(columns={"index": "券種"})[cols]


# ------------------------------------------------------------------ 準候補（1日の最低点数を満たすための補充）
# 買い候補が1日 min_per_day 点に届かない日は、その日の「複勝の期待値が一番高い馬」から補う（1レース1点・最低額）。
# 2019〜2024年で補充した分だけの回収率は約95%、2025年は約98%（利益は見込めないが、損は小さい）。
# 単勝・ワイド・三連複で補うと 16〜70% と大きく下がったため、複勝だけにしている。
RESERVE = {"axis_ev": 0.85, "券種": "複勝"}


def reserve_bets(g: pd.DataFrame, odds: dict) -> list[dict]:
    """準候補の元：単勝期待値 0.85 以上（20倍以下・勝率5%以上）の馬の複勝。期待値の下限は付けない。"""
    g = g[g["odds_win"] > 0]
    if g.empty:
        return []
    ev_w = g["p_is_win"] * g["odds_win"]
    c = g[(ev_w >= RESERVE["axis_ev"]) & (g["odds_win"] <= MAX_ODDS) & (g["p_is_win"] >= MIN_PROB)]
    if c.empty:
        return []
    t = harville_tables(dict(zip(g["horse_no"].astype(int), g["p_is_win"])))
    out = []
    for _, a in c.iterrows():
        x = int(a["horse_no"])
        o = odds.get(("複勝", str(x)))
        if not o:
            continue
        p = 0.5 * float(a["p_is_top3"]) + 0.5 * t["複勝(H)"][str(x)]
        out.append({"券種": "複勝", "買い目": str(x), "軸": x, "確率": p, "オッズ": float(o), "期待値": p * o,
                    "ケリー": kelly_fraction(p, float(o))})
    return out


def topup(bets: pd.DataFrame, reserves: pd.DataFrame, n: int, day_col: str = "date",
          race_col: str = "race_id") -> pd.DataFrame:
    """1日の買い候補が n 点に届かない日に、準候補（複勝の期待値が高い順・1レース1点）を足す。区分列を付けて返す。"""
    b = bets.assign(区分="買い候補")
    if n <= 0 or reserves is None or reserves.empty:
        return b
    have = set(zip(b[race_col], b["券種"], b["買い目"])) if len(b) else set()
    r = reserves[[(x, y, z) not in have for x, y, z in zip(reserves[race_col], reserves["券種"], reserves["買い目"])]]
    cnt = b.groupby(day_col).size() if len(b) else pd.Series(dtype=int)
    add = []
    for d, g in r.sort_values("期待値", ascending=False).groupby(day_col, sort=False):
        need = n - int(cnt.get(d, 0))
        if need > 0:
            add.append(g.drop_duplicates(race_col).head(need).assign(区分="準候補"))
    return pd.concat([b] + add, ignore_index=True) if add else b
