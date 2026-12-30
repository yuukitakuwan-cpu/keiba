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

from .betting import kelly_fraction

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


class _Harville:
    """必要な組み合わせだけを Harville の式で計算する（全部の並びを作る harville_tables と同じ値で、ずっと速い）。"""

    def __init__(self, p_win: dict[int, float]):
        nos = sorted(p_win)
        p = np.array([max(float(p_win[n]), 1e-9) for n in nos])
        p = p / p.sum()
        self.p = dict(zip(nos, p))
        self.nos = nos

    def order(self, seq) -> float:
        out, left = 1.0, 1.0
        for x in seq:
            px = self.p[x]
            if left <= 1e-12:
                return 0.0
            out *= px / left
            left -= px
        return out

    def place(self, x: int) -> float:
        """3着以内に入る確率。"""
        others = [h for h in self.nos if h != x]
        tot = self.p[x]
        for j in others:
            tot += self.order((j, x))
            for k in others:
                if k != j:
                    tot += self.order((j, k, x))
        return tot

    def wide(self, x: int, y: int) -> float:
        """2頭とも3着以内に入る確率。"""
        tot = 0.0
        for k in self.nos:
            if k in (x, y):
                continue
            for q in itertools.permutations((x, y, k)):
                tot += self.order(q)
        return tot

    def trio(self, x: int, y: int, z: int) -> float:
        return sum(self.order(q) for q in itertools.permutations((x, y, z)))


def _race_lists(g) -> dict:
    """1レース分を素のリストにする（pandas を1頭ずつ触ると遅いため）。"""
    if isinstance(g, dict):
        return g
    return {"no": g["horse_no"].astype(int).tolist(), "pw": g["p_is_win"].astype(float).tolist(),
            "pt": g["p_is_top3"].astype(float).tolist(), "ow": g["odds_win"].astype(float).tolist(),
            "pop": g["popularity"].astype(float).tolist()}


def race_bets(g, odds: dict, rules: dict = RULES) -> list[dict]:
    """1レース分（horse_no, p_is_win, p_is_top3, odds_win, popularity の DataFrame か、_race_lists の形）
    → 買い目の一覧（1点100円の前提）。odds：{(券種, 組み合わせ): 確定オッズ}（複勝・ワイドは下限）
    """
    L = _race_lists(g)
    rows = [(n, w, t, o, q) for n, w, t, o, q in zip(L["no"], L["pw"], L["pt"], L["ow"], L["pop"])
            if o == o and o > 0 and w == w]
    if not rows:
        return []
    low = min(r["axis_ev"] for r in rules.values())
    axes = [(n, w, o) for n, w, t, o, q in rows if w * o >= low and o <= MAX_ODDS and w >= MIN_PROB]
    if not axes:
        return []
    hv = _Harville({n: w for n, w, t, o, q in rows})
    top3 = {n: t for n, w, t, o, q in rows}
    pop = [n for n, w, t, o, q in sorted(rows, key=lambda r: (r[4] != r[4], r[4]))]
    out = []
    for x, pwx, owx in axes:
        aev = pwx * owx
        cands = []
        if "単勝" in rules:
            cands.append(("単勝", str(x), pwx, owx))
        if "複勝" in rules and ("複勝", str(x)) in odds:
            cands.append(("複勝", str(x), 0.5 * top3[x] + 0.5 * hv.place(x), odds[("複勝", str(x))]))
        others = [h for h in pop if h != x]
        if "ワイド" in rules:
            for m in others[:rules["ワイド"]["mates"]]:
                c = "-".join(map(str, sorted((x, m))))
                if ("ワイド", c) in odds:
                    cands.append(("ワイド", c, hv.wide(x, m), odds[("ワイド", c)]))
        if "三連複" in rules:
            for m1, m2 in itertools.combinations(others[:rules["三連複"]["mates"]], 2):
                c = "-".join(map(str, sorted((x, m1, m2))))
                if ("三連複", c) in odds:
                    cands.append(("三連複", c, hv.trio(x, m1, m2), odds[("三連複", c)]))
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


def _by_race(df: pd.DataFrame, cols: list[str]) -> dict:
    """race_id ごとに、列を素のリストにまとめた辞書（groupby より速い）。"""
    d = df.sort_values("race_id", kind="stable")
    rid = d["race_id"].astype(str).to_numpy()
    if not len(rid):
        return {}
    cut = np.flatnonzero(rid[1:] != rid[:-1]) + 1
    starts, ends = np.r_[0, cut], np.r_[cut, len(rid)]
    arrs = {c: d[c].to_numpy(dtype=object).tolist() for c in cols}
    return {rid[a]: {c: arrs[c][a:b] for c in cols} for a, b in zip(starts, ends)}


def year_bets(df: pd.DataFrame, odds: pd.DataFrame, pays: pd.DataFrame, rules: dict = RULES,
              reserve: bool | str = False) -> pd.DataFrame:
    """その年の予想（1頭1行）と確定オッズ・払戻 → 買い目（1点100円）と払戻。reserve=True なら準候補の元。"""
    ob = {k: {(b, c): float(v) for b, c, v in zip(x["bet_type"], x["combination"], x["odds"]) if v is not None
              and v == v} for k, x in _by_race(odds, ["bet_type", "combination", "odds"]).items()}
    pb = {k: {(b, c): float(v) for b, c, v in zip(x["bet_type"], x["combination"], x["payout"])}
          for k, x in _by_race(pays, ["bet_type", "combination", "payout"]).items()}
    d = df[df["p_is_win"].notna()]
    races = _by_race(d, ["horse_no", "p_is_win", "p_is_top3", "odds_win", "popularity", "date"])
    rt = (reserve if isinstance(reserve, str) else RESERVE["券種"]) if reserve else None
    need_combo = any(bt in rules for bt in COMBO_TYPES)
    rows = []
    for rid, x in races.items():
        if rid not in pb or (need_combo and rid not in ob):
            continue
        L = {"no": [int(v) for v in x["horse_no"]], "pw": [float(v) for v in x["p_is_win"]],
             "pt": [float(v) for v in x["p_is_top3"]],
             "ow": [float(v) if v is not None else float("nan") for v in x["odds_win"]],
             "pop": [float(v) if v is not None else float("nan") for v in x["popularity"]]}
        if rt:
            found = [{**b, "区分": "準候補"} for b in reserve_bets(L, ob.get(rid, {}), rt)]
        else:
            found = race_bets(L, ob.get(rid, {}), rules)
        for b in found:
            rows.append({"race_id": rid, "date": x["date"][0], **b,
                         "払戻倍率": pb[rid].get((b["券種"], b["買い目"]), 0.0) / 100})
    cols = ["race_id", "date", "券種", "買い目", "軸", "確率", "オッズ", "期待値", "ケリー", "払戻倍率"]
    out = pd.DataFrame(rows, columns=cols + (["区分"] if reserve else []))
    if len(out):
        out["date"] = pd.to_datetime(out["date"])
    return out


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
# 買い候補が1日 min_per_day 点に届かない日は、その日の「準候補の券種で期待値が一番高い買い目」から補う
# （1レース1点・最低額）。軸は単勝期待値 0.85 以上の馬、相手は人気上位（ワイド3頭・三連複2頭）。
# 補った分だけの回収率（1日3点まで補う、2019〜2026年の8年・各約260点）：
#   ワイド 約116%（100%超えは8年中3年。2023・2025年の当たりが大きく、ほかの年は0〜63%）
#   複勝 約92%（100%超えは2年。ぶれは小さい）、三連複 約46%、単勝 約43%
RESERVE = {"axis_ev": 0.85, "券種": "ワイド"}
RESERVE_TYPES = ("ワイド", "複勝", "三連複", "単勝")


def reserve_bets(g, odds: dict, bet_type: str = "複勝") -> list[dict]:
    """準候補の元：単勝期待値 0.85 以上（20倍以下・勝率5%以上）の馬を軸にした bet_type の買い目。期待値の下限は付けない。"""
    if bet_type not in RULES:
        return []
    loose = {bet_type: {**RULES[bet_type], "axis_ev": RESERVE["axis_ev"], "min_ev": 0.0}}
    return race_bets(g, odds, loose)


def topup(bets: pd.DataFrame, reserves: pd.DataFrame, n: int, day_col: str = "date",
          race_col: str = "race_id") -> pd.DataFrame:
    """1日の買い候補が n 点に届かない日に、準候補（期待値が高い順・1レース1点）を足す。区分列を付けて返す。"""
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
