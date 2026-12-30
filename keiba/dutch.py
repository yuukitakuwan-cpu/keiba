"""「どれが来ても損しない」買い方（ダッチング）：選んだ馬のどれが当たっても払戻がほぼ同じになるように資金を分ける。

考え方：払戻をそろえるには、各馬の金額をオッズに反比例させる（金額 ∝ 1/オッズ）。
  合成オッズ = 1 / Σ(1/オッズ)。選んだ馬のどれかが当たったときの払戻 ≒ 資金 × 合成オッズ。
  合成オッズが 1 を超えるときだけ「どれが来ても損しない」が成り立つ（1 以下なら、どう分けても少し損する）。
注意：選んだ馬が1頭も来なければ資金は全部なくなる。複勝はオッズの下限で計算する（実際の払戻はそれ以上）。
"""
from __future__ import annotations

import math

import pandas as pd


def synthetic_odds(odds: list[float]) -> float:
    """合成オッズ（選んだ馬のどれかが当たったときの、資金に対する払戻の倍率）。"""
    s = sum(1 / o for o in odds if o and o > 0)
    return 1 / s if s else 0.0


def dutch(odds: dict[str, float], budget: int, unit: int = 100) -> pd.DataFrame:
    """{名前: オッズ} と資金 → 各馬の金額（unit 円単位）と、当たったときの払戻・収支。

    払戻の目標 T を二分探索し、「各馬の金額 = ceil(T / オッズ)」の合計が資金以内になる最大の T を使う。
    （100円単位に丸めても、どれが当たっても払戻が T 以上になる）
    """
    items = [(k, float(o)) for k, o in odds.items() if o and float(o) > 1.0]
    cols = ["馬", "オッズ", "金額", "当たったときの払戻", "収支"]
    if not items or budget < unit * len(items):
        return pd.DataFrame(columns=cols)

    def stakes(t: float) -> list[int]:
        return [max(unit, math.ceil(t / o / unit) * unit) for _, o in items]

    lo, hi = 0.0, budget * max(o for _, o in items)
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(stakes(mid)) <= budget:
            lo = mid
        else:
            hi = mid
    st = stakes(lo)
    total = sum(st)
    rows = [{"馬": k, "オッズ": o, "金額": a, "当たったときの払戻": int(a * o), "収支": int(a * o) - total}
            for (k, o), a in zip(items, st)]
    return pd.DataFrame(rows, columns=cols)


def summary(plan: pd.DataFrame, probs: dict[str, float] | None = None) -> dict:
    """合計金額・最低の払戻・損しないか・（モデルの確率があれば）どれかが当たる確率と期待値。"""
    if plan.empty:
        return {"合計": 0, "最低払戻": 0, "最低収支": 0, "損しない": False, "合成オッズ": 0.0}
    total = int(plan["金額"].sum())
    low = int(plan["当たったときの払戻"].min())
    out = {"合計": total, "最低払戻": low, "最低収支": low - total, "損しない": low >= total,
           "合成オッズ": synthetic_odds(plan["オッズ"].tolist())}
    if probs:
        p = sum(probs.get(k, 0.0) for k in plan["馬"])
        back = sum(probs.get(k, 0.0) * v for k, v in zip(plan["馬"], plan["当たったときの払戻"]))
        out.update({"当たる確率": p, "期待払戻": back, "期待値": back / total if total else 0.0})
    return out


def drop_to_profit(odds: dict[str, float]) -> list[str]:
    """合成オッズが1以下のとき、損しない組み合わせにするために外す候補（オッズの低い馬から順に）。"""
    keep = dict(odds)
    out = []
    while len(keep) > 1 and synthetic_odds(list(keep.values())) <= 1.0:
        k = min(keep, key=keep.get)
        out.append(k)
        keep.pop(k)
    return out


# ------------------------------------------------------------------ 券種ごとの組み合わせ
TYPE_CODE = {"単勝": 1, "複勝": 2, "馬連": 4, "ワイド": 5, "馬単": 6, "三連複": 7, "三連単": 8}
# 同じレースで2つ以上が同時に当たらない券種（当たる確率を足し算できる）
EXCLUSIVE = {"単勝", "馬連", "馬単", "三連複", "三連単"}
ORDERED = {"馬単", "三連単"}


def make_combos(bet_type: str, honmei: int, others: list[int], mode: str = "box") -> list[str]:
    """選んだ馬から買い目を作る。mode：box（選んだ馬の全組み合わせ）/ axis（本命を軸に流す。馬単・三連単は本命1着固定）。

    返り値は '4' / '4-15' / '4-15-7' の形（馬連・ワイド・三連複は小さい順、馬単・三連単は着順どおり）。
    """
    import itertools
    picks = [honmei] + [x for x in others if x != honmei]
    if bet_type in ("単勝", "複勝"):
        return [str(x) for x in picks]
    k = 2 if bet_type in ("馬連", "ワイド", "馬単") else 3
    if len(picks) < k:
        return []
    if mode == "axis":
        rest = picks[1:]
        if bet_type in ORDERED:
            return ["-".join(map(str, (honmei,) + c)) for c in itertools.permutations(rest, k - 1)]
        return ["-".join(map(str, sorted((honmei,) + c))) for c in itertools.combinations(rest, k - 1)]
    if bet_type in ORDERED:
        return ["-".join(map(str, c)) for c in itertools.permutations(picks, k)]
    return ["-".join(map(str, sorted(c))) for c in itertools.combinations(picks, k)]


def combo_prob(p_win: dict[int, float], bet_type: str, combo: str) -> float:
    """モデルの勝率から、その買い目が当たる確率（Harville の式）。複勝・ワイドは3着以内に入る確率。"""
    import itertools
    tot = sum(p_win.values()) or 1.0
    p = {k: v / tot for k, v in p_win.items()}
    xs = [int(x) for x in combo.split("-")]

    def order(seq):
        out, left = 1.0, 1.0
        for x in seq:
            px = p.get(x, 0.0)
            if left <= 1e-9:
                return 0.0
            out *= px / left
            left -= px
        return out

    if bet_type == "単勝":
        return p.get(xs[0], 0.0)
    if bet_type in ("馬単", "三連単"):
        return order(xs)
    if bet_type == "馬連":
        return order(xs) + order(xs[::-1])
    if bet_type == "三連複":
        return sum(order(q) for q in itertools.permutations(xs))
    # 複勝・ワイド：その馬（2頭）が3着以内に入る確率
    others = [h for h in p if h not in xs]
    total = 0.0
    for q in itertools.permutations(list(p), 3):
        if all(x in q for x in xs):
            total += order(q)
    return total if others or len(p) >= 3 else 0.0
