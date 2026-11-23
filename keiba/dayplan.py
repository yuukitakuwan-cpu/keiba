"""1日分の買い方：その日の全レースの予想から、買い候補・注目（オッズ次第）・見送りを分け、
1日の予算を買い候補に配分する。

配分の決め方（過去 2011〜2026 の walk-forward 予測で比べた結果）：
  - 1/4 ケリーをそのまま使うと、ほとんどが最低額（100円）になり予算をほぼ使わない
  - ケリーの割合で予算を配り、1点の上限を予算の 30% にすると、回収率は均等買いとほぼ同じ（約117%）で、
    1日の利益は大きくなる。1日に1点しか無い日は予算の 30% だけ使い、残りは使わない。
  ※ 判断には確定オッズを使った結果なので、実際（締切前のオッズ）はもう少し悪くなる可能性がある。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

BUY_COLUMNS = ["race_id", "発走", "レース", "馬番", "馬名", "勝率", "オッズ", "期待値", "ケリー"]


def day_rule(cfg: dict) -> dict:
    """買う条件（betting.market_win）と配分の決め（betting.day_plan）。"""
    b = cfg.get("betting", {}) or {}
    mw, dp = b.get("market_win", {}) or {}, b.get("day_plan", {}) or {}
    return {"min_ev": float(mw.get("min_ev", 1.2)), "max_odds": float(mw.get("max_odds", 20)),
            "min_prob": float(mw.get("min_prob", 0.05)),
            "cap": float(dp.get("max_share_per_bet", 0.3)), "unit": int(dp.get("unit", 100)),
            "watch_ev": float(dp.get("watch_min_ev", 0.9))}


def _label(race: dict) -> str:
    return f'{race.get("venue") or ""}{race.get("race_no") or ""}R'


def split_day(races: list[dict], rule: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """予想の一覧（to_summary の list）→（買い候補, 注目, 見送り）。

    - 買い候補：勝率 ≥ min_prob・オッズ ≤ max_odds・期待値 ≥ min_ev
    - 注目：勝率と上限オッズの条件は満たすが期待値が足りない馬。「何倍以上になれば買い」を出す
    - 見送り：買い候補の無いレース（理由つき）
    """
    buys, watch, skips = [], [], []
    for r in races:
        race = r.get("race") or {}
        base = {"race_id": race.get("race_id"), "発走": race.get("start_time") or "", "レース": _label(race)}
        horses = pd.DataFrame(r.get("horses") or [])
        usable = r.get("basis") == "market" and not horses.empty and "買い目用勝率" in horses
        if usable:
            h = horses.dropna(subset=["買い目用勝率", "単勝オッズ"])
            p, o = h["買い目用勝率"].astype(float), h["単勝オッズ"].astype(float)
            ev = p * o
            ok = (p >= rule["min_prob"]) & (o <= rule["max_odds"])
            for i in h.index[ok & (ev >= rule["min_ev"])]:
                buys.append({**base, "馬番": int(h.at[i, "馬番"]), "馬名": h.at[i, "馬名"], "勝率": float(p[i]),
                             "オッズ": float(o[i]), "期待値": float(ev[i]),
                             "ケリー": max(0.0, (p[i] * o[i] - 1) / (o[i] - 1)) if o[i] > 1 else 0.0})
            for i in h.index[ok & (ev < rule["min_ev"]) & (ev >= rule["watch_ev"])]:
                need = rule["min_ev"] / float(p[i])
                if need <= rule["max_odds"]:
                    watch.append({**base, "馬番": int(h.at[i, "馬番"]), "馬名": h.at[i, "馬名"], "勝率": float(p[i]),
                                  "今のオッズ": float(o[i]), "買いになるオッズ": math.ceil(need * 10) / 10,
                                  "期待値": float(ev[i])})
        if not any(b["race_id"] == base["race_id"] for b in buys):
            if not usable:
                reason = r.get("reason") or "オッズ入りモデルが使えないため判断できません"
                notes = r.get("notes") or []
                if notes:
                    reason = notes[0]
            else:
                e = ev[ok]
                reason = (f"期待値 {rule['min_ev']} 以上の馬がいない（条件内の最高 {e.max():.2f}）" if len(e) else
                          "勝率・オッズの条件を満たす馬がいない")
                if (ev[~ok] >= rule["min_ev"]).any():
                    reason += f"。期待値は高いがオッズ {rule['max_odds']:g} 倍超などで外した馬あり"
            skips.append({**base, "レース名": race.get("race_name") or "", "理由": reason})
    cols_w = ["race_id", "発走", "レース", "馬番", "馬名", "勝率", "今のオッズ", "買いになるオッズ", "期待値"]
    return (pd.DataFrame(buys, columns=BUY_COLUMNS).sort_values(["発走", "レース"]).reset_index(drop=True),
            pd.DataFrame(watch, columns=cols_w).sort_values(["発走", "レース"]).reset_index(drop=True),
            pd.DataFrame(skips, columns=["race_id", "発走", "レース", "レース名", "理由"])
            .sort_values(["発走", "レース"]).reset_index(drop=True))


def allocate_day(buys: pd.DataFrame, budget: float, rule: dict) -> pd.DataFrame:
    """1日の予算を買い候補に配る。ケリーの割合で配り、1点は予算の cap まで、unit 円単位（最低 unit 円）。

    最低額を足すと予算を超えるときは、期待値の低い買い目から外す。
    """
    unit = rule["unit"]
    if buys.empty or budget < unit:
        return buys.iloc[0:0].assign(金額=pd.Series(dtype=int))
    b = buys.copy()
    b = b.sort_values("期待値", ascending=False).reset_index(drop=True)
    while True:
        w = b["ケリー"].clip(lower=1e-9).to_numpy()
        raw = np.minimum(w / w.sum() * budget, budget * rule["cap"])
        amt = np.maximum(unit, np.floor(raw / unit) * unit).astype(int)
        if amt.sum() <= budget or len(b) == 1:
            break
        b = b.iloc[:-1]
    b["金額"] = np.minimum(amt, int(budget // unit * unit))
    return b.sort_values(["発走", "レース", "馬番"]).reset_index(drop=True)


def settle(plan: pd.DataFrame, results: dict) -> pd.DataFrame:
    """結果が出たレースの払戻を付ける。results = {race_id: {"pos": {馬番: 着順}, "pay": DataFrame}}"""
    p = plan.copy()
    back, state = [], []
    for _, x in p.iterrows():
        res = results.get(x["race_id"])
        if res is None:
            back.append(np.nan)
            state.append("結果待ち")
            continue
        pay = res["pay"]
        hit = pay[(pay["bet_type"] == "単勝") & (pay["combination"].astype(str) == str(int(x["馬番"])))]
        got = float(hit["payout"].iloc[0]) * x["金額"] / 100 if len(hit) else 0.0
        back.append(got)
        state.append("的中" if got > 0 else "ハズレ")
    p["払戻"] = back
    p["結果"] = state
    return p
