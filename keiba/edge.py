"""エッジ探索の実験台：特徴量を1つずつ「市場オッズ＋既存モデル」に足して、効くかどうかを確かめる。

ルール
- 2025-01-01 以降は最終検証用に封印。開発中は学習にも検証にも使わない（load_dev_frame で切り落とす）
- 学習 2008〜2020 / 早期終了 2021 / 検証 2022〜2024
- 基準は「既存の特徴量 ＋ 単勝オッズの特徴量」で学習した勝率モデル（本番の買い目用と同じ形）
- 検証期間の勝ち馬 LogLoss が基準より下がり、その改善が偶然のぶれ（95%範囲）を超えたときだけ「採用」
- 学習は乱数の種を3つ変えて平均する
- 結果はすべて experiments.csv に追記（日時・内容・LogLoss・回収率・購入数・採否）
"""
from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from .config import load_config, resolve_path
from .extra_features import add_training_features, load_trainings
from .features import load_base
from .model import (FEATURES, MARKET_FEATURES, _lgb_params, _to_matrix, add_market_features, build_features,
                    market_probs, market_win_rule)

log = logging.getLogger(__name__)

SEAL_DATE = "2025-01-01"
TRAIN_FROM, ES_FROM, VALID_FROM = "2008-01-01", "2021-01-01", "2022-01-01"
LOG_COLUMNS = ["日時", "実験", "内容", "追加した特徴量", "検証期間", "LogLoss", "基準LogLoss", "改善幅",
               "改善幅95%範囲", "市場LogLoss", "回収率", "購入数", "基準回収率", "基準購入数", "採否", "メモ"]


def log_path(cfg: dict) -> Path:
    return resolve_path(cfg, (cfg.get("edge", {}) or {}).get("log", "experiments.csv"))


def load_dev_frame(engine, cfg: dict, cache: Path | None = None) -> pd.DataFrame:
    """開発用の特徴量（2025年以降を除く）。特徴量の履歴は2004年から（メモリ節約）。"""
    if cache and cache.exists():
        feat = pd.read_pickle(cache)
    else:
        base = load_base(engine, start="2004-01-01", end="2024-12-31", with_payouts=False)
        base = base[base["surface"] != "障害"].reset_index(drop=True)
        feat = build_features(base)
        del base
        feat = add_training_features(feat, load_trainings(engine))
        if cache:
            feat.to_pickle(cache)
    feat = feat[feat["date"] < pd.Timestamp(SEAL_DATE)]
    assert feat["date"].max() < pd.Timestamp(SEAL_DATE), "封印期間のデータが混ざっています"
    return feat


SEEDS = (42, 7, 123)


def _fit_eval(feat: pd.DataFrame, cols: list[str], cfg: dict, seeds=SEEDS) -> dict:
    """学習→検証。乱数の種を変えて数回学習し、予測を平均する（学習のたまたまのぶれを減らす）。"""
    d = add_market_features(feat[feat["_obs"] == 1])
    d = d[d["mkt_p"].notna() & (d["date"] >= pd.Timestamp(TRAIN_FROM))]
    tr = d[d["date"] < pd.Timestamp(ES_FROM)]
    es = d[(d["date"] >= pd.Timestamp(ES_FROM)) & (d["date"] < pd.Timestamp(VALID_FROM))]
    va = d[d["date"] >= pd.Timestamp(VALID_FROM)].copy()
    assert va["date"].max() < pd.Timestamp(SEAL_DATE)
    X, cats = _to_matrix(tr, features=cols)
    Xe, _ = _to_matrix(es, cats, features=cols)
    Xv, _ = _to_matrix(va, cats, features=cols)
    ps, trees, imp = [], [], 0
    for seed in seeds:
        params = _lgb_params(cfg)
        params.update(n_estimators=2000, random_state=seed)
        m = lgb.LGBMClassifier(**params)
        m.fit(X, tr["is_win"], eval_set=[(Xe, es["is_win"])], callbacks=[lgb.early_stopping(100, verbose=False)])
        p = pd.Series(m.predict_proba(Xv)[:, 1], index=va.index)
        ps.append(p / p.groupby(va["race_id"]).transform("sum"))
        trees.append(int(m.best_iteration_ or 0))
        imp = imp + pd.Series(m.booster_.feature_importance("gain"), index=cols)
    va["p"] = sum(ps) / len(ps)
    rule = market_win_rule(cfg)
    ev = va["p"] * va["odds_win"]
    b = va[(ev >= rule["min_ev"]) & (va["odds_win"] <= rule["max_odds"]) & (va["p"] >= rule["min_prob"])]
    pc = va["p"].clip(1e-6, 1 - 1e-6)
    return {
        "logloss": float(log_loss(va["is_win"], pc, labels=[0, 1])),
        "market_logloss": float(log_loss(va["is_win"], market_probs(va).clip(1e-6, 1 - 1e-6), labels=[0, 1])),
        "roi": float((b["is_win"] * b["odds_win"]).sum() / len(b)) if len(b) else float("nan"),
        "bets": int(len(b)),
        "trees": trees,
        "races": int(va["race_id"].nunique()),
        "period": f"{va['date'].min().date()}〜{va['date'].max().date()}",
        "importance": (imp / imp.sum()).sort_values(ascending=False),
        # 行ごとの損失（レース単位のブートストラップに使う）
        "loss": pd.DataFrame({"race_id": va["race_id"], "key": va["race_id"] + "_" + va["horse_no"].astype(str),
                              "l": -(va["is_win"] * np.log(pc) + (1 - va["is_win"]) * np.log(1 - pc))}),
    }


def gain_interval(base_loss: pd.DataFrame, new_loss: pd.DataFrame, n_boot: int = 2000) -> tuple[float, float]:
    """改善幅（基準 − 新）の95%範囲。検証レースを選び直す（ブートストラップ）ことで、偶然のぶれを見る。"""
    m = base_loss.merge(new_loss[["key", "l"]], on="key", suffixes=("_b", "_n"))
    r = m.groupby("race_id").agg(diff=("l_b", "sum"), n=("l_b", "size"))
    r["diff"] = m.groupby("race_id").apply(lambda g: (g["l_b"] - g["l_n"]).sum(), include_groups=False)
    diff, n = r["diff"].to_numpy(), r["n"].to_numpy()
    idx = np.random.default_rng(0).integers(0, len(r), (n_boot, len(r)))
    g = diff[idx].sum(1) / n[idx].sum(1)
    return float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))


def baseline_cols() -> list[str]:
    return FEATURES + MARKET_FEATURES


def run_experiments(names: list[str], cfg: dict | None = None, engine=None, cache: Path | None = None
                    ) -> pd.DataFrame:
    """基準と、各特徴量を足したモデルを比べて experiments.csv に追記する。返り値は今回の行。

    採用の条件：LogLoss が基準より下がり、かつ改善幅の95%範囲の下限も0より上（偶然では説明しにくい）。
    """
    from . import db
    from .edge_features import EXPERIMENTS
    cfg = cfg or load_config()
    engine = engine or db.get_engine(cfg)
    feat = load_dev_frame(engine, cfg, cache)
    log.info("開発データ %s〜%s（%d 行）", feat["date"].min().date(), feat["date"].max().date(), len(feat))
    base = _fit_eval(feat, baseline_cols(), cfg)
    log.info("基準 LogLoss %.5f（市場 %.5f）回収率 %.3f 購入 %d", base["logloss"], base["market_logloss"],
             base["roi"], base["bets"])
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    rows = [{"日時": now, "実験": "baseline", "内容": "基準：既存の特徴量＋単勝オッズの特徴量", "追加した特徴量": "",
             "検証期間": base["period"], "LogLoss": base["logloss"], "基準LogLoss": base["logloss"], "改善幅": 0.0,
             "改善幅95%範囲": "", "市場LogLoss": base["market_logloss"], "回収率": base["roi"],
             "購入数": base["bets"], "基準回収率": base["roi"], "基準購入数": base["bets"], "採否": "基準",
             "メモ": f"種{len(SEEDS)}個の平均 / 木{base['trees']}本"}]
    for name in names:
        desc, fn, cols = EXPERIMENTS[name]
        f = fn(feat.copy())
        r = _fit_eval(f, baseline_cols() + cols, cfg)
        del f
        gain = base["logloss"] - r["logloss"]
        lo, hi = gain_interval(base["loss"], r["loss"])
        ok = gain > 0 and lo > 0
        top = ", ".join(f"{c} {v:.3f}" for c, v in r["importance"][cols].sort_values(ascending=False).items())
        rows.append({"日時": now, "実験": name, "内容": desc, "追加した特徴量": " ".join(cols),
                     "検証期間": r["period"], "LogLoss": r["logloss"], "基準LogLoss": base["logloss"],
                     "改善幅": gain, "改善幅95%範囲": f"{lo:+.5f}〜{hi:+.5f}", "市場LogLoss": r["market_logloss"],
                     "回収率": r["roi"], "購入数": r["bets"], "基準回収率": base["roi"], "基準購入数": base["bets"],
                     "採否": "採用" if ok else ("不採用（偶然の範囲）" if gain > 0 else "不採用"),
                     "メモ": f"種{len(SEEDS)}個の平均 / 木{r['trees']}本 / 重要度 {top}"})
        log.info("%s: LogLoss %.5f（改善 %+.5f、95%%範囲 %+.5f〜%+.5f）回収率 %.3f 購入 %d → %s", name,
                 r["logloss"], gain, lo, hi, r["roi"], r["bets"], rows[-1]["採否"])
    out = pd.DataFrame(rows, columns=LOG_COLUMNS)
    p = log_path(cfg)
    out.to_csv(p, mode="a", header=not p.exists(), index=False, encoding="utf-8-sig")
    return out


def record(cfg: dict, row: dict) -> None:
    """実験台を通さない実験（券種間のゆがみなど）も同じ表に記録する。"""
    p = log_path(cfg)
    r = {c: row.get(c, "") for c in LOG_COLUMNS}
    r["日時"] = r["日時"] or dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    pd.DataFrame([r], columns=LOG_COLUMNS).to_csv(p, mode="a", header=not p.exists(), index=False,
                                                   encoding="utf-8-sig")


def combo_distortion(cfg: dict | None = None, engine=None, years=range(2019, 2025),
                     lams=((1.0, 1.0), (0.81, 0.65)), thresholds=(1.1, 1.2, 1.3, 1.5)) -> pd.DataFrame:
    """券種間のゆがみ：単勝オッズから出した勝率 → Harville（と補正版）で馬連・ワイドの的中確率
    → 実際の馬連・ワイドの確定オッズと比べ、期待値の高い組み合わせを買ったらどうなったか。

    組み合わせの確定オッズは2019年から。封印期間（2025年〜）は使わない。
    """
    from . import db
    from .backtest import Strategy, load_market, run_backtest
    cfg = cfg or load_config()
    engine = engine or db.get_engine(cfg)
    ent = db.read_sql(engine, "SELECT e.race_id, e.horse_no, r.date, e.odds_win, e.popularity FROM entries e "
                              "JOIN races r ON r.race_id=e.race_id WHERE r.date>='2019-01-01' AND r.date<:seal "
                              "AND r.surface!='障害' AND e.odds_win>0 AND e.finish_pos IS NOT NULL",
                      {"seal": SEAL_DATE})
    ent["date"] = pd.to_datetime(ent["date"])
    ent["y"] = ent["date"].dt.year
    ent["p_win"] = market_probs(ent)
    ent["p_top3"] = (ent["p_win"] * 3).clip(upper=0.95)
    strats = [Strategy(f"{bt} 期待値{th}以上", "ev", (bt,), th, 0.0, 3) for bt in ("馬連", "ワイド")
              for th in thresholds]
    parts: dict = {}
    for y in years:
        e = ent[ent["y"] == y]
        if e.empty:
            continue
        odds, pays = load_market(engine, list(e["race_id"].unique()), ("馬連", "ワイド"))
        for lam in lams:
            res = run_backtest(e[["race_id", "horse_no", "p_win", "p_top3"]], e, odds, pays, strats,
                               alpha=None, lam=lam)
            for k, v in res.items():
                parts.setdefault((lam, k), []).append(v.assign(y=y))
        log.info("券種間のゆがみ %d 年", y)
    rows = []
    for (lam, k), ps in parts.items():
        v = pd.concat(ps, ignore_index=True)
        if v.empty:
            continue
        yr = v.groupby("y")[["金額", "払戻"]].sum()
        by = {int(a): round(float(b["払戻"] / b["金額"]), 3) for a, b in yr.iterrows()}
        roi = float(v["払戻"].sum() / v["金額"].sum())
        rows.append({"lam": lam, "買い方": k, "点数": len(v), "回収率": roi,
                     "100%超えの年": sum(x >= 1 for x in by.values()), "年数": len(by), "年別": by})
        record(cfg, {"実験": "combo", "内容": f"券種間のゆがみ：単勝オッズ→Harville λ={lam} → {k}",
                     "検証期間": f"{min(years)}〜{max(years)}", "回収率": roi, "購入数": len(v),
                     "採否": "採用" if roi >= 1 and sum(x >= 1 for x in by.values()) >= len(by) * 0.7 else "不採用",
                     "メモ": f"年別 {by}"})
    return pd.DataFrame(rows)
