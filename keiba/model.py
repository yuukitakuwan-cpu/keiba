"""予測モデル：特徴量づくり・学習・予測（LightGBM）。

未来の情報が混ざらないように：
- 馬の過去成績は「その馬の1つ前までの出走」だけから計算
- 騎手・調教師・血統などの成績は「そのレースの日より前の日」までの累計だけから計算
- 当日のオッズ・人気は特徴量に入れない
- 学習と検証は日付で分ける（検証期間より前のデータだけで学習）
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from . import db
from .config import load_config, resolve_path
from .extra_features import (SPEED_FEATURES, TRAINING_FEATURES, add_horse_speed_history, add_speed_features,
                             add_training_features, load_trainings)
from .features import add_derived, load_base

log = logging.getLogger(__name__)

CATEGORICAL = ["venue_code", "surface", "track_condition", "sex", "direction", "weather"]

FEATURES = [
    # レース条件
    "venue_code", "surface", "distance", "track_condition", "weather", "direction", "field_size",
    "class_rank", "is_inner_course",
    # 馬の基本
    "sex", "age", "weight_carried", "horse_weight", "weight_diff", "frame_no", "horse_no",
    "horse_no_ratio",
    # 前走との比較
    "days_since_prev", "dist_diff", "class_diff", "jockey_changed",
    # 馬の過去成績
    "h_runs", "h_win_rate", "h_top3_rate", "h_finish_ratio_last", "h_finish_ratio_mean3",
    "h_finish_ratio_mean5", "h_time_behind_last", "h_time_behind_mean3", "h_last3f_rank_mean3",
    "h_last3f_rank_last", "h_early_pos_mean5", "h_late_pos_mean5", "h_nige_rate",
    "h_surface_runs", "h_surface_top3", "h_course_runs", "h_course_top3", "h_dist_runs",
    "h_dist_top3", "h_track_top3", "h_prize_mean3",
    # 騎手・調教師・血統（前日までの累計）
    "j_win_rate", "j_top3_rate", "j_runs", "j_course_top3", "t_win_rate", "t_top3_rate",
    "jt_top3", "sire_surface_top3", "sire_dist_top3", "sire_track_top3", "damsire_surface_top3",
    "sire_runs",
    # レース内での相対値・展開
    "rel_finish_ratio_mean5", "rel_time_behind_mean3", "rel_early_pos", "rank_early_pos",
    "n_front_runners", "rel_h_top3_rate", "rel_j_top3_rate",
] + SPEED_FEATURES + TRAINING_FEATURES

# オッズ入りモデル（買い目用）だけが使う、単勝オッズから作る特徴量。
# 市場の評価をそのまま入れて「市場が見誤りやすい馬」を学ばせる。
MARKET_FEATURES = ["mkt_p", "log_odds", "popularity", "pop_ratio", "mkt_overround"]


def add_market_features(df: pd.DataFrame) -> pd.DataFrame:
    """単勝オッズから市場の勝率・人気などの列を足す（オッズが無い馬は NaN）。"""
    d = df.copy()
    o = pd.to_numeric(d["odds_win"], errors="coerce")
    o = o.where(o > 0)
    inv = 1 / o
    total = inv.groupby(d["race_id"]).transform("sum")
    d["mkt_p"] = inv / total
    d["log_odds"] = np.log(o)
    d["mkt_overround"] = total
    pop = pd.to_numeric(d["popularity"], errors="coerce") if "popularity" in d else None
    if pop is None or pop.isna().all():
        pop = o.groupby(d["race_id"]).rank(method="min")
    d["popularity"] = pop
    d["pop_ratio"] = pop / pd.to_numeric(d["field_size"], errors="coerce")
    return d


# ------------------------------------------------------------------ 特徴量
def _prior_rate(df: pd.DataFrame, keys: list[str], name: str, prior_n: float = 20.0,
                rates=("win", "top3")) -> pd.DataFrame:
    """keys ごとに「前日までの」出走数と勝率・複勝率（事前分布で平滑化）を付ける。"""
    obs = df["_obs"]
    missing = df[keys].isna().any(axis=1)
    if missing.all():
        # 血統をまだ取得していないなど、キーが全く無いときは全部 NaN
        cols = [f"{name}_runs"] + ([f"{name}_win_rate"] if "win" in rates else []) \
            + ([f"{name}_top3"] if "top3" in rates else [])
        return pd.DataFrame(np.nan, index=df.index, columns=cols)
    tmp = pd.DataFrame({k: df[k] for k in keys})
    tmp["date"] = df["date"]
    tmp["n"] = obs
    tmp["w"] = df["is_win"] * obs
    tmp["t3"] = df["is_top3"] * obs
    agg = tmp.groupby(keys + ["date"], dropna=False, sort=True)[["n", "w", "t3"]].sum().reset_index()
    agg = agg.sort_values(keys + ["date"])
    g = agg.groupby(keys, dropna=False, sort=False)
    for c in ("n", "w", "t3"):
        agg["c" + c] = g[c].cumsum() - agg[c]
    gw = df.loc[obs == 1, "is_win"].mean() if (obs == 1).any() else 0.08
    gt = df.loc[obs == 1, "is_top3"].mean() if (obs == 1).any() else 0.24
    out = pd.DataFrame(index=agg.index)
    out[f"{name}_runs"] = agg["cn"]
    if "win" in rates:
        out[f"{name}_win_rate"] = (agg["cw"] + prior_n * gw) / (agg["cn"] + prior_n)
    if "top3" in rates:
        out[f"{name}_top3"] = (agg["ct3"] + prior_n * gt) / (agg["cn"] + prior_n)
    out[keys + ["date"]] = agg[keys + ["date"]]
    merged = df[keys + ["date"]].merge(out, on=keys + ["date"], how="left")
    merged.index = df.index
    cols = [c for c in out.columns if c not in keys + ["date"]]
    res = merged[cols]
    # キーが欠けている行（血統不明など）は NaN にする
    missing = df[keys].isna().any(axis=1)
    res.loc[missing, :] = np.nan
    return res


def past_window(gcol, n: int, how: str = "mean") -> pd.Series:
    """馬ごとの「1つ前から n 走前まで」の平均（how="mean"）または最大（how="max"）。欠損は無視。

    groupby().transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean()) と同じ結果を、
    馬ごとの関数呼び出しなしで出す（数十万頭ぶんのラムダ呼び出しが予測の大半の時間を占めていたため）。
    """
    m = pd.concat([gcol.shift(k) for k in range(1, n + 1)], axis=1)
    return m.mean(axis=1) if how == "mean" else m.max(axis=1)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """load_base / add_derived 済みの df から特徴量を作る。

    結果がまだ無い行（予測したいレース）は `_obs=0` として渡すと、
    集計には使われず、特徴量だけが計算される。
    """
    df = df.copy()
    if "_obs" not in df:
        df["_obs"] = 1
    df["_obs"] = df["_obs"].astype(int)
    df = df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)

    # 1レース内の値
    first_time = df.groupby("race_id")["time_sec"].transform("min")
    df["time_behind"] = df["time_sec"] - first_time
    df["finish_ratio"] = df["finish_pos"] / df["field_size"]
    df["last3f_rank"] = df.groupby("race_id")["last3f"].rank(method="min") / df["field_size"]

    def corner_pos(p, idx):
        if not isinstance(p, str) or not p:
            return np.nan
        parts = [x for x in p.split("-") if x.strip().isdigit()]
        return float(parts[idx]) if parts else np.nan

    df["early_pos"] = [corner_pos(p, 0) for p in df["passing"]] / df["field_size"]
    df["late_pos"] = [corner_pos(p, -1) for p in df["passing"]] / df["field_size"]
    df["is_nige"] = (df["style"] == "逃げ").astype(float)
    df.loc[df["passing"].isna(), "is_nige"] = np.nan
    for c in ("time_behind", "finish_ratio", "last3f_rank", "early_pos", "late_pos", "is_nige"):
        df.loc[df["_obs"] == 0, c] = np.nan

    df = add_speed_features(df)

    df["is_inner_course"] = (df["inout"] == "内").astype(float)
    df["horse_no_ratio"] = df["horse_no"].astype(float) / df["field_size"]
    df["dist_diff"] = df["distance"] - df.groupby("horse_id")["distance"].shift(1)
    df["class_diff"] = df["class_rank"] - df.groupby("horse_id")["class_rank"].shift(1)
    df["jockey_changed"] = (df["jockey_change"] == "乗り替わり").astype(float)
    df.loc[df["jockey_change"] == "前走なし", "jockey_changed"] = np.nan

    # 馬の過去成績（1つ前までの出走）
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)

    def past_mean(col, n):
        return past_window(g[col], n, "mean")

    def past_last(col):
        return g[col].shift(1)

    obs = df["_obs"]
    df["h_runs"] = g["_obs"].cumsum() - obs
    cw = g["is_win"].cumsum() - df["is_win"] * obs
    ct = g["is_top3"].cumsum() - df["is_top3"] * obs
    df["h_win_rate"] = (cw + 0.5 * 0.08) / (df["h_runs"] + 0.5)
    df["h_top3_rate"] = (ct + 0.5 * 0.24) / (df["h_runs"] + 0.5)
    df["h_finish_ratio_last"] = past_last("finish_ratio")
    df["h_finish_ratio_mean3"] = past_mean("finish_ratio", 3)
    df["h_finish_ratio_mean5"] = past_mean("finish_ratio", 5)
    df["h_time_behind_last"] = past_last("time_behind")
    df["h_time_behind_mean3"] = past_mean("time_behind", 3)
    df["h_last3f_rank_last"] = past_last("last3f_rank")
    df["h_last3f_rank_mean3"] = past_mean("last3f_rank", 3)
    df["h_early_pos_mean5"] = past_mean("early_pos", 5)
    df["h_late_pos_mean5"] = past_mean("late_pos", 5)
    df["h_nige_rate"] = past_mean("is_nige", 5)
    df["_prize"] = df["prize"].fillna(0) if "prize" in df else 0.0
    df.loc[df["_obs"] == 0, "_prize"] = np.nan
    df["h_prize_mean3"] = past_mean("_prize", 3)
    df = df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)
    df = add_horse_speed_history(df)

    # 条件別の馬の成績（前日まで）
    df["h_dist_band"] = df["distance_band"]
    for keys, name in (
        (["horse_id", "surface"], "h_surface"),
        (["horse_id", "venue_code", "surface"], "h_course"),
        (["horse_id", "distance_band"], "h_dist"),
        (["horse_id", "track_condition"], "h_track"),
    ):
        r = _prior_rate(df, keys, name, prior_n=2.0, rates=("top3",))
        df[name + "_top3"] = r[name + "_top3"]
        if name + "_runs" in FEATURES:
            df[name + "_runs"] = r[name + "_runs"]

    # 騎手・調教師・血統
    r = _prior_rate(df, ["jockey_id"], "j")
    df["j_win_rate"], df["j_top3_rate"], df["j_runs"] = r["j_win_rate"], r["j_top3"], r["j_runs"]
    df["j_course_top3"] = _prior_rate(df, ["jockey_id", "venue_code", "surface"], "jc", rates=("top3",))["jc_top3"]
    r = _prior_rate(df, ["trainer_id"], "t")
    df["t_win_rate"], df["t_top3_rate"] = r["t_win_rate"], r["t_top3"]
    df["jt_top3"] = _prior_rate(df, ["jockey_id", "trainer_id"], "jt", rates=("top3",))["jt_top3"]
    r = _prior_rate(df, ["sire_id", "surface"], "ss", prior_n=30, rates=("top3",))
    df["sire_surface_top3"], df["sire_runs"] = r["ss_top3"], r["ss_runs"]
    df["sire_dist_top3"] = _prior_rate(df, ["sire_id", "distance_band"], "sd", 30, ("top3",))["sd_top3"]
    df["sire_track_top3"] = _prior_rate(df, ["sire_id", "track_condition"], "st", 30, ("top3",))["st_top3"]
    df["damsire_surface_top3"] = _prior_rate(df, ["damsire_id", "surface"], "ds", 30, ("top3",))["ds_top3"]

    # レース内の相対値・展開
    gr = df.groupby("race_id")
    for col, out in (("h_finish_ratio_mean5", "rel_finish_ratio_mean5"),
                     ("h_time_behind_mean3", "rel_time_behind_mean3"),
                     ("h_early_pos_mean5", "rel_early_pos"),
                     ("h_top3_rate", "rel_h_top3_rate"),
                     ("j_top3_rate", "rel_j_top3_rate")):
        df[out] = df[col] - gr[col].transform("mean")
    df["rank_early_pos"] = gr["h_early_pos_mean5"].rank(method="min")
    front = ((df["h_nige_rate"] >= 0.3) | (df["h_early_pos_mean5"] <= 0.15)).astype(int)
    df["n_front_runners"] = front.groupby(df["race_id"]).transform("sum")

    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    return df


# ------------------------------------------------------------------ 学習
def _lgb_params(cfg: dict) -> dict:
    p = dict(cfg["model"]["lightgbm"])
    p.update(objective="binary", verbose=-1, random_state=42)
    return p


def _to_matrix(df: pd.DataFrame, categories: dict | None = None,
               features: list[str] | None = None) -> tuple[pd.DataFrame, dict]:
    X = df.reindex(columns=features or FEATURES).copy()
    cats = categories or {c: list(X[c].astype(str).dropna().unique()) for c in CATEGORICAL}
    for c in CATEGORICAL:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    for c in X.columns:
        if c not in CATEGORICAL:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X, cats


def normalize_probs(df: pd.DataFrame, raw_win: np.ndarray, raw_top3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """勝率は1レースの合計が1、複勝率は合計が3（頭数が3未満なら頭数）になるように揃える。"""
    tmp = pd.DataFrame({"race_id": df["race_id"].to_numpy(), "w": raw_win, "t": raw_top3})
    w = tmp["w"] / tmp.groupby("race_id")["w"].transform("sum")
    n = tmp.groupby("race_id")["t"].transform("size").clip(upper=3)
    t = tmp["t"] * n / tmp.groupby("race_id")["t"].transform("sum")
    # 1 を超えた分は丸める（数回まわして合計を保つ）
    for _ in range(5):
        t = t.clip(upper=0.99)
        t = t * n / t.groupby(tmp["race_id"]).transform("sum")
    t = np.minimum(np.maximum(t, w), 0.99)
    return w.to_numpy(), t.to_numpy()


def market_probs(df: pd.DataFrame, odds_col: str = "odds_win") -> pd.Series:
    """単勝オッズから出した勝率（控除率を除いて合計1に揃える）。"""
    inv = 1 / df[odds_col]
    return inv / inv.groupby(df["race_id"]).transform("sum")


def blend_with_market(df: pd.DataFrame, p_col: str = "p_win", odds_col: str = "odds_win",
                      alpha: float = 0.5) -> pd.Series:
    """モデルの勝率と市場の勝率を掛け合わせて合成する（p ∝ モデル^α × 市場^(1-α)）。

    オッズが無い馬はモデルの値をそのまま使う。
    """
    pm = market_probs(df, odds_col)
    pw = df[p_col].clip(1e-6, 1)
    comb = np.where(pm.notna(), np.exp(alpha * np.log(pw) + (1 - alpha) * np.log(pm.clip(1e-6, 1))), pw)
    comb = pd.Series(comb, index=df.index)
    return comb / comb.groupby(df["race_id"]).transform("sum")


def fit_alpha(pred: pd.DataFrame, truth: pd.DataFrame) -> tuple[float, float]:
    """検証データで、合成の比率 α（0〜1）を勝ち馬の logloss が最小になるように決める。"""
    d = pred.merge(truth[["race_id", "horse_no", "is_win", "odds_win"]], on=["race_id", "horse_no"])
    d = d.dropna(subset=["odds_win", "is_win"])
    if d.empty or d["is_win"].nunique() < 2:
        return 0.5, float("nan")
    best = (0.5, float("inf"))
    for a in np.linspace(0, 1, 21):
        p = blend_with_market(d, alpha=a).clip(1e-6, 1 - 1e-6)
        ll = float(log_loss(d["is_win"], p, labels=[0, 1]))
        if ll < best[1]:
            best = (float(a), ll)
    return best


class ModelBundle:
    def __init__(self, win_model, top3_model, categories, meta, rank_model=None, market_model=None):
        self.win_model = win_model
        self.top3_model = top3_model
        self.categories = categories
        self.meta = meta
        self.rank_model = rank_model  # 着順を学習したランキングモデル（無ければ勝率で並べる）
        self.market_model = market_model  # オッズ入りの勝率モデル（買い目用。無ければ使わない）

    @property
    def has_market_model(self) -> bool:
        return getattr(self, "market_model", None) is not None

    def predict_market(self, feat: pd.DataFrame) -> pd.Series:
        """オッズ入りモデルの勝率（1レースの合計が1）。オッズが欠けている馬がいるレースは NaN。"""
        d = add_market_features(feat)
        X, _ = _to_matrix(d, self.categories, FEATURES + MARKET_FEATURES)
        p = pd.Series(self.market_model.predict_proba(X)[:, 1], index=feat.index)
        p = p / p.groupby(feat["race_id"]).transform("sum")
        complete = d["mkt_p"].notna().groupby(feat["race_id"]).transform("all")
        return p.where(complete)

    @property
    def features(self) -> list[str]:
        return self.meta.get("features") or FEATURES

    @property
    def version(self) -> str:
        return self.meta["version"]

    def predict(self, feat: pd.DataFrame) -> pd.DataFrame:
        X, _ = _to_matrix(feat, self.categories, self.features)
        rw = self.win_model.predict_proba(X)[:, 1]
        rt = self.top3_model.predict_proba(X)[:, 1]
        pw, pt = normalize_probs(feat, rw, rt)
        out = feat[["race_id", "horse_no", "horse_id"]].copy()
        out["p_win"] = pw
        out["p_top3"] = pt
        # 予想の並び：ランキングモデルがあればその点数、無ければ勝率
        rm = getattr(self, "rank_model", None)
        out["score"] = rm.predict(X) if rm is not None else np.log(np.clip(pw, 1e-9, 1))
        return out

    def importance(self) -> pd.DataFrame:
        imp = pd.DataFrame({
            "特徴量": self.features,
            "重要度(勝率)": self.win_model.booster_.feature_importance("gain"),
            "重要度(複勝率)": self.top3_model.booster_.feature_importance("gain"),
        })
        for c in ("重要度(勝率)", "重要度(複勝率)"):
            imp[c] = imp[c] / imp[c].sum()
        return imp.sort_values("重要度(複勝率)", ascending=False).reset_index(drop=True)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path) -> "ModelBundle":
        with open(path, "rb") as f:
            return pickle.load(f)


def fit_models(train: pd.DataFrame, cfg: dict, n_estimators: int | None = None,
               valid: pd.DataFrame | None = None):
    params = _lgb_params(cfg)
    if n_estimators:
        params["n_estimators"] = n_estimators
    X, cats = _to_matrix(train)
    models, best = {}, {}
    for target in ("is_win", "is_top3"):
        m = lgb.LGBMClassifier(**params)
        kw = {}
        if valid is not None and len(valid):
            Xv, _ = _to_matrix(valid, cats)
            kw = dict(eval_set=[(Xv, valid[target])], callbacks=[lgb.early_stopping(50, verbose=False)])
        m.fit(X, train[target], **kw)
        models[target] = m
        best[target] = int(m.best_iteration_ or params["n_estimators"]) if kw else params["n_estimators"]
    return models, cats, best


def fit_market_model(train: pd.DataFrame, cfg: dict, cats: dict, valid: pd.DataFrame | None = None,
                     n_estimators: int | None = None):
    """オッズ入りの勝率モデル。オッズのある馬だけで学習する。返り値は (モデル, 木の数)。"""
    params = _lgb_params(cfg)
    if n_estimators:
        params["n_estimators"] = n_estimators
    cols = FEATURES + MARKET_FEATURES
    tr = add_market_features(train)
    tr = tr[tr["mkt_p"].notna()]
    X, _ = _to_matrix(tr, cats, cols)
    m = lgb.LGBMClassifier(**params)
    kw = {}
    if valid is not None and len(valid):
        va = add_market_features(valid)
        va = va[va["mkt_p"].notna()]
        if len(va):
            Xv, _ = _to_matrix(va, cats, cols)
            kw = dict(eval_set=[(Xv, va["is_win"])], callbacks=[lgb.early_stopping(50, verbose=False)])
    m.fit(X, tr["is_win"], **kw)
    return m, (int(m.best_iteration_ or params["n_estimators"]) if kw else params["n_estimators"])


def _rank_labels(pos: pd.Series, kind: str) -> tuple[np.ndarray, list[int]]:
    """着順をランキング学習の関連度に変える。取消・中止など着順なしは最下位扱い。"""
    pos = pos.fillna(18).clip(upper=18)
    if kind == "linear":   # 全馬の並びを同じ重さで（1着=17 … 18着=0）
        return (18 - pos).clip(lower=0).astype(int).to_numpy(), list(range(19))
    # graded：上位5頭を重視（1着=5 … 5着=1、6着以下=0）
    return (6 - pos).clip(lower=0).astype(int).to_numpy(), [0, 1, 3, 7, 15, 31]


def fit_ranker(train: pd.DataFrame, cfg: dict, cats: dict, valid: pd.DataFrame | None = None,
               n_estimators: int | None = None):
    """着順を直接学習するランキングモデル（LightGBM lambdarank）。(model, best_iteration) を返す。"""
    rc = cfg["model"].get("rank", {}) or {}
    kind = rc.get("label", "linear")
    params = dict(cfg["model"]["lightgbm"])
    params.update(objective="lambdarank", verbose=-1, random_state=42,
                  lambdarank_truncation_level=rc.get("truncation_level", 10 if kind == "graded" else 18),
                  n_estimators=n_estimators or rc.get("n_estimators", 1500))
    tr = train.sort_values(["race_id", "horse_no"])
    X, _ = _to_matrix(tr, cats)
    y, gain = _rank_labels(tr["finish_pos"], kind)
    params["label_gain"] = gain
    m = lgb.LGBMRanker(**params)
    kw = {}
    if valid is not None and len(valid):
        va = valid.sort_values(["race_id", "horse_no"])
        Xv, _ = _to_matrix(va, cats)
        kw = dict(eval_set=[(Xv, _rank_labels(va["finish_pos"], kind)[0])],
                  eval_group=[va.groupby("race_id", sort=False).size().to_numpy()], eval_at=[3, 5],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    m.fit(X, y, group=tr.groupby("race_id", sort=False).size().to_numpy(), **kw)
    best = int(m.best_iteration_ or params["n_estimators"]) if kw else params["n_estimators"]
    return m, best


def order_score(df: pd.DataFrame, score_col: str = "score", odds_col: str = "odds_win",
                market_weight: float = 0.6) -> pd.Series:
    """予想着順を決める点数：ランキングの点数と市場（log 単勝オッズ）をレース内で標準化して混ぜる。

    検証（2025-11〜2026-11）では市場 6 割で、順位相関・着順のずれともにオッズ順を上回った。
    オッズが無い馬・レースはランキングの点数だけで並べる。
    """
    def z(v: pd.Series) -> pd.Series:
        gv = v.groupby(df["race_id"])
        return (v - gv.transform("mean")) / gv.transform("std").replace(0, np.nan)
    zs = z(df[score_col].astype(float)).fillna(0)
    if odds_col not in df.columns or market_weight <= 0:
        return zs
    zm = z(-np.log(pd.to_numeric(df[odds_col], errors="coerce").where(lambda o: o > 0)))
    has = zm.notna().groupby(df["race_id"]).transform("all")  # 一部の馬だけオッズありなら使わない
    return ((1 - market_weight) * zs + market_weight * zm.fillna(0)).where(has, zs)


def order_metrics(d: pd.DataFrame, score_col: str, pos_col: str = "finish_pos") -> dict:
    """予想の並び（score が大きいほど上位）と実際の着順がどれだけ一致したか。

    着順のある馬が4頭以上のレースだけを使う。
    - spearman：予想順位と着順の順位相関（1 で完全一致、0 で無関係）。レースごとに出して平均
    - rank_mae：予想順位と着順のずれ（頭数）の平均
    - top3_overlap：予想の上位3頭のうち実際に3着以内だった割合
    - trio_hit：予想上位3頭が3着以内の3頭と一致（3連複的中）した割合
    - tierce_hit：予想上位3頭が着順どおり（3連単的中）だった割合
    - top1_win：予想1位が勝った割合
    """
    x = d[["race_id", score_col, pos_col]].dropna().copy()
    x = x[x.groupby("race_id")[pos_col].transform("size") >= 4]
    if x.empty:
        return {}
    g = x.groupby("race_id")
    x["pr"] = g[score_col].rank(ascending=False, method="first")
    x["ar"] = g[pos_col].rank(method="average")
    # レースごとの Pearson（順位どうしなので Spearman）
    for c in ("pr", "ar"):
        x[c + "_c"] = x[c] - x.groupby("race_id")[c].transform("mean")
    x["xy"], x["xx"], x["yy"] = x["pr_c"] * x["ar_c"], x["pr_c"] ** 2, x["ar_c"] ** 2
    s = x.groupby("race_id")[["xy", "xx", "yy"]].sum()
    rho = s["xy"] / np.sqrt(s["xx"] * s["yy"])
    top = x[x["pr"] <= 3]
    in3 = (top[pos_col] <= 3).groupby(top["race_id"]).sum()
    exact = ((top[pos_col] == top["pr"]).groupby(top["race_id"]).sum() == 3)
    return {
        "order_races": int(len(s)),
        "spearman": float(rho.mean()),
        "rank_mae": float((x["pr"] - x["ar"]).abs().mean()),
        "top3_overlap": float(in3.mean() / 3),
        "trio_hit": float((in3 == 3).mean()),
        "tierce_hit": float(exact.mean()),
        "top1_win": float((top.loc[top["pr"] == 1, pos_col] == 1).mean()),
    }


def evaluate(pred: pd.DataFrame, truth: pd.DataFrame) -> dict:
    cols = [c for c in ("race_id", "horse_no", "is_win", "is_top3", "popularity", "odds_win", "finish_pos")
            if c in truth.columns]
    d = pred.merge(truth[cols], on=["race_id", "horse_no"])
    d = d.dropna(subset=["is_win"])
    m = {"races": int(d["race_id"].nunique()), "rows": int(len(d))}
    eps = 1e-6
    m["logloss_win"] = float(log_loss(d["is_win"], d["p_win"].clip(eps, 1 - eps), labels=[0, 1]))
    m["logloss_top3"] = float(log_loss(d["is_top3"], d["p_top3"].clip(eps, 1 - eps), labels=[0, 1]))
    if d["is_win"].nunique() > 1:
        m["auc_win"] = float(roc_auc_score(d["is_win"], d["p_win"]))
        m["auc_top3"] = float(roc_auc_score(d["is_top3"], d["p_top3"]))
    top = d.loc[d.groupby("race_id")["p_win"].idxmax()]
    m["top1_win_hit"] = float(top["is_win"].mean())
    m["top1_top3_hit"] = float(top["is_top3"].mean())
    # 市場（単勝オッズ）との比較：オッズから出した勝率の logloss
    mk = d.dropna(subset=["odds_win"]).copy()
    if len(mk):
        mk["p_mkt"] = (1 / mk["odds_win"]) / (1 / mk["odds_win"]).groupby(mk["race_id"]).transform("sum")
        m["logloss_win_market"] = float(log_loss(mk["is_win"], mk["p_mkt"].clip(eps, 1 - eps), labels=[0, 1]))
        fav = d[d["popularity"] == 1]
        m["fav_win_hit"] = float(fav["is_win"].mean()) if len(fav) else None
    # 着順の一致度（予想の並び vs 実際の着順）。市場（オッズ順）も同じ物差しで出す
    if "finish_pos" in d.columns:
        sc = "score" if "score" in d.columns else "p_win"
        m["order"] = order_metrics(d, sc)
        if d["odds_win"].notna().any():
            m["order_market"] = order_metrics(d.assign(_mkt=-d["odds_win"]), "_mkt")
            if sc == "score":  # 実際に画面で使う「ランキング＋市場」の並び
                m["order_blend"] = order_metrics(d.assign(_b=order_score(d)), "_b")
    return m


def load_training_frame(engine, cfg: dict | None = None) -> pd.DataFrame:
    base = load_base(engine, with_payouts=False)
    base = base[base["surface"] != "障害"]  # 障害は別物なので除外
    return add_training_features(build_features(base), load_trainings(engine))


def adjust_valid_from(feat: pd.DataFrame, vf: pd.Timestamp, min_train_races: int,
                      train_share: float = 0.7) -> pd.Timestamp:
    """データが短くて検証開始日より前の学習データが足りないときは、
    レースの古い順 train_share（既定7割）を学習、残りを検証にする日付へずらす。"""
    races = feat.drop_duplicates("race_id")[["race_id", "date"]].sort_values("date")
    n_before = int((races["date"] < vf).sum())
    n_after = len(races) - n_before
    if len(races) < 2 or (n_before >= min(min_train_races, len(races) * train_share) and n_after > 0):
        return vf
    new = races["date"].iloc[int(len(races) * train_share)]
    if new <= races["date"].iloc[0]:
        return vf
    log.warning("検証開始日 %s では学習データが %d レースしかないため、%s に変更します"
                "（データ %d レースの古い%d%%で学習）", vf.date(), n_before, new.date(),
                len(races), int(train_share * 100))
    return new


def market_win_rule(cfg: dict) -> dict:
    """オッズ入りモデルで単勝を買う条件（config の betting.market_win）。"""
    r = (cfg.get("betting", {}) or {}).get("market_win", {}) or {}
    return {"min_ev": float(r.get("min_ev", 1.2)), "max_odds": float(r.get("max_odds", 20)),
            "min_prob": float(r.get("min_prob", 0.05)), "stake": int(r.get("stake", 100))}


def evaluate_market_model(bundle: ModelBundle, va: pd.DataFrame, cfg: dict) -> dict:
    """検証期間で、オッズ入りモデルの勝率の正確さ（市場と比較）と、単勝ルールの回収率を出す。"""
    d = va[["race_id", "horse_no", "is_win", "odds_win"]].copy()
    d["p"] = bundle.predict_market(va).to_numpy()
    d = d.dropna(subset=["p", "odds_win"])
    if d.empty or d["is_win"].nunique() < 2:
        return {}
    mp = market_probs(d)
    rule = market_win_rule(cfg)
    ev = d["p"] * d["odds_win"]
    b = d[(ev >= rule["min_ev"]) & (d["odds_win"] <= rule["max_odds"]) & (d["p"] >= rule["min_prob"])]
    return {
        "races": int(d["race_id"].nunique()),
        "logloss_win": float(log_loss(d["is_win"], d["p"].clip(1e-6, 1 - 1e-6), labels=[0, 1])),
        "logloss_win_market": float(log_loss(d["is_win"], mp.clip(1e-6, 1 - 1e-6), labels=[0, 1])),
        "bets": int(len(b)),
        "roi": float((b["is_win"] * b["odds_win"]).sum() / len(b)) if len(b) else None,
    }


def train(engine=None, cfg: dict | None = None, valid_from: str | None = None,
          until: str | None = None, save: bool = True, feat: pd.DataFrame | None = None) -> tuple[ModelBundle, dict]:
    """時系列で分けて学習・検証し、最後に全期間で学習し直したモデルを返す。

    - 学習：valid_from より前
    - 検証：valid_from 〜 until
    - 本番用：until までの全データで、検証で決めた木の数を使って学習し直す
    """
    cfg = cfg or load_config()
    engine = engine or db.get_engine(cfg)
    if feat is None:
        feat = load_training_frame(engine, cfg)
    feat = feat[feat["_obs"] == 1]
    if until:
        feat = feat[feat["date"] <= pd.Timestamp(until)]
    last = feat["date"].max()
    if valid_from is None:
        valid_from = (last - pd.DateOffset(months=cfg["model"]["valid_months"])).strftime("%Y-%m-%d")
    vf = adjust_valid_from(feat, pd.Timestamp(valid_from), cfg["model"].get("min_train_races", 300))
    tr, va = feat[feat["date"] < vf], feat[feat["date"] >= vf]
    if tr["race_id"].nunique() < cfg["model"].get("min_train_races", 300):
        log.warning("学習データが少なすぎます（%d レース）。結果は参考程度にしてください。", tr["race_id"].nunique())
    if tr.empty or va.empty:
        raise ValueError("学習期間か検証期間のデータがありません。期間を見直してください。")
    log.info("学習 %s〜%s (%d レース) / 検証 %s〜%s (%d レース)", tr["date"].min().date(),
             tr["date"].max().date(), tr["race_id"].nunique(), va["date"].min().date(),
             va["date"].max().date(), va["race_id"].nunique())

    models, cats, best = fit_models(tr, cfg, valid=va)
    use_rank = (cfg["model"].get("rank", {}) or {}).get("enabled", True)
    rank_m, rank_best = fit_ranker(tr, cfg, cats, valid=va) if use_rank else (None, 0)
    vb = ModelBundle(models["is_win"], models["is_top3"], cats, {}, rank_m)
    vpred = vb.predict(va)
    metrics = evaluate(vpred, va)
    metrics["best_iteration"] = {**best, "rank": rank_best}
    alpha, ll_blend = fit_alpha(vpred, va)
    metrics["market_alpha"] = alpha
    metrics["logloss_win_blend"] = ll_blend
    use_mkt = (cfg["model"].get("market_model", {}) or {}).get("enabled", True)
    mkt_best = 0
    if use_mkt:
        mkt_m, mkt_best = fit_market_model(tr, cfg, cats, valid=va)
        vb.market_model = mkt_m
        metrics["market_model"] = evaluate_market_model(vb, va, cfg)
        metrics["best_iteration"]["market"] = mkt_best

    # 本番用：全期間で学習し直す
    n_est = max(50, int(np.mean(list(best.values())) * 1.1))
    full_models, full_cats, _ = fit_models(feat, cfg, n_estimators=n_est)
    full_rank = (fit_ranker(feat, cfg, full_cats, n_estimators=max(50, int(rank_best * 1.1)))[0]
                 if use_rank else None)
    full_mkt = (fit_market_model(feat, cfg, full_cats, n_estimators=max(50, int(mkt_best * 1.1)))[0]
                if use_mkt else None)
    version = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    meta = {
        "version": version,
        "train_from": str(tr["date"].min().date()),
        "valid_from": str(vf.date()),
        "data_until": str(last.date()),
        "n_estimators": n_est,
        "market_alpha": alpha,
        "metrics": metrics,
        "features": FEATURES,
    }
    bundle = ModelBundle(full_models["is_win"], full_models["is_top3"], full_cats, meta, full_rank, full_mkt)
    if save:
        bundle.save(model_dir(cfg) / f"model-{version}.pkl")
    return bundle, metrics


def model_dir(cfg: dict) -> Path:
    return resolve_path(cfg, cfg["model"]["dir"])


def current_model_path(cfg: dict) -> Path:
    return model_dir(cfg) / "current.pkl"


def adopt(bundle: ModelBundle, cfg: dict, engine=None, note: str = "") -> None:
    """本番用モデルとして current.pkl に保存し、model_runs に記録する。"""
    bundle.save(current_model_path(cfg))
    record_run(bundle, cfg, engine, adopted=True, note=note)


def record_run(bundle: ModelBundle, cfg: dict, engine=None, adopted: bool = False, note: str = "") -> None:
    engine = engine or db.get_engine(cfg)
    with engine.begin() as c:
        db.upsert(c, db.model_runs, [{
            "version": bundle.version, "created_at": dt.datetime.now(),
            "train_until": bundle.meta["data_until"], "valid_from": bundle.meta["valid_from"],
            "valid_until": bundle.meta["data_until"],
            "metrics": json.dumps(bundle.meta["metrics"], ensure_ascii=False),
            "adopted": adopted, "note": note,
        }])


def load_current(cfg: dict | None = None) -> ModelBundle | None:
    cfg = cfg or load_config()
    p = current_model_path(cfg)
    return ModelBundle.load(p) if p.exists() else None


def walk_forward(feat: pd.DataFrame, cfg: dict, start: str, end: str | None = None,
                 step_months: int = 1, with_rank: bool = False) -> pd.DataFrame:
    """バックテスト用：期間を区切って「その時点より前のデータだけで学習→次の期間を予測」を繰り返す。"""
    feat = feat[feat["_obs"] == 1]
    s = pd.Timestamp(start)
    e = pd.Timestamp(end) if end else feat["date"].max()
    outs = []
    while s <= e:
        nxt = s + pd.DateOffset(months=step_months)
        tr = feat[feat["date"] < s]
        te = feat[(feat["date"] >= s) & (feat["date"] < nxt) & (feat["date"] <= e)]
        if len(te) and tr["race_id"].nunique() >= 50:
            n = cfg["model"].get("walk_forward_trees", 300)
            models, cats, _ = fit_models(tr, cfg, n_estimators=n)
            rank_m = fit_ranker(tr, cfg, cats, n_estimators=n)[0] if with_rank else None
            p = ModelBundle(models["is_win"], models["is_top3"], cats, {}, rank_m).predict(te)
            outs.append(p)
            log.info("walk-forward %s: 学習 %d レース → 予測 %d レース", s.date(),
                     tr["race_id"].nunique(), te["race_id"].nunique())
        s = nxt
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()
