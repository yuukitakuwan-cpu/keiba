"""エッジ探索用の追加特徴量（市場オッズに織り込まれていない情報の候補）。

どれも build_features 済みの df（time_behind・early_pos・speed_fig などがある）に列を足す。
未来の情報は使わない：
- 当日馬場バイアス … 同じ日・同じ競馬場・同じ馬場の「それより前のR」の結果だけ
- 馬の過去 … 1つ前までの出走だけ
- コース傾向 … 前日までの累計だけ
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _past(g, n: int, how: str = "mean") -> pd.Series:
    m = pd.concat([g.shift(k) for k in range(1, n + 1)], axis=1)
    return m.mean(axis=1) if how == "mean" else m.max(axis=1)


# ------------------------------------------------------------------ 1. 当日馬場バイアス
BIAS_FEATURES = ["bias_n", "bias_frame", "bias_front", "bias_frame_fit", "bias_front_fit"]


def add_track_bias(df: pd.DataFrame) -> pd.DataFrame:
    """同日・同競馬場・同馬場（芝/ダ）の先行レースから、枠（内/外）と脚質（前/後）の有利度を出す。

    bias_frame：3着内馬の馬番位置（0=最内〜1=大外）の平均 − 0.5。マイナスほど内が有利。
    bias_front：3着内馬の1角位置 − そのレース全体の1角位置の平均。マイナスほど前が有利。
    *_fit：その馬が有利な側にいるほどプラス（枠は今回の馬番、脚質は過去5走の位置取り）。
    """
    obs = (df["_obs"] == 1) & df["finish_pos"].notna()
    pos = (df["horse_no"].astype(float) - 1) / (df["field_size"].astype(float) - 1).clip(lower=1)
    top = obs & (df["finish_pos"] <= 3)
    race = pd.DataFrame({
        "race_id": df["race_id"], "date": df["date"], "venue_code": df["venue_code"],
        "surface": df["surface"], "race_no": df["race_no"],
        "fr": pos.where(top), "ep_top": df["early_pos"].where(top), "ep_all": df["early_pos"].where(obs),
    }).groupby("race_id", as_index=False).agg(
        date=("date", "first"), venue_code=("venue_code", "first"), surface=("surface", "first"),
        race_no=("race_no", "first"), fr=("fr", "mean"), ep_top=("ep_top", "mean"), ep_all=("ep_all", "mean"))
    race["b_frame"] = race["fr"] - 0.5
    race["b_front"] = race["ep_top"] - race["ep_all"]
    race["has"] = race["b_frame"].notna().astype(int)
    race = race.sort_values(["date", "venue_code", "surface", "race_no"])
    g = race.groupby(["date", "venue_code", "surface"], sort=False)
    # それより前のRだけの累計（自分のレースは含めない）
    for c in ("b_frame", "b_front"):
        s = race[c].fillna(0)
        n = race[c].notna().astype(int)
        cs = s.groupby([race["date"], race["venue_code"], race["surface"]]).cumsum() - s
        cn = n.groupby([race["date"], race["venue_code"], race["surface"]]).cumsum() - n
        race["cum_" + c] = (cs / cn).where(cn > 0)
    race["bias_n"] = g["has"].cumsum() - race["has"]
    m = df[["race_id"]].merge(race[["race_id", "bias_n", "cum_b_frame", "cum_b_front"]], on="race_id", how="left")
    df["bias_n"] = m["bias_n"].to_numpy()
    # 先行レースが少ないときは0側に縮める（1レースだけで決めつけない）
    shrink = (df["bias_n"] / (df["bias_n"] + 2)).fillna(0)
    df["bias_frame"] = (m["cum_b_frame"].to_numpy() * shrink)
    df["bias_front"] = (m["cum_b_front"].to_numpy() * shrink)
    df["bias_frame_fit"] = (pos - 0.5) * df["bias_frame"]
    df["bias_front_fit"] = df["rel_early_pos"] * df["bias_front"]
    return df


# ------------------------------------------------------------------ 2. 自作スピード指数
SPEED2_FEATURES = ["h_spd2_last", "h_spd2_mean3", "h_spd2_best5", "rel_spd2_best5",
                   "race_level", "h_level_mean3", "h_spd2_vs_level"]


def add_speed2(df: pd.DataFrame, kg_per_point: float = 1.0) -> pd.DataFrame:
    """既存の speed_fig（標準タイム・距離・馬場差で補正済み）に斤量補正を足し、レースレベルも出す。

    斤量：55kg を基準に 1kg ＝ 1ポイント（指数10ポイント＝1000mあたり1秒）。
    レースレベル：出走馬の「過去5走のベスト指数」の平均（強いメンバーと走ったか）。
    """
    df["spd2"] = df["speed_fig"] + (df["weight_carried"].astype(float) - 55.0) * kg_per_point
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)["spd2"]
    df["h_spd2_last"] = g.shift(1)
    df["h_spd2_mean3"] = _past(g, 3, "mean")
    df["h_spd2_best5"] = _past(g, 5, "max")
    df = df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)
    gr = df.groupby("race_id")["h_spd2_best5"]
    df["rel_spd2_best5"] = df["h_spd2_best5"] - gr.transform("mean")
    df["race_level"] = gr.transform("mean")
    # 馬が過去に走ったレースのレベル、と「その時の指数 − レースレベル」
    df["_lvl_gap"] = df["spd2"] - df["race_level"]
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)
    df["h_level_mean3"] = _past(g["race_level"], 3, "mean")
    df["h_spd2_vs_level"] = _past(g["_lvl_gap"], 3, "mean")
    return df.drop(columns=["_lvl_gap"]).sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


# ------------------------------------------------------------------ 3. 不利・出遅れ（代わりの指標）
TROUBLE_FEATURES = ["prev_slow_start", "prev_unlucky", "prev_stopped", "h_trouble_rate5", "prev_pos_drop"]


def add_trouble_flags(df: pd.DataFrame) -> pd.DataFrame:
    """レース結果の備考（出遅れ・不利）は手元のデータに無いため、通過順位などから推定する。

    出遅れ（推定）：1角の位置がその馬のいつもの位置より大きく後ろ（頭数比で0.35以上）
    不発（推定）：上がり3Fが上位25%なのに着順が下半分（追い込んで届かず＝前が詰まった等）
    競走中止：finish_status が中止
    いずれも「前走」の値と、過去5走での割合を使う。
    """
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)
    usual = _past(g["early_pos"], 5, "mean")
    obs = df["_obs"] == 1
    slow = ((df["early_pos"] - usual) >= 0.35).astype(float).where(obs & df["early_pos"].notna() & usual.notna())
    unlucky = ((df["last3f_rank"] <= 0.25) & (df["finish_ratio"] >= 0.5)).astype(float) \
        .where(obs & df["last3f_rank"].notna() & df["finish_ratio"].notna())
    stopped = (df["finish_status"].fillna("") == "中止").astype(float).where(obs)
    drop = (df["late_pos"] - df["early_pos"]).where(obs)  # プラスほど道中で位置を下げた
    df["_slow"], df["_unl"], df["_stop"], df["_drop"] = slow, unlucky, stopped, drop
    g = df.groupby("horse_id", sort=False)
    df["prev_slow_start"] = g["_slow"].shift(1)
    df["prev_unlucky"] = g["_unl"].shift(1)
    df["prev_stopped"] = g["_stop"].shift(1)
    df["prev_pos_drop"] = g["_drop"].shift(1)
    df["_any"] = df[["_slow", "_unl", "_stop"]].max(axis=1)
    df["h_trouble_rate5"] = _past(df.groupby("horse_id", sort=False)["_any"], 5, "mean")
    df = df.drop(columns=["_slow", "_unl", "_stop", "_drop", "_any"])
    return df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


# ------------------------------------------------------------------ 4. 展開との相性
PACE_FEATURES = ["pace_front_share", "race_early_mean", "course_front_adv", "style_x_pace", "style_x_course"]


def add_pace_fit(df: pd.DataFrame) -> pd.DataFrame:
    """予想ペース（前に行きたい馬の多さ）と各馬の脚質の組み合わせ。

    pace_front_share：前に行きたい馬の割合（多いほどハイペース予想）
    course_front_adv：このコース（場・馬場・距離）で、前日までに「1角で前（上位1/3）の馬」の
                     複勝率が全体よりどれだけ高いか
    style_x_pace：前に行く馬ほど、ハイペース予想でマイナス（前がつぶれる）
    style_x_course：前に行く馬ほど、前有利のコースでプラス
    """
    front = ((df["h_nige_rate"] >= 0.3) | (df["h_early_pos_mean5"] <= 0.15)).astype(float)
    df["pace_front_share"] = front.groupby(df["race_id"]).transform("mean")
    df["race_early_mean"] = df.groupby("race_id")["h_early_pos_mean5"].transform("mean")
    # コースの前有利度（前日まで）
    obs = (df["_obs"] == 1) & df["early_pos"].notna()
    k = ["venue_code", "surface", "distance"]
    t = pd.DataFrame({c: df[c] for c in k + ["date"]})
    t["f"] = (obs & (df["early_pos"] <= 1 / 3)).astype(float)
    t["ft3"] = t["f"] * df["is_top3"].where(obs, 0)
    t["n"] = obs.astype(float)
    t["t3"] = df["is_top3"].where(obs, 0).astype(float)
    a = t.groupby(k + ["date"], observed=True)[["f", "ft3", "n", "t3"]].sum().reset_index().sort_values("date")
    gg = a.groupby(k, observed=True)
    for c in ("f", "ft3", "n", "t3"):
        a["c" + c] = gg[c].cumsum() - a[c]
    prior = 20.0
    base = a["ct3"] / a["cn"].where(a["cn"] > 0)
    rate_f = (a["cft3"] + prior * base.fillna(0.24)) / (a["cf"] + prior)
    a["course_front_adv"] = (rate_f - base).where(a["cn"] >= 50)
    m = df[k + ["date"]].merge(a[k + ["date", "course_front_adv"]], on=k + ["date"], how="left")
    df["course_front_adv"] = m["course_front_adv"].to_numpy()
    style = 0.5 - df["h_early_pos_mean5"]  # プラス＝前に行く馬
    df["style_x_pace"] = -style * (df["pace_front_share"] - 0.2)
    df["style_x_course"] = style * df["course_front_adv"]
    return df


EXPERIMENTS = {
    "bias": ("当日馬場バイアス（同日・同コースの先行Rから枠と脚質の有利度）", add_track_bias, BIAS_FEATURES),
    "speed2": ("自作スピード指数（馬場差・距離・斤量補正）＋レースレベル", add_speed2, SPEED2_FEATURES),
    "trouble": ("不利・出遅れフラグ（通過順位などからの推定。備考欄はデータに無い）", add_trouble_flags,
                TROUBLE_FEATURES),
    "pace": ("展開との相性（予想ペース×脚質、コースの前有利度×脚質）", add_pace_fit, PACE_FEATURES),
}


# ------------------------------------------------------------------ 比較用
NOISE_FEATURES = ["noise_1", "noise_2", "noise_3"]


def add_noise(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """意味の無い乱数の列。これで LogLoss がどれだけ動くか＝「偶然のぶれ」の目安。"""
    rng = np.random.default_rng(seed)
    for c in NOISE_FEATURES:
        df[c] = rng.normal(size=len(df))
    return df


def add_adopted(df: pd.DataFrame) -> pd.DataFrame:
    """単体で採用になったもの（当日馬場バイアス・不利出遅れ・展開）をまとめて足す。"""
    return add_pace_fit(add_trouble_flags(add_track_bias(df)))


EXPERIMENTS["noise"] = ("比較用：乱数の列（偶然のぶれの大きさを見る）", add_noise, NOISE_FEATURES)
EXPERIMENTS["adopted"] = ("採用3つをまとめて（馬場バイアス＋不利出遅れ＋展開）", add_adopted,
                          BIAS_FEATURES + TROUBLE_FEATURES + PACE_FEATURES)


# ------------------------------------------------------------------ 5. 乗り替わりの質（騎手の格上げ・格下げ）
JOCKEY_UP_FEATURES = ["jockey_up_top3", "jockey_up_win", "jockey_up_changed"]


def add_jockey_up(df: pd.DataFrame) -> pd.DataFrame:
    """今回の騎手の成績（前日まで）− 前走の騎手の、前走時点の成績。乗り替わりで上手い騎手に替わったか。"""
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)
    df["jockey_up_top3"] = df["j_top3_rate"] - g["j_top3_rate"].shift(1)
    df["jockey_up_win"] = df["j_win_rate"] - g["j_win_rate"].shift(1)
    df["jockey_up_changed"] = df["jockey_up_top3"].where(df["jockey_id"] != g["jockey_id"].shift(1), 0.0)
    return df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


# ------------------------------------------------------------------ 6. 前走の人気と着順のずれ
SURPRISE_FEATURES = ["prev_pop_gap", "pop_gap_mean3", "prev_log_odds", "prev_beat_market"]


def add_prev_surprise(df: pd.DataFrame) -> pd.DataFrame:
    """前走で人気より走った（プラス）か走らなかった（マイナス）か。市場は前走の着順に引っぱられやすい、という仮説。

    pop_gap = 人気の位置（人気/頭数）− 着順の位置（着順/頭数）
    prev_beat_market = 前走の「勝ったか − 単勝オッズから出した勝率」
    """
    fs = df["field_size"].astype(float).clip(lower=1)
    obs = (df["_obs"] == 1) & df["finish_pos"].notna()
    gap = (df["popularity"].astype(float) / fs - df["finish_pos"].astype(float) / fs).where(obs)
    p = (0.8 / df["odds_win"].astype(float)).where(df["odds_win"] > 0)
    beat = (df["is_win"].astype(float) - p).where(obs)
    df["_gap"], df["_lo"], df["_beat"] = gap, np.log(df["odds_win"].astype(float).where(df["odds_win"] > 0)), beat
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)
    df["prev_pop_gap"] = g["_gap"].shift(1)
    df["pop_gap_mean3"] = _past(g["_gap"], 3, "mean")
    df["prev_log_odds"] = g["_lo"].shift(1)
    df["prev_beat_market"] = g["_beat"].shift(1)
    df = df.drop(columns=["_gap", "_lo", "_beat"])
    return df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


# ------------------------------------------------------------------ 7. ベスト体重との差
WEIGHT_FEATURES = ["wt_vs_good", "wt_vs_max", "wt_vs_min", "wt_diff_abs"]


def add_weight_best(df: pd.DataFrame) -> pd.DataFrame:
    """今回の馬体重 − 過去に3着以内だったときの平均体重（好走体重）。過去の最大・最小体重との差も。"""
    w = df["horse_weight"].astype(float).where(df["horse_weight"].astype(float).between(300, 700))
    df["_w"] = w
    df["_wg"] = w.where(df["is_top3"] == 1)
    df = df.sort_values(["horse_id", "date", "race_id"])
    g = df.groupby("horse_id", sort=False)
    s = g["_wg"].transform(lambda x: x.shift(1).expanding().mean())
    df["wt_vs_good"] = df["_w"] - s
    df["wt_vs_max"] = df["_w"] - g["_w"].transform(lambda x: x.shift(1).expanding().max())
    df["wt_vs_min"] = df["_w"] - g["_w"].transform(lambda x: x.shift(1).expanding().min())
    df["wt_diff_abs"] = df["weight_diff"].astype(float).abs()
    df = df.drop(columns=["_w", "_wg"])
    return df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


# ------------------------------------------------------------------ 8. 休み明け何走目
LAYOFF_FEATURES = ["runs_since_layoff", "prev_layoff_days", "second_after_layoff"]


def add_layoff(df: pd.DataFrame, gap: int = 70) -> pd.DataFrame:
    """休み（gap 日以上）明けから何走目か（休み明け初戦＝1）。「叩き2走目」が良いという通説を確かめる。"""
    df = df.sort_values(["horse_id", "date", "race_id"])
    d = df["days_since_prev"].astype(float)
    brk = (d.isna() | (d >= gap)).astype(int)
    blk = brk.groupby(df["horse_id"], sort=False).cumsum()
    df["runs_since_layoff"] = df.groupby([df["horse_id"], blk], sort=False).cumcount() + 1
    df["prev_layoff_days"] = df.groupby("horse_id", sort=False)["days_since_prev"].shift(1).astype(float)
    df["second_after_layoff"] = ((df["runs_since_layoff"] == 2) & (df["prev_layoff_days"] >= gap)).astype(float)
    return df.sort_values(["date", "race_id", "horse_no"]).reset_index(drop=True)


# ------------------------------------------------------------------ 9. 遠征（東西の所属と競馬場）
TRAVEL_FEATURES = ["is_travel", "is_local_venue", "trainer_travel_top3"]
_EAST = {"01", "02", "03", "04", "05", "06"}  # 札幌・函館・福島・新潟・東京・中山（関東側）


def add_travel(df: pd.DataFrame) -> pd.DataFrame:
    """美浦の馬が関西・中京・小倉で、栗東の馬が関東・北で走るか（遠征）。北海道・小倉は滞在の多い場。
    trainer_travel_top3：その調教師の遠征時の複勝率（前日までの累計、少数は全体の値に縮める）。
    """
    aff = df["trainer_affiliation"].fillna("")
    east_v = df["venue_code"].astype(str).isin(_EAST)
    travel = ((aff.str.contains("美浦") & ~east_v) | (aff.str.contains("栗東") & east_v))
    df["is_travel"] = travel.astype(float).where(aff.str.contains("美浦|栗東"))
    df["is_local_venue"] = df["venue_code"].astype(str).isin({"01", "02", "10"}).astype(float)
    obs = (df["_obs"] == 1)
    t = pd.DataFrame({"trainer_id": df["trainer_id"], "date": df["date"],
                      "n": (obs & travel).astype(float), "t3": (obs & travel).astype(float) * df["is_top3"].fillna(0)})
    a = t.groupby(["trainer_id", "date"]).sum().reset_index().sort_values("date")
    gg = a.groupby("trainer_id")
    a["cn"], a["ct3"] = gg["n"].cumsum() - a["n"], gg["t3"].cumsum() - a["t3"]
    a["trainer_travel_top3"] = (a["ct3"] + 10 * 0.21) / (a["cn"] + 10)
    m = df[["trainer_id", "date"]].merge(a[["trainer_id", "date", "trainer_travel_top3"]], on=["trainer_id", "date"],
                                         how="left")
    df["trainer_travel_top3"] = m["trainer_travel_top3"].to_numpy() * df["is_travel"]
    return df


EXPERIMENTS["jockey_up"] = ("乗り替わりの質（今回の騎手の成績 − 前走の騎手の成績）", add_jockey_up, JOCKEY_UP_FEATURES)
EXPERIMENTS["surprise"] = ("前走の人気と着順のずれ（市場が前走着順に引っぱられる仮説）", add_prev_surprise,
                           SURPRISE_FEATURES)
EXPERIMENTS["weight"] = ("ベスト体重との差（好走時の平均体重・過去の最大最小との差）", add_weight_best, WEIGHT_FEATURES)
EXPERIMENTS["layoff"] = ("休み明け何走目（叩き2走目の通説）", add_layoff, LAYOFF_FEATURES)
EXPERIMENTS["travel"] = ("遠征（美浦・栗東の所属と競馬場、調教師の遠征成績）", add_travel, TRAVEL_FEATURES)


# ------------------------------------------------------------------ 10. ニュース（重賞のみ。keiba/news.py が集めた news/features/*.csv）
NEWS_FEATURES = ["news_n_articles", "news_tone", "news_pos", "news_neg", "news_oikiri"]
_OIKIRI = {"S": 4, "G": 4, "A": 3, "B": 2, "C": 1, "D": 0}  # G はスポーツ報知の最高評価


def add_news(df: pd.DataFrame) -> pd.DataFrame:
    """重賞の出走馬のニュース（直前の金曜21時までの記事）の件数・好材料/不安材料の語数・追い切り評価。
    ニュースを集めていないレースは欠損（NaN）のまま。"""
    from .news import load_features
    nf = load_features()
    if nf.empty:
        for c in NEWS_FEATURES:
            df[c] = np.nan
        return df
    nf = nf.astype({"race_id": str, "horse_id": str}).drop_duplicates(["race_id", "horse_id"], keep="last")
    nf = pd.DataFrame({
        "race_id": nf["race_id"], "horse_id": nf["horse_id"],
        "news_n_articles": nf["n_articles"].astype(float), "news_tone": nf["tone"].astype(float),
        "news_pos": nf["n_pos"].astype(float), "news_neg": nf["n_neg"].astype(float),
        "news_oikiri": nf["追い切り評価"].astype(str).str.strip().str.upper().map(_OIKIRI),
    })
    df = df.drop(columns=[c for c in NEWS_FEATURES if c in df], errors="ignore")
    return df.astype({"race_id": str, "horse_id": str}).merge(nf, on=["race_id", "horse_id"], how="left")


EXPERIMENTS["news"] = ("ニュース（重賞のみ：記事数・好材料/不安材料・追い切り評価）", add_news, NEWS_FEATURES)
