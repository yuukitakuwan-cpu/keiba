"""レース予想の出力（メイン機能）。

入力：日付・競馬場・R番号
出力：
 1. 展開予想（ペース・隊列・有利な脚質と枠）
 2. 各馬の評価（推定勝率・複勝率・印・根拠）
 3. 回収率重視の買い目（期待値・1/4ケリー配分・見送り判断）
 4. 荒れ度（0〜100）と穴馬候補
"""
from __future__ import annotations

import datetime as dt
import logging
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import db
from .betting import BetConfig, allocate, candidates, combo_probs, market_win_bets, odds_from_rows
from .collect import Collector
from .config import load_config
from .constants import CLASS_RANK, VENUE_CODE_BY_NAME, VENUES
from .features import add_derived, load_base, load_raw
from .extra_features import add_training_features, load_trainings
from .model import ModelBundle, blend_with_market, build_features, load_current, market_win_rule, order_score
from .stats import summarize, upset_rate

log = logging.getLogger(__name__)

MARKS = ["◎", "○", "▲", "△", "△"]
LIVE_ODDS_TYPES = (1, 2, 4, 5, 7)


@dataclass
class RacePrediction:
    race: dict
    table: pd.DataFrame  # 各馬の評価
    pace: dict
    bets: pd.DataFrame
    bet_summary: dict
    upset: dict
    odds_status: str
    notes: list[str] = field(default_factory=list)


# ------------------------------------------------------------------ 入力の準備
def find_race_id(col: Collector, date: str, venue: str, race_no: int) -> str:
    code = venue if venue in VENUES else VENUE_CODE_BY_NAME.get(venue)
    if code is None:
        raise ValueError(f"競馬場が分かりません: {venue}")
    # 過去のレースならDBから
    df = db.read_sql(col.engine, "SELECT race_id FROM races WHERE date=:d AND venue_code=:v AND race_no=:r",
                     {"d": date, "v": code, "r": int(race_no)})
    if len(df):
        return df["race_id"].iloc[0]
    for rid in col.upcoming_race_ids(date):
        if rid[4:6] == code and int(rid[10:12]) == int(race_no):
            return rid
    raise ValueError(f"{date} {VENUES[code]} {race_no}R が見つかりません（開催日・場・R番号を確認してください）")


def _target_rows(engine, card: dict) -> pd.DataFrame:
    """出馬表 → BASE_SQL と同じ形の行（結果の列は空）。"""
    race = card["race"]
    ents = [e for e in card["entries"] if not e["cancelled"]]
    df = pd.DataFrame(ents)
    if df.empty:
        return df
    for k in ("date", "venue_code", "venue", "race_no", "race_name", "grade", "class_name", "class_code",
              "age_cond", "surface", "direction", "inout", "distance", "weather", "track_condition",
              "field_size"):
        df[k] = race.get(k)
    ids = "','".join(df["horse_id"].dropna())
    ped = db.read_sql(engine, f"SELECT p.*, h.breeder, h.origin, h.birth_date FROM horses h LEFT JOIN pedigrees p "
                              f"ON p.horse_id=h.horse_id WHERE h.horse_id IN ('{ids}')")
    df = df.merge(ped.drop(columns=["dam_id", "dam_name"], errors="ignore"), on="horse_id", how="left")
    jk = db.read_sql(engine, "SELECT jockey_id, name AS jockey_full, affiliation AS jockey_affiliation FROM jockeys")
    df = df.merge(jk, on="jockey_id", how="left")
    df["jockey_name"] = df["jockey_full"].fillna(df["jockey_name"])
    tr = db.read_sql(engine, "SELECT trainer_id, name AS trainer_full FROM trainers")
    df = df.merge(tr, on="trainer_id", how="left")
    df["trainer_name"] = df["trainer_full"].fillna(df["trainer_name"])
    for c in ("odds_win", "popularity", "finish_pos", "finish_status", "time_sec", "margin", "passing",
              "last3f", "prize", "pace_front3f", "pace_back3f"):
        df[c] = np.nan
    df["finish_status"] = None
    df["_obs"] = 0
    return df.drop(columns=["jockey_full", "trainer_full", "cancelled"], errors="ignore")


TRACK_CONDITIONS = ("良", "稍重", "重", "不良")
TRACK_COLS = ("h_track_top3", "sire_track_top3")


def add_track_alternatives(tgt: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """予想するレースの各馬に、4つの馬場それぞれでの h_track_top3 / sire_track_top3 を付ける（列名 …@良 など）。

    式は model.build_features の _prior_rate と同じ：（前日までの3着内数 ＋ 事前数×全体の3着内率）÷（出走数 ＋ 事前数）。
    事前数は馬 2、父 30。
    """
    tgt = tgt.copy()
    gt = float(hist["is_top3"].mean()) if len(hist) else 0.24
    for key, col, prior in (("horse_id", "h_track_top3", 2.0), ("sire_id", "sire_track_top3", 30.0)):
        if key not in hist or key not in tgt:
            continue
        a = hist.groupby([key, "track_condition"], observed=True)["is_top3"].agg(["size", "sum"])
        for c in TRACK_CONDITIONS:
            sub = a.xs(c, level="track_condition") if c in a.index.get_level_values(1) else a.iloc[0:0]
            n = tgt[key].map(sub["size"]).fillna(0.0)
            t3 = tgt[key].map(sub["sum"]).fillna(0.0)
            v = (t3 + prior * gt) / (n + prior)
            tgt[f"{col}@{c}"] = v.where(tgt[key].notna())
    return tgt


class Predictor:
    """履歴データを1回だけ読み込んで、複数レースの予想に使い回す。"""

    def __init__(self, cfg: dict | None = None, model: ModelBundle | None = None,
                 collector: Collector | None = None, fetch_missing_horses: bool = True):
        self.cfg = cfg or load_config()
        self.col = collector or Collector(self.cfg)
        self.engine = self.col.engine
        self.model = model or load_current(self.cfg)
        if self.model is None:
            raise RuntimeError("学習済みモデルがありません。先に `python -m keiba train` を実行してください。")
        self.fetch_missing_horses = fetch_missing_horses
        self._history: pd.DataFrame | None = None
        self._raw: pd.DataFrame | None = None
        # 過去データから作る小さな集計（コース別の履歴・波乱率）。その日の分は保存して、オッズ更新で使い回す
        self.ctx: dict = {"course": {}, "surf_upset": None, "class_upset": {}}
        self.lazy_reserve = False
        self._cur_date: str | None = None
        self._reserve_pending: float | None = None

    @property
    def history(self) -> pd.DataFrame:
        if self._history is None:
            h = load_base(self.engine, start=self.history_since, with_payouts=True)
            self._history = h[h["surface"] != "障害"]
        return self._history

    def _ensure_horses(self, card: dict) -> None:
        if not self.fetch_missing_horses:
            return
        ids = [e["horse_id"] for e in card["entries"] if e["horse_id"]]
        q = "','".join(ids)
        have = set(db.read_sql(self.engine, f"SELECT horse_id FROM horses WHERE detail_fetched IN (1, true) "
                                            f"AND horse_id IN ('{q}')")["horse_id"]) if ids else set()
        missing = [i for i in ids if i not in have]
        if missing:
            with self.engine.begin() as c:
                db.upsert(c, db.horses, [{"horse_id": e["horse_id"], "name": e["horse_name"]}
                                         for e in card["entries"] if e["horse_id"] in missing],
                          keep_existing=("name",))
            self.col.collect_horse_details(horse_ids=missing)

    @property
    def alpha(self) -> float:
        """モデルと市場を合成する比率（1 ならモデルだけ）。"""
        a = self.cfg.get("betting", {}).get("market_alpha", "auto")
        if isinstance(a, (int, float)):
            return float(a)
        return float(self.model.meta.get("market_alpha", 0.5))

    @property
    def history_since(self) -> str | None:
        """予想のときに読む過去データの開始日。2000年からの全データだと1レース数分かかるため絞る。
        今走る馬の戦績はこの期間に収まる（騎手・血統の累計成績だけ少し短くなる）。"""
        return (self.cfg.get("predict", {}) or {}).get("history_since", "2012-01-01")

    @property
    def strategy(self) -> str:
        """買い目の決め方：market_win（オッズ入りモデルで単勝）/ kelly（全券種を1/4ケリーで配分）。"""
        return str(self.cfg.get("betting", {}).get("strategy", "market_win"))

    @property
    def raw(self) -> pd.DataFrame:
        if self._raw is None:
            r = load_raw(self.engine, start=self.history_since)
            self._raw = r[r["surface"] != "障害"]
        return self._raw

    def predict_cards(self, cards: list[dict]) -> pd.DataFrame:
        """複数の出馬表をまとめて特徴量化して予測する（返り値は特徴量つきの行）。"""
        for card in cards:
            self._ensure_horses(card)
        targets = pd.concat([_target_rows(self.engine, c) for c in cards], ignore_index=True)
        if targets.empty:
            return targets
        target_ids = set(targets["race_id"])
        hist = self.raw[~self.raw["race_id"].isin(target_ids)].assign(_obs=1)
        cols = list(dict.fromkeys(list(hist.columns)))
        targets = targets.reindex(columns=cols)
        targets["_obs"] = 0
        allrows = pd.concat([hist, targets], ignore_index=True)
        allrows["_obs"] = allrows["_obs"].astype(int)
        feat = build_features(add_derived(allrows))
        tgt = feat[feat["race_id"].isin(target_ids)].copy()
        # 馬場状態が発表前でも、あとで発表された馬場に差し替えられるように、4つの馬場それぞれでの
        # 「その馬の馬場別成績」「父の馬場別成績」を用意しておく（build_features と同じ式・同じ平滑化）
        tgt = add_track_alternatives(tgt, feat[(feat["_obs"] == 1) & (feat["date"] < tgt["date"].min())])
        del feat
        # 調教は予想するレースの分だけ（直近60日あれば足りる。全期間だと数分かかる）
        since = (tgt["date"].min() - pd.Timedelta(days=70)).strftime("%Y-%m-%d")
        tgt = add_training_features(tgt, load_trainings(self.engine, start=since))
        pred = self.model.predict(tgt)
        tgt["p_win"] = pred["p_win"].to_numpy()
        tgt["p_top3"] = pred["p_top3"].to_numpy()
        tgt["score"] = pred["score"].to_numpy()
        return tgt

    def set_track(self, feat: pd.DataFrame, track: dict[str, str]) -> pd.DataFrame:
        """発表された馬場状態（{race_id: 良/稍重/重/不良}）を特徴量に入れ、そのレースの予想を計算し直す。"""
        ids = [r for r, c in track.items() if c in TRACK_CONDITIONS]
        if not ids or feat.empty:
            return feat
        feat = feat.copy()
        m = feat["race_id"].isin(ids)
        cond = feat.loc[m, "race_id"].map(track)
        feat.loc[m, "track_condition"] = cond
        for col in TRACK_COLS:
            alt = [f"{col}@{c}" for c in TRACK_CONDITIONS]
            if all(a in feat for a in alt):
                vals = [feat.loc[i, f"{col}@{c}"] for i, c in zip(cond.index, cond)]
                feat.loc[m, col] = vals
        pred = self.model.predict(feat[m])
        feat.loc[m, "p_win"] = pred["p_win"].to_numpy()
        feat.loc[m, "p_top3"] = pred["p_top3"].to_numpy()
        feat.loc[m, "score"] = pred["score"].to_numpy()
        return feat

    # -------------------------------------------------------------- 1レース
    def predict_race(self, date: str, venue: str, race_no: int, budget: float = 10000,
                     live_odds: bool = True, card: dict | None = None,
                     odds_rows: pd.DataFrame | None = None) -> RacePrediction:
        race_id = find_race_id(self.col, date, venue, race_no)
        card = card or self.col.fetch_racecard(race_id, date)
        if not card["entries"]:
            raise ValueError("枠順（馬番）がまだ発表されていないため予想できません。発表後にもう一度試してください。")
        feat = self.predict_cards([card])
        return self.explain(card, feat, budget, live_odds, odds_rows)

    def explain(self, card: dict, feat: pd.DataFrame, budget: float = 10000, live_odds: bool = True,
                odds_rows: pd.DataFrame | None = None) -> RacePrediction:
        race = card["race"]
        race_id = race["race_id"]
        self._cur_date = race.get("date")
        rows = feat[feat["race_id"] == race_id].sort_values("horse_no").copy()
        notes = []

        # オッズ
        if odds_rows is None and live_odds:
            # 単勝だけで買う設定なら単勝オッズだけ取る（1レース数秒。5券種だと15秒以上かかる）
            types = (1,) if self.strategy == "market_win" else LIVE_ODDS_TYPES
            odds_rows = pd.DataFrame(self.col.fetch_odds(race_id, types, cache=False, date=race.get("date")))
        odds_status = "なし"
        mk: dict = {}
        if odds_rows is not None and len(odds_rows):
            st = str(odds_rows["status"].iloc[0])
            odds_status = {"yoso": "予想オッズ（発売前）", "middle": "発売中のオッズ", "result": "確定オッズ"}.get(st, st)
            if "official_datetime" in odds_rows and odds_rows["official_datetime"].notna().any():
                odds_status += f"（{str(odds_rows['official_datetime'].dropna().iloc[0])[5:16]} 時点）"
            mk = odds_from_rows(odds_rows)
            n_runners = sum(1 for e in card["entries"] if not e.get("cancelled"))
            n_valid = len(mk.get("単勝", {}))
            if st == "yoso" or (n_runners and n_valid < 0.8 * n_runners):
                # 発売直後で票の入っていない馬が多い → オッズが当てにならないので使わない
                notes.append(f"オッズに票が入っていない馬が多い（{n_valid}/{n_runners}頭）ため、"
                             "オッズを使わずに予想しました。買い目は発売が進んでから（当日朝以降）もう一度予想してください。")
                odds_status += "・不安定のため不使用"
                mk = {}
        win_odds = mk.get("単勝", {})
        rows["odds_win"] = rows["horse_no"].map(lambda n: win_odds.get(str(int(n))))
        if win_odds:
            r = pd.Series(win_odds).astype(float).rank(method="min")
            rows["popularity"] = rows["horse_no"].map(lambda n: r.get(str(int(n))))
        elif not notes:
            notes.append("オッズがまだ出ていないため、期待値と荒れ度の一部は計算できません。")

        # 買い目の判断には「モデル × 市場」の合成確率を使う（穴馬の過大評価を防ぐ）
        rows["p_win_model"] = rows["p_win"]
        if win_odds and rows["odds_win"].notna().sum() >= 2:
            rows["p_win_bet"] = blend_with_market(rows, "p_win", "odds_win", self.alpha).to_numpy()
        else:
            rows["p_win_bet"] = rows["p_win"]
        # オッズ入りモデル：全馬にオッズがあるときだけ使い、買い目用の勝率をこちらに置き換える
        use_mkt = self.strategy == "market_win" and self.model.has_market_model and bool(win_odds)
        if use_mkt:
            pm = self.model.predict_market(rows)
            use_mkt = bool(pm.notna().all())
            if use_mkt:
                rows["p_win_bet"] = pm.to_numpy()
            else:
                notes.append("オッズが出ていない馬がいるため、オッズ入りモデルの買い目は出していません。")
        pace = self.pace_forecast(rows, race)
        table = self.horse_table(rows, race)
        lam = self.cfg.get("betting", {}).get("harville_lambda")
        probs = combo_probs(rows[["horse_no", "p_win_bet", "p_top3"]].rename(columns={"p_win_bet": "p_win"}),
                            tuple(lam) if lam else None)
        bc = BetConfig.from_cfg(self.cfg)
        if self.strategy == "market_win":
            rule = market_win_rule(self.cfg)
            bets, reserve = (self._multi_bets(race_id, rows, odds_rows, live_odds) if use_mkt
                             else (market_win_bets([], [], []), []))
            reason = ("軸になる馬（単勝の期待値が高く、オッズ %g 倍以下）がいません" % rule["max_odds"]
                      if use_mkt else "オッズ入りモデルが使えない（オッズ未発表・モデル未学習）ため判断できません")
        else:
            cands = candidates(probs, mk, bc) if mk else candidates(probs, {}, bc)
            bets = allocate(cands, budget, bc)
            reason = ("期待値が基準（%.2f）を超える買い目がありません" % bc.min_ev
                      if mk else "使えるオッズが無いため判断できません")
        if bets.empty:
            summary = {"判断": "見送り推奨", "理由": reason}
        else:
            ev = (bets["期待値"] * bets["金額"]).sum() / bets["金額"].sum()
            summary = {"判断": "購入候補あり", "合計金額": int(bets["金額"].sum()), "点数": int(len(bets)),
                       "平均期待値": round(float(ev), 2)}
        summary["basis"] = "market" if (self.strategy == "market_win" and use_mkt) else "blend"
        if self.strategy == "market_win" and use_mkt:
            summary["reserve"] = reserve
            if self._reserve_pending is not None:
                summary["reserve_pending"] = self._reserve_pending
        upset = self.upset_score(rows, race, pace)
        return RacePrediction(race, table, pace, bets, summary, upset, odds_status, notes)

    # -------------------------------------------------------------- 展開
    @property
    def bet_types(self) -> tuple:
        """買う券種（config の betting.bet_types。既定は単勝・複勝・ワイド・三連複）。"""
        from .multibet import BET_TYPES
        t = (self.cfg.get("betting", {}) or {}).get("bet_types")
        return tuple(x for x in (t or BET_TYPES) if x in BET_TYPES)

    @property
    def reserve_type(self) -> str | None:
        """準候補の券種（config の betting.day_plan.reserve_type。補わない設定なら None）。"""
        from .multibet import RESERVE, RESERVE_TYPES
        dp = (self.cfg.get("betting", {}) or {}).get("day_plan", {}) or {}
        if int(dp.get("min_per_day", 3)) <= 0:
            return None
        t = dp.get("reserve_type", RESERVE["券種"])
        return t if t in RESERVE_TYPES else RESERVE["券種"]

    def _multi_bets(self, race_id: str, rows: pd.DataFrame, odds_rows: pd.DataFrame | None,
                    live_odds: bool) -> tuple[pd.DataFrame, list[dict]]:
        """単勝の期待値が高い馬（軸）から、単勝・複勝・ワイド・三連複の買い目を作る（keiba.multibet）。
        2つめの返り値は準候補の元（複勝。1日の買い候補が少ない日に足す）。

        複勝・ワイド・三連複のオッズは、軸（または準候補）の候補がいるレースだけ取りに行く（取得の回数を減らすため）。
        """
        from .multibet import RESERVE, RULES, race_bets, reserve_bets
        rules = {k: v for k, v in RULES.items() if k in self.bet_types}
        cols = ["券種", "買い目", "軸", "推定確率", "オッズ", "期待値", "ケリー", "金額"]
        if not rules:
            return pd.DataFrame(columns=cols), []
        g = pd.DataFrame({"horse_no": rows["horse_no"].astype(int).to_numpy(), "p_is_win": rows["p_win_bet"].to_numpy(),
                          "p_is_top3": rows["p_top3"].to_numpy(), "odds_win": rows["odds_win"].astype(float).to_numpy(),
                          "popularity": rows["popularity"].to_numpy()})
        rtype = self.reserve_type
        self._reserve_pending = None
        low = min([r["axis_ev"] for r in rules.values()] + ([RESERVE["axis_ev"]] if rtype else []))
        ok = (g["odds_win"] <= 20) & (g["p_is_win"] >= 0.05)
        best = float((g["p_is_win"] * g["odds_win"])[ok].max()) if ok.any() else 0.0
        odds: dict = {}
        if best >= low:
            # 取りに行くのは、軸の期待値から見て買い目が出うる券種だけ（1券種＝1回の取得、約3秒）
            # lazy_reserve（1日分をまとめて予想するとき）は、準候補だけに要る券種はここでは取らない。
            # 1日の買い候補が足りないと分かってから、見込みの高いレースだけ取る（keiba.weekly._fill_reserves）
            def wanted(bt):
                return ((bt in rules and best >= rules[bt]["axis_ev"])
                        or (not self.lazy_reserve and bt == rtype and best >= RESERVE["axis_ev"]))
            have = set(odds_rows["bet_type"]) if odds_rows is not None and len(odds_rows) else set()
            need = [t for t, bt in ((2, "複勝"), (5, "ワイド"), (7, "三連複")) if wanted(bt) and bt not in have]
            extra = (pd.DataFrame(self.col.fetch_odds(race_id, need, cache=False, date=self._cur_date))
                     if (need and live_odds) else None)
            parts = [x for x in (odds_rows, extra) if x is not None and len(x)]
            if parts:
                for bt, m in odds_from_rows(pd.concat(parts, ignore_index=True)).items():
                    odds.update({(bt, c): v for c, v in m.items()})
        reserve = [{**x, "推定確率": x.pop("確率")} for x in reserve_bets(g, odds, rtype)] if rtype else []
        self._reserve_pending = (best if (rtype and rtype != "単勝" and best >= RESERVE["axis_ev"]
                                          and not any(k[0] == rtype for k in odds)) else None)
        b = pd.DataFrame(race_bets(g, odds, rules)).rename(columns={"確率": "推定確率"})
        if b.empty:
            return pd.DataFrame(columns=cols), reserve
        b["金額"] = int(market_win_rule(self.cfg)["stake"])
        order = {k: i for i, k in enumerate(rules)}
        b = b.sort_values(["券種", "期待値"], key=lambda s: s.map(order) if s.name == "券種" else -s)[cols]
        return b.reset_index(drop=True), reserve

    def course_history(self, race: dict) -> pd.DataFrame:
        key = (race["venue_code"], race["surface"], race["distance"])
        if key not in self.ctx["course"]:
            h = self.history
            self.ctx["course"][key] = h[(h["venue_code"] == key[0]) & (h["surface"] == key[1]) &
                                        (h["distance"] == key[2])]
        return self.ctx["course"][key]

    def pace_forecast(self, rows: pd.DataFrame, race: dict) -> dict:
        r = rows.copy()
        r["前に行く度"] = r["h_early_pos_mean5"]
        nige = r[(r["h_nige_rate"] >= 0.3)]
        front = r[(r["h_early_pos_mean5"] <= 0.25) | (r["h_nige_rate"] >= 0.3)]
        n_front = len(front)
        if len(nige) >= 2 or n_front >= max(4, len(r) // 3):
            pace = "ハイ"
        elif len(nige) == 0 and n_front <= 2:
            pace = "スロー"
        else:
            pace = "ミドル"
        known = r.dropna(subset=["前に行く度"]).sort_values(["前に行く度", "h_nige_rate"],
                                                            ascending=[True, False])
        unknown = r[r["前に行く度"].isna()]

        def names(df):
            return [f"{int(n)} {nm}" for n, nm in zip(df["horse_no"], df["horse_name"])]

        k = len(known)
        groups = {
            "先頭": names(known.head(1)),
            "好位": names(known.iloc[1:max(2, math.ceil(k / 3))]),
            "中団": names(known.iloc[max(2, math.ceil(k / 3)):max(3, math.ceil(k * 2 / 3))]),
            "後方": names(known.iloc[max(3, math.ceil(k * 2 / 3)):]),
            "データなし": names(unknown),
        }
        ch = self.course_history(race)
        fav_style = fav_frame = None
        course_stats = {}
        if len(ch) >= 30:
            st = summarize(ch, ["style"]).set_index("style")
            if len(st):
                fav_style = st["複勝率"].idxmax()
                course_stats["脚質別"] = st[["出走数", "勝率", "複勝率", "単勝回収率", "複勝回収率"]]
            ch2 = ch.assign(枠=np.where(ch["frame_no"] <= 4, "内枠(1-4)", "外枠(5-8)"))
            fr = summarize(ch2, ["枠"]).set_index("枠")
            if len(fr):
                fav_frame = fr["複勝率"].idxmax()
                course_stats["枠別"] = fr[["出走数", "勝率", "複勝率", "単勝回収率", "複勝回収率"]]
        n_races = int(ch["race_id"].nunique()) if len(ch) else 0
        comment = {
            "ハイ": "逃げ・先行したい馬が多く、前が速くなりそう。差し・追込に向く流れ。",
            "ミドル": "極端な流れにはなりにくそう。",
            "スロー": "行きたい馬が少なく、ゆったりした流れになりそう。前に行く馬が有利。",
        }[pace]
        return {
            "ペース": pace,
            "コメント": comment,
            "逃げ候補": names(nige.sort_values("h_nige_rate", ascending=False)) or names(known.head(1)),
            "先行候補": names(front[~front.index.isin(nige.index)]),
            "隊列": groups,
            "有利な脚質": fav_style,
            "有利な枠": fav_frame,
            "コース過去レース数": n_races,
            "コース成績": course_stats,
        }

    # -------------------------------------------------------------- 各馬
    def horse_table(self, rows: pd.DataFrame, race: dict) -> pd.DataFrame:
        # 予想着順（ランキングモデルの点数順。無ければ勝率順）で上から ◎○▲△△
        r = rows.copy()
        if "score" in r.columns and r["score"].notna().all():
            w = float((self.cfg.get("model", {}).get("rank", {}) or {}).get("market_weight", 0.6))
            r["_order"] = order_score(r, "score", "odds_win", w).to_numpy()
        else:
            r["_order"] = r["p_win"]
        r = r.sort_values(["_order", "p_win"], ascending=False)
        r["予想着順"] = np.arange(1, len(r) + 1)
        r["印"] = ""
        r.iloc[:len(MARKS), r.columns.get_loc("印")] = MARKS[:len(r)]
        r["根拠"] = [self.comment(x, rows, race) for _, x in r.iterrows()]
        r["期待値(単)"] = r["p_win_bet"] * r["odds_win"]
        out = r[["予想着順", "印", "horse_no", "frame_no", "horse_name", "jockey_name", "p_win", "p_top3", "odds_win",
                 "popularity", "p_win_bet", "期待値(単)", "根拠"]].rename(columns={
                     "horse_no": "馬番", "frame_no": "枠", "horse_name": "馬名", "jockey_name": "騎手",
                     "p_win": "推定勝率", "p_top3": "推定複勝率", "odds_win": "単勝オッズ", "popularity": "人気",
                     "p_win_bet": "買い目用勝率"})
        return out.reset_index(drop=True)

    @staticmethod
    def comment(x: pd.Series, rows: pd.DataFrame, race: dict) -> str:
        good, bad = [], []
        if pd.isna(x.get("h_finish_ratio_mean5")):
            good.append("新馬" if race.get("class_name") == "新馬" else "過去走データなし")
        else:
            m = rows["h_finish_ratio_mean5"]
            if x["h_finish_ratio_mean5"] <= m.quantile(0.25):
                good.append("近走の着順が上位")
            elif x["h_finish_ratio_mean5"] >= m.quantile(0.75):
                bad.append("近走は着順が下位")
        if pd.notna(x.get("h_last3f_rank_mean3")) and x["h_last3f_rank_mean3"] <= 0.25:
            good.append("上がりが速い")
        if x.get("h_course_runs", 0) and x.get("h_course_top3", 0) >= 0.4:
            good.append("同コースで好走歴")
        if x.get("h_surface_runs", 0) and x.get("h_surface_top3", 0) <= 0.1 and x.get("h_surface_runs", 0) >= 3:
            bad.append(f"{race['surface']}で結果が出ていない")
        if pd.notna(x.get("sire_surface_top3")) and x.get("sire_runs", 0) >= 50:
            v = x["sire_surface_top3"]
            if v >= 0.30:
                good.append(f"父{x.get('sire_name')}は{race['surface']}向き(複勝率{v:.0%})")
            elif v <= 0.15:
                bad.append(f"父{x.get('sire_name')}は{race['surface']}で苦戦")
        if pd.notna(x.get("j_top3_rate")) and x["j_top3_rate"] >= 0.35 and x.get("j_runs", 0) >= 50:
            good.append("騎手の好走率が高い")
        if x.get("jockey_change") == "乗り替わり":
            good.append("乗り替わり")
        d = x.get("days_since_prev")
        if pd.notna(d) and d >= 120:
            bad.append(f"休み明け({int(d // 7)}週)")
        cd = x.get("class_diff")
        if pd.notna(cd) and cd > 0:
            bad.append("昇級初戦")
        elif pd.notna(cd) and cd < 0:
            good.append("降級")
        dd = x.get("dist_diff")
        if pd.notna(dd) and abs(dd) >= 400:
            bad.append("距離{}{}m".format("延長" if dd > 0 else "短縮", int(abs(dd))))
        return " / ".join(good[:3] + [f"△{b}" for b in bad[:2]]) or "特に目立つ点なし"

    # -------------------------------------------------------------- 荒れ度
    def upset_score(self, rows: pd.DataFrame, race: dict, pace: dict) -> dict:
        parts: dict[str, tuple[float, float, str]] = {}  # 名前 → (0〜1のスコア, 重み, 説明)
        odds = rows["odds_win"].dropna()
        if len(odds) >= 3:
            fav = float(odds.min())
            parts["1番人気のオッズ"] = (min(1, max(0, (fav - 1.5) / 4.5)), 0.25, f"{fav:.1f}倍")
            q = (1 / odds) / (1 / odds).sum()
            ent = float(-(q * np.log(q)).sum() / np.log(len(q)))
            parts["オッズの割れ具合"] = (min(1, max(0, (ent - 0.75) / 0.2)), 0.2, f"均等度 {ent:.2f}")
        pw = rows["p_win"].to_numpy()
        ent_m = float(-(pw * np.log(np.clip(pw, 1e-9, 1))).sum() / np.log(len(pw))) if len(pw) > 1 else 0
        parts["予測の割れ具合"] = (min(1, max(0, (ent_m - 0.80) / 0.17)), 0.15, f"均等度 {ent_m:.2f}")
        ch = self.course_history(race)
        hist_note = "データ不足"
        if len(ch) and ch["race_id"].nunique() >= 10:
            u = upset_rate(ch, ["surface"])
            rate = float(u["波乱率"].iloc[0])
            n = int(u["レース数"].iloc[0])
            # 全体平均へ縮める（レース数が少ないとき）
            if self.ctx["surf_upset"] is None:
                self.ctx["surf_upset"] = upset_rate(self.history, ["surface"]).set_index("surface")
            allu = self.ctx["surf_upset"]
            base = float(allu.loc[race["surface"], "波乱率"]) if race["surface"] in allu.index else 0.35
            rate = (rate * n + base * 30) / (n + 30)
            hist_note = f"同コースで4番人気以下の勝利 {rate:.0%}（{n}レース）"
            parts["コースの波乱率"] = (min(1, max(0, (rate - 0.2) / 0.3)), 0.15, hist_note)
        cc = race.get("class_code")
        if cc not in self.ctx["class_upset"]:
            cl = self.history[self.history["class_code"] == cc]
            self.ctx["class_upset"][cc] = (float(upset_rate(cl.assign(_k=1), ["_k"])["波乱率"].iloc[0])
                                           if cl["race_id"].nunique() >= 20 else None)
        r = self.ctx["class_upset"][cc]
        if r is not None:
            parts["クラスの波乱率"] = (min(1, max(0, (r - 0.2) / 0.3)), 0.05, f"{cc} {r:.0%}")
        n = len(rows)
        parts["頭数"] = (min(1, max(0, (n - 8) / 10)), 0.1, f"{n}頭")
        tc = race.get("track_condition")
        parts["馬場状態"] = ({"良": 0.0, "稍重": 0.4, "重": 0.7, "不良": 1.0}.get(tc, 0.2), 0.05, tc or "未発表")
        parts["展開"] = ({"ハイ": 0.9, "ミドル": 0.4, "スロー": 0.3}[pace["ペース"]], 0.05, f"{pace['ペース']}ペース予想")
        wsum = sum(w for _, w, _ in parts.values())
        score = 100 * sum(s * w for s, w, _ in parts.values()) / wsum
        level = "大荒れ注意" if score >= 70 else "荒れ気味" if score >= 50 else "やや平穏" if score >= 30 else "堅い"
        # 穴馬候補：人気薄（6番人気以下 or オッズ15倍以上）で、推定複勝率が上位 or 単勝期待値>1
        r = rows.copy()
        r["rank_top3"] = r["p_top3"].rank(ascending=False)
        cond = (r["popularity"] >= 6) | (r["odds_win"] >= 15)
        holes = r[cond & ((r["rank_top3"] <= 5) | (r["p_win_bet"] * r["odds_win"] >= 1.2))]
        hole_list = []
        for _, x in holes.sort_values("p_top3", ascending=False).head(3).iterrows():
            reason = self.comment(x, rows, race)
            hole_list.append({"馬番": int(x["horse_no"]), "馬名": x["horse_name"],
                              "人気": None if pd.isna(x["popularity"]) else int(x["popularity"]),
                              "単勝オッズ": x["odds_win"], "推定複勝率": x["p_top3"],
                              "理由": f"推定複勝率{x['p_top3']:.0%}は{int(x['rank_top3'])}位。{reason}"})
        return {
            "スコア": round(score),
            "判定": level,
            "根拠": pd.DataFrame([{"項目": k, "荒れ寄与(0-1)": round(s, 2), "重み": w, "内容": d}
                                  for k, (s, w, d) in parts.items()]),
            "穴馬候補": hole_list,
        }


def save_predictions(engine, feat: pd.DataFrame, pred: RacePrediction, version: str) -> None:
    """自動予想の結果を predictions / bet_log に保存する（日曜の答え合わせ用）。"""
    now = dt.datetime.now()
    rid = pred.race["race_id"]
    t = pred.table
    rows = [{"race_id": rid, "horse_no": int(r["馬番"]), "model_version": version,
             "horse_id": feat.loc[feat["horse_no"] == r["馬番"], "horse_id"].iloc[0],
             "p_win": float(r["推定勝率"]), "p_top3": float(r["推定複勝率"]), "mark": r["印"],
             "odds_win_at_pred": None if pd.isna(r["単勝オッズ"]) else float(r["単勝オッズ"]),
             "created_at": now} for _, r in t.iterrows()]
    with engine.begin() as c:
        db.upsert(c, db.predictions, rows)
        c.execute(db.bet_log.delete().where((db.bet_log.c.race_id == rid) &
                                            (db.bet_log.c.model_version == version)))
        if len(pred.bets):
            c.execute(db.bet_log.insert(), [{
                "race_id": rid, "model_version": version, "bet_type": b["券種"], "combination": b["買い目"],
                "amount": int(b["金額"]), "est_prob": float(b["推定確率"]), "odds": float(b["オッズ"]),
                "expected_value": float(b["期待値"]), "created_at": now} for _, b in pred.bets.iterrows()])


def to_summary(p: RacePrediction) -> dict:
    """画面の「今日の予想」一覧用に、1レース分を JSON にできる形へまとめる。"""
    def clean(v):
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating, float)):
            return None if pd.isna(v) else round(float(v), 4)
        if v is None or (not isinstance(v, str) and pd.isna(v)):
            return None
        return v

    def records(df: pd.DataFrame) -> list[dict]:
        return [{k: clean(v) for k, v in row.items()} for row in df.to_dict("records")]

    race = {k: clean(v) for k, v in p.race.items() if isinstance(v, (str, int, float, np.integer, np.floating))
            or v is None}
    horses = p.table.drop(columns=["根拠"], errors="ignore")
    return {
        "race": race,
        "odds_status": p.odds_status,
        "notes": list(p.notes),
        "decision": p.bet_summary.get("判断"),
        "reason": p.bet_summary.get("理由"),
        "total": p.bet_summary.get("合計金額", 0),
        "n_bets": p.bet_summary.get("点数", 0),
        "avg_ev": p.bet_summary.get("平均期待値"),
        "basis": p.bet_summary.get("basis"),
        "reserve": [{k: clean(v) for k, v in x.items()} for x in p.bet_summary.get("reserve", [])],
        "reserve_pending": clean(p.bet_summary.get("reserve_pending")),
        "bets": records(p.bets),
        "horses": records(horses),
        "comments": {str(int(n)): c for n, c in zip(p.table["馬番"], p.table["根拠"])},
        "pace": {"ペース": p.pace.get("ペース"), "コメント": p.pace.get("コメント")},
        "upset": {"スコア": clean(p.upset.get("スコア")), "判定": p.upset.get("判定"),
                  "穴馬候補": [{k: clean(v) for k, v in h.items()} for h in p.upset.get("穴馬候補", [])]},
    }


def format_text(p: RacePrediction) -> str:
    """コマンドライン用のテキスト出力。"""
    r = p.race
    L = []
    L.append(f"■ {r['date']} {r['venue']}{r['race_no']}R {r['race_name']}  "
             f"{r['surface']}{r['distance']}m {r.get('direction') or ''}{r.get('inout') or ''} "
             f"{r.get('class_code') or ''} {r.get('field_size')}頭  馬場:{r.get('track_condition') or '未発表'}")
    L.append(f"  オッズ: {p.odds_status}")
    for n in p.notes:
        L.append(f"  ※ {n}")
    pc = p.pace
    L.append("\n【1. 展開予想】")
    L.append(f"  ペース: {pc['ペース']} … {pc['コメント']}")
    L.append(f"  逃げ候補: {', '.join(pc['逃げ候補']) or 'なし'}")
    L.append(f"  先行候補: {', '.join(pc['先行候補']) or 'なし'}")
    for k, v in pc["隊列"].items():
        if v:
            L.append(f"  {k}: {', '.join(v)}")
    L.append(f"  このコースで有利: 脚質={pc['有利な脚質'] or 'データ不足'} / 枠={pc['有利な枠'] or 'データ不足'}"
             f"（過去{pc['コース過去レース数']}レース）")
    L.append("\n【2. 各馬の評価】")
    for _, x in p.table.iterrows():
        odds = "" if pd.isna(x["単勝オッズ"]) else f"{x['単勝オッズ']:.1f}倍"
        L.append(f"  {x['印'] or '  '} {int(x['馬番']):>2} {x['馬名']:<10} 勝率{x['推定勝率']:6.1%} "
                 f"複勝率{x['推定複勝率']:6.1%} {odds:>7}  {x['根拠']}")
    L.append("  （推定勝率＝モデルの予想。買い目の期待値は『買い目用勝率』（オッズ入りモデルの勝率）で計算）")
    L.append("\n【3. 買い目（回収率重視）】")
    s = p.bet_summary
    L.append(f"  {s['判断']}" + (f"：{s['理由']}" if "理由" in s else
                                  f"：{s['点数']}点 合計{s['合計金額']}円 平均期待値{s['平均期待値']}"))
    for _, b in p.bets.iterrows():
        L.append(f"   {b['券種']:<4} {b['買い目']:<8} {int(b['金額']):>6}円  確率{b['推定確率']:6.1%} "
                 f"オッズ{b['オッズ']:7.1f} 期待値{b['期待値']:.2f}")
    u = p.upset
    L.append(f"\n【4. 荒れ度】 {u['スコア']} / 100（{u['判定']}）")
    for _, x in u["根拠"].iterrows():
        L.append(f"   {x['項目']}: {x['内容']}")
    if u["穴馬候補"]:
        L.append("  穴馬候補:")
        for h in u["穴馬候補"]:
            L.append(f"   {h['馬番']} {h['馬名']}（{h['人気']}番人気）: {h['理由']}")
    return "\n".join(L)
