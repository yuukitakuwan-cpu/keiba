"""毎週の自動処理。

- 土日の朝（auto-predict）：
    直近の結果を取り込み → その日の全レースを予想 → predictions / bet_log に保存 → レポート
- 日曜の夜（weekly）：
    今週の結果を取り込み → 予想と結果の答え合わせ（的中率・回収率・市場との比較）
    → モデルを学習し直し → 直近期間で今のモデルより良ければ採用 → レポート
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import db
from .collect import Collector
from .config import load_config, resolve_path
from .model import adopt, evaluate, load_current, load_training_frame, record_run, train
from .predict import Predictor, format_text, save_predictions, to_summary

log = logging.getLogger(__name__)


def report_dir(cfg: dict) -> Path:
    p = resolve_path(cfg, cfg["weekly"]["report_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


# ------------------------------------------------------------------ 土日の朝
def status_path(cfg: dict) -> Path:
    return resolve_path(cfg, "data/logs/day_status.json")


def write_status(cfg: dict, date: str, step: str, done: int = 0, total: int = 0, state: str = "running") -> None:
    """画面に進み具合を出すための小さなファイル。"""
    p = status_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"date": date, "step": step, "done": done, "total": total, "state": state,
                             "at": dt.datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False),
                 encoding="utf-8")


def day_cache_path(cfg: dict, date: str) -> Path:
    return resolve_path(cfg, f"data/cache/day_{date}.pkl")


def _fill_reserves(cfg: dict, pr: Predictor, summaries: list[dict]) -> None:
    """1日の買い候補が min_per_day に届かないときだけ、準候補の券種のオッズを取りに行って準候補を作る。
    取りに行くのは、軸の期待値が高い順に「足りない点数×2＋2」レースまで（取得は1回3秒かかるため）。"""
    from .dayplan import day_rule
    from .multibet import reserve_bets
    rt = pr.reserve_type
    code = {"複勝": 2, "ワイド": 5, "三連複": 7}.get(rt or "")
    if not code:
        return
    need = day_rule(cfg)["min_per_day"] - sum(len(s.get("bets") or []) for s in summaries if s.get("basis") == "market")
    pend = sorted([s for s in summaries if s.get("reserve_pending") is not None], key=lambda s: -s["reserve_pending"])
    for s in summaries:
        s.pop("reserve_pending", None)
    if need <= 0:
        return
    for s in pend[:2 * need + 2]:
        rid = s["race"]["race_id"]
        rows = pr.col.fetch_odds(rid, (code,), cache=False, date=s["race"].get("date"))
        odds = {(x["bet_type"], x["combination"]): float(x["odds"]) for x in rows if x.get("odds")}
        h = [x for x in s.get("horses") or [] if x.get("単勝オッズ") and x.get("買い目用勝率") is not None]
        L = {"no": [int(x["馬番"]) for x in h], "pw": [float(x["買い目用勝率"]) for x in h],
             "pt": [float(x.get("推定複勝率") or 0) for x in h], "ow": [float(x["単勝オッズ"]) for x in h],
             "pop": [float(x.get("人気") or 99) for x in h]}
        s["reserve"] = [{**{k: v for k, v in b.items() if k != "確率"}, "推定確率": b["確率"]}
                        for b in reserve_bets(L, odds, rt)]


def _fetch_track(pr: Predictor, cards: list[dict]) -> dict[str, str]:
    """発表された馬場状態を取る。芝・ダートと会場ごとに1レースだけ出馬表を見て（取得は数回）、同じ会場・同じ馬場の
    全レースに当てはめる。見るのはこれから走るレースのうち一番早いもの（途中で発表が変わることがあるため）。"""
    now = dt.datetime.now().strftime("%H:%M")
    groups: dict = {}
    for c in cards:
        r = c["race"]
        groups.setdefault((r.get("venue"), r.get("surface")), []).append(r)
    out: dict[str, str] = {}
    for (_v, _s), rs in groups.items():
        rs = sorted(rs, key=lambda r: r.get("start_time") or "99:99")
        pick = next((r for r in rs if (r.get("start_time") or "99:99") >= now), rs[-1])
        try:
            card = pr.col.fetch_racecard(pick["race_id"], pick.get("date"))
        except Exception as e:  # noqa: BLE001
            log.warning("馬場状態を取得できませんでした %s: %s", pick["race_id"], e)
            continue
        tc = card["race"].get("track_condition")
        if tc:
            for r in rs:
                out[r["race_id"]] = tc
    return out


def _explain_all(cfg: dict, pr: Predictor, cards: list[dict], feat: pd.DataFrame, date: str, budget: int,
                 engine) -> tuple[list[str], list[dict]]:
    texts, summaries = [], []
    pr.lazy_reserve = True
    for i, c in enumerate(cards):
        rid = c["race"]["race_id"]
        write_status(cfg, date, "オッズを取得して買い目を判断", i, len(cards))
        try:
            p = pr.explain(c, feat[feat["race_id"] == rid], budget=budget)
        except Exception as e:  # noqa: BLE001
            log.warning("予想に失敗 %s: %s", rid, e)
            continue
        save_predictions(engine, feat[feat["race_id"] == rid], p, pr.model.version)
        texts.append(format_text(p))
        summaries.append(to_summary(p))
    # 当日に作り直したとき、もう発走したレースは買えないので印を付ける（買い目に入れない）
    now = dt.datetime.now()
    if date == now.date().isoformat():
        for s in summaries:
            st = s["race"].get("start_time")
            if st and st <= now.strftime("%H:%M"):
                s["started"] = True
    write_status(cfg, date, "準候補を確認", len(cards), len(cards))
    _fill_reserves(cfg, pr, [s for s in summaries if not s.get("started")])
    return texts, summaries


def _write_day(cfg: dict, date: str, version: str, budget: int, texts: list[str], summaries: list[dict]) -> Path:
    out = report_dir(cfg) / f"predictions_{date}.txt"
    out.write_text(f"モデル {version}\n\n" + "\n\n".join(texts), encoding="utf-8")
    # 画面の「今日の予想」で使う一覧
    (report_dir(cfg) / f"predictions_{date}.json").write_text(json.dumps(
        {"date": date, "model": version, "created_at": dt.datetime.now().isoformat(timespec="minutes"),
         "budget": budget, "races": summaries}, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def auto_predict(date: str | None = None, cfg: dict | None = None, budget: int = 10000,
                 fetch_results: bool = True) -> Path | None:
    cfg = cfg or load_config()
    date = date or dt.date.today().isoformat()
    try:
        return _auto_predict(date, cfg, budget, fetch_results)
    except Exception as e:
        write_status(cfg, date, f"失敗しました：{e}", state="error")
        raise


def _auto_predict(date: str, cfg: dict, budget: int, fetch_results: bool) -> Path | None:
    col = Collector(cfg)
    d = dt.date.fromisoformat(date)
    if fetch_results:
        # 前日までの結果（土曜の結果など）を先に取り込む
        write_status(cfg, date, "前日までの結果を取り込み")
        col.run(d - dt.timedelta(days=3), d - dt.timedelta(days=1), odds=True, horses=False, jockeys=False,
                backlog=False)
    write_status(cfg, date, "出馬表を取得")
    ids = col.upcoming_race_ids(date)
    if not ids:
        log.info("%s は開催がありません", date)
        write_status(cfg, date, "この日は開催がありません", state="done")
        return None
    cards = []
    for i, rid in enumerate(ids):
        write_status(cfg, date, "出馬表を取得", i, len(ids))
        try:
            c = col.fetch_racecard(rid, date)
        except Exception as e:  # noqa: BLE001
            log.warning("出馬表を取得できませんでした %s: %s", rid, e)
            continue
        if c["race"]["surface"] == "障害":
            continue  # 障害レースはモデルの対象外
        if not c["entries"]:
            log.warning("枠順がまだ発表されていないため予想できません %s（発表後にもう一度実行してください）", rid)
            continue
        cards.append(c)
    if not cards:
        write_status(cfg, date, "枠順がまだ発表されていません", state="done")
        return None
    write_status(cfg, date, "特徴量を作って予想（1〜3分）", 0, len(cards))
    pr = Predictor(cfg, collector=col)
    feat = pr.predict_cards(cards)
    # オッズの更新だけなら特徴量を作り直さなくて済むように残しておく
    cp = day_cache_path(cfg, date)
    cp.parent.mkdir(parents=True, exist_ok=True)
    texts, summaries = _explain_all(cfg, pr, cards, feat, date, budget, col.engine)
    # コース別の履歴などの集計も残す（オッズ更新で過去データ全体を読み直さずに済む）
    pd.to_pickle({"model": pr.model.version, "cards": cards, "feat": feat, "ctx": pr.ctx}, cp)
    out = _write_day(cfg, date, pr.model.version, budget, texts, summaries)
    write_status(cfg, date, f"{len(summaries)} レースを予想しました", len(summaries), len(summaries), state="done")
    log.info("%d レースを予想しました → %s", len(texts), out)
    return out


def refresh_odds(date: str, cfg: dict | None = None, budget: int = 10000) -> Path | None:
    """オッズだけ取り直して買い目を判断し直す（特徴量は auto_predict のときのものを使う。数十秒）。"""
    cfg = cfg or load_config()
    cp = day_cache_path(cfg, date)
    try:
        if not cp.exists():
            return _auto_predict(date, cfg, budget, fetch_results=False)
        cache = pd.read_pickle(cp)
        pr = Predictor(cfg)
        if cache["model"] != pr.model.version:  # モデルが替わっていたら作り直す
            return _auto_predict(date, cfg, budget, fetch_results=False)
        if cache.get("ctx"):
            pr.ctx = cache["ctx"]
        cards, feat = cache["cards"], cache["feat"]
        # 発表された馬場状態を予想に入れる（発表前なら何もしない）
        write_status(cfg, date, "馬場状態を確認")
        track = _fetch_track(pr, cards)
        if track:
            feat = pr.set_track(feat, track)
            for c in cards:
                if c["race"]["race_id"] in track:
                    c["race"]["track_condition"] = track[c["race"]["race_id"]]
            log.info("馬場状態を反映：%s", sorted(set(track.values())))
        texts, summaries = _explain_all(cfg, pr, cards, feat, date, budget, pr.engine)
        if not cache.get("ctx"):  # 古いキャッシュには集計が無いので、今回作った分を足しておく
            pd.to_pickle({**cache, "ctx": pr.ctx}, cp)
        out = _write_day(cfg, date, pr.model.version, budget, texts, summaries)
        write_status(cfg, date, f"オッズを更新しました（{len(summaries)} レース）", len(summaries), len(summaries),
                     state="done")
        return out
    except Exception as e:
        write_status(cfg, date, f"失敗しました：{e}", state="error")
        raise


# ------------------------------------------------------------------ 答え合わせ
def review(engine, start: str, end: str) -> dict:
    """期間内の自動予想と結果を突き合わせる。"""
    pred = db.read_sql(engine, """
        SELECT p.*, r.date, r.venue, r.race_no, e.finish_pos, e.odds_win, e.popularity
        FROM predictions p JOIN races r ON r.race_id = p.race_id
        JOIN entries e ON e.race_id = p.race_id AND e.horse_no = p.horse_no
        WHERE r.date BETWEEN :s AND :e""", {"s": start, "e": end})
    out: dict = {"期間": f"{start}〜{end}"}
    if pred.empty:
        out["メモ"] = "この期間の自動予想はありません"
        return out
    # 同じレースを複数モデルで予想していたら、最新のモデルの予想を使う
    latest = pred.sort_values("created_at").groupby("race_id")["model_version"].last()
    pred = pred[pred["model_version"] == pred["race_id"].map(latest)]
    pred["is_win"] = (pred["finish_pos"] == 1).astype(int)
    pred["is_top3"] = pred["finish_pos"].between(1, 3).astype(int)
    m = evaluate(pred[["race_id", "horse_no", "p_win", "p_top3"]],
                 pred[["race_id", "horse_no", "is_win", "is_top3", "popularity", "odds_win"]])
    out["予想レース数"] = m["races"]
    out["◎の勝率"] = m["top1_win_hit"]
    out["◎の複勝率"] = m["top1_top3_hit"]
    out["1番人気の勝率"] = m.get("fav_win_hit")
    out["logloss(勝率) モデル"] = m["logloss_win"]
    out["logloss(勝率) 市場オッズ"] = m.get("logloss_win_market")
    marks = pred[pred["mark"] != ""].groupby("mark").agg(頭数=("is_win", "size"), 勝率=("is_win", "mean"),
                                                         複勝率=("is_top3", "mean"))
    out["印別成績"] = marks.reset_index()

    bets = db.read_sql(engine, """
        SELECT b.*, r.date FROM bet_log b JOIN races r ON r.race_id = b.race_id
        WHERE r.date BETWEEN :s AND :e""", {"s": start, "e": end})
    if len(bets):
        latest_b = bets.sort_values("created_at").groupby("race_id")["model_version"].last()
        bets = bets[bets["model_version"] == bets["race_id"].map(latest_b)]
        pays = db.read_sql(engine, "SELECT race_id, bet_type, combination, payout FROM payouts")
        bets = bets.merge(pays, on=["race_id", "bet_type", "combination"], how="left")
        bets["payout"] = bets["payout"].fillna(0) * bets["amount"] / 100
        settled = bets[bets["race_id"].isin(set(pays["race_id"]))]
        out["買い目 点数"] = int(len(settled))
        out["買い目 投資"] = int(settled["amount"].sum())
        out["買い目 払戻"] = int(settled["payout"].sum())
        out["買い目 回収率"] = float(settled["payout"].sum() / settled["amount"].sum()) if len(settled) else None
        out["券種別"] = settled.groupby("bet_type").agg(点数=("amount", "size"), 投資=("amount", "sum"),
                                                       払戻=("payout", "sum")).assign(
            回収率=lambda x: x["払戻"] / x["投資"]).reset_index()
    return out


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.3f}" if v < 2 else f"{v:,.1f}"
    if isinstance(v, pd.DataFrame):
        return "\n" + v.to_markdown(index=False) if hasattr(v, "to_markdown") else "\n" + v.to_string(index=False)
    return str(v)


# ------------------------------------------------------------------ 日曜の夜
def weekly(cfg: dict | None = None, today: dt.date | None = None) -> Path:
    cfg = cfg or load_config()
    today = today or dt.date.today()
    start = today - dt.timedelta(days=cfg["weekly"]["lookback_days"])
    col = Collector(cfg)
    eng = col.engine
    lines = [f"# 週次レポート {today}", ""]

    # 1. 今週の結果を取り込む
    st = col.run(start, today)
    lines += ["## 1. データ更新", f"- 取得したレース: {st.get('races_new', 0)} / リクエスト {st.get('requests')} 回", ""]

    # 画面「データ分析」用の軽いデータも新しいデータで作り直す
    try:
        from .stats import build_stats_frame
        build_stats_frame(cfg, eng)
    except Exception as e:  # noqa: BLE001
        log.warning("データ分析用のデータを作れませんでした: %s", e)

    # 2. 答え合わせ
    rv = review(eng, start.isoformat(), today.isoformat())
    lines += ["## 2. 予想の答え合わせ"]
    for k, v in rv.items():
        if isinstance(v, pd.DataFrame):
            lines += [f"### {k}", v.to_string(index=False), ""]
        else:
            lines.append(f"- {k}: {_fmt(v)}")
    lines.append("")

    # 3. 再学習と採用判定
    lines += ["## 3. モデルの再学習"]
    feat = load_training_frame(eng, cfg)
    valid_from = (pd.Timestamp(today) - pd.DateOffset(months=cfg["model"]["valid_months"])).strftime("%Y-%m-%d")
    try:
        new, m_new = train(eng, cfg, valid_from=valid_from, feat=feat)
    except ValueError as e:
        lines.append(f"- 学習できませんでした: {e}")
        return _write(cfg, today, lines)
    cur = load_current(cfg)
    tol = cfg["model"].get("adopt_tolerance", 0.002)
    adopted, reason = True, "現在のモデルがないため採用"
    if cur is not None:
        # どちらも「学習に使っていない直近期間」での成績（検証期間は1週ずつずれるだけでほぼ同じ）
        cur_ll = cur.meta.get("metrics", {}).get("logloss_top3")
        new_ll = m_new["logloss_top3"]
        if cur_ll is not None and new_ll > cur_ll + tol:
            adopted = False
            reason = f"検証の logloss(複勝) が悪化: 新 {new_ll:.4f} / 今 {cur_ll:.4f}"
        else:
            reason = f"検証の logloss(複勝) 新 {new_ll:.4f} / 今 {cur_ll if cur_ll is None else round(cur_ll, 4)}"
    if adopted:
        adopt(new, cfg, eng, note="週次再学習: " + reason)
    else:
        record_run(new, cfg, eng, adopted=False, note="週次再学習: " + reason)
    lines += [f"- 新モデル: {new.version}（学習データ {new.meta['train_from']}〜{new.meta['data_until']}）",
              f"- 検証期間: {new.meta['valid_from']}〜 / {m_new['races']} レース",
              f"- 検証成績: ◎勝率 {m_new['top1_win_hit']:.3f} / ◎複勝率 {m_new['top1_top3_hit']:.3f} / "
              f"logloss(複勝) {m_new['logloss_top3']:.4f} / AUC(複勝) {m_new.get('auc_top3', float('nan')):.3f}",
              _order_line(m_new),
              _market_line(m_new),
              f"- 採用: {'する' if adopted else 'しない'}（{reason}）", "",
              "### 特徴量の重要度（上位15）", new.importance().head(15).to_string(index=False)]
    return _write(cfg, today, lines)


def _order_line(m: dict) -> str:
    """予想の並びと実際の着順の一致度を1行で（人気順と比べる）。"""
    o, om = m.get("order_blend") or m.get("order") or {}, m.get("order_market") or {}
    if not o:
        return "- 着順の一致度: （データなし）"
    f = lambda d, k, pct=False: "-" if k not in d else (f"{d[k]:.1%}" if pct else f"{d[k]:.3f}")
    return (f"- 着順の一致度: 順位相関 {f(o, 'spearman')}（人気順 {f(om, 'spearman')}）/ "
            f"上位3頭の的中 {f(o, 'top3_overlap', True)}（人気順 {f(om, 'top3_overlap', True)}）/ "
            f"3連複 {f(o, 'trio_hit', True)}（{f(om, 'trio_hit', True)}）/ "
            f"3連単 {f(o, 'tierce_hit', True)}（{f(om, 'tierce_hit', True)}）")


def _market_line(m: dict) -> str:
    """モデルが市場（単勝オッズ）より当たっているかを1行で。"""
    ll, mk = m.get("logloss_win"), m.get("logloss_win_market")
    if ll is None or mk is None:
        return "- 市場との比較: オッズが無いため比較できません"
    a = m.get("market_alpha")
    verdict = ("モデルの方が良い" if ll < mk else
               "市場の方が良い（α=0 のときは期待値が1を超えにくく、買い目はほとんど出ません）"
               if not a else "市場の方が良いが、合成すると改善")
    return (f"- 市場との比較: logloss(単勝) モデル {ll:.4f} / 市場 {mk:.4f} / 合成比率 α={a} → {verdict}")


def _write(cfg, today, lines) -> Path:
    out = report_dir(cfg) / f"weekly_{today}.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    log.info("レポート: %s", out)
    return out


# ------------------------------------------------------------------ 発走直前の見直し
def late_recheck(date: str, race_id: str, cfg: dict | None = None, pr: Predictor | None = None,
                 budget: int = 10000) -> list[dict]:
    """発走10分前ごろに、そのレースを最新オッズ（と発表された馬場）で判断し直し、新しく買いになった買い目を足す。

    前に出していた買い目は消さない（もう買っているかもしれないため）。足した買い目には「直前追加」の印を付ける。
    返り値は足した買い目。
    """
    cfg = cfg or load_config()
    cp = day_cache_path(cfg, date)
    jp = report_dir(cfg) / f"predictions_{date}.json"
    if not cp.exists() or not jp.exists():
        return []
    cache = pd.read_pickle(cp)
    pr = pr or Predictor(cfg)
    if cache["model"] != pr.model.version:
        return []
    if cache.get("ctx"):
        pr.ctx = cache["ctx"]
    card = next((c for c in cache["cards"] if c["race"]["race_id"] == race_id), None)
    if card is None:
        return []
    feat = cache["feat"][cache["feat"]["race_id"] == race_id]
    try:
        fresh = pr.col.fetch_racecard(race_id, date)
        tc = fresh["race"].get("track_condition")
        if tc:
            feat = pr.set_track(feat, {race_id: tc})
            card = {**card, "race": {**card["race"], "track_condition": tc}}
    except Exception as e:  # noqa: BLE001
        log.warning("馬場状態を確認できませんでした %s: %s", race_id, e)
    p = pr.explain(card, feat, budget=budget)
    new = to_summary(p)
    data = json.loads(jp.read_text(encoding="utf-8"))
    races = data["races"]
    i = next((k for k, s in enumerate(races) if s["race"]["race_id"] == race_id), None)
    old = races[i] if i is not None else {"bets": []}
    have = {(b.get("券種"), str(b.get("買い目"))) for b in old.get("bets") or []}
    added = [{**b, "直前追加": True} for b in new.get("bets") or [] if (b.get("券種"), str(b.get("買い目"))) not in have]
    merged = {**new, "bets": list(old.get("bets") or []) + added,
              "late_checked_at": dt.datetime.now().strftime("%H:%M")}
    if old.get("started"):
        merged["started"] = True
    if i is None:
        races.append(merged)
    else:
        races[i] = merged
    tmp = jp.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(jp)
    if added:
        log.info("%s 直前の見直しで %d 点を追加：%s", race_id, len(added),
                 "、".join(f"{b['券種']} {b['買い目']}" for b in added))
    return added
