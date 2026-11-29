"""オッズの時系列を集める（前日・当日朝・発走30分前・10分前）。

- 前日・朝：`python -m keiba odds-snapshot --label 前日`（その日の全レースを1回ずつ）
- 30分前・10分前：`python -m keiba odds-watch`（当日ずっと動き、各レースの発走時刻に合わせて取る）

数か月分たまったら「オッズの動き」（朝→直前でどれだけ売れたか）を特徴量として検証する。
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from typing import Iterable

from . import db
from .collect import Collector
from .config import load_config

log = logging.getLogger(__name__)

LABELS = ("前日", "朝", "30分前", "10分前")
# 単勝(1)・複勝(2)・馬連(4)・ワイド(5)：券種間のゆがみの検証にも使えるように
SNAPSHOT_TYPES = (1, 2, 4, 5)
BEFORE_MIN = {"30分前": 30, "10分前": 10}


def _races(col: Collector, date: str) -> list[dict]:
    """その日のレース（race_id と発走時刻）。"""
    out = []
    for rid in col.upcoming_race_ids(date):
        try:
            card = col.fetch_racecard(rid, date)
        except Exception as e:  # noqa: BLE001
            log.warning("出馬表を取れませんでした %s: %s", rid, e)
            continue
        out.append({"race_id": rid, "start_time": card["race"].get("start_time")})
    return out


def save_snapshot(col: Collector, race_id: str, label: str, start_time: str | None = None,
                  types: Iterable[int] = SNAPSHOT_TYPES, date: str | None = None) -> int:
    rows = col.fetch_odds(race_id, types, cache=False, date=date)
    now = dt.datetime.now()
    recs = [{"race_id": race_id, "bet_type": r["bet_type"], "combination": r["combination"], "label": label,
             "odds": r.get("odds"), "odds_max": r.get("odds_max"), "popularity": r.get("popularity"),
             "status": r.get("status"), "official_datetime": r.get("official_datetime"),
             "start_time": start_time, "fetched_at": now} for r in rows]
    if recs:
        with col.engine.begin() as c:
            db.upsert(c, db.odds_snapshots, recs)
    return len(recs)


def snapshot_day(date: str | None = None, label: str = "朝", cfg: dict | None = None) -> dict:
    """その日の全レースのオッズを1回ずつ保存する（前日・朝用）。label=前日 で日付を省くと明日のレース。"""
    cfg = cfg or load_config()
    col = Collector(cfg)
    if not date:
        d = dt.date.today() + dt.timedelta(days=1 if label == "前日" else 0)
        date = d.isoformat()
    races = _races(col, date)
    n = sum(save_snapshot(col, r["race_id"], label, r["start_time"], date=date) for r in races)
    log.info("%s %s：%d レース・%d 行を保存", date, label, len(races), n)
    return {"date": date, "label": label, "races": len(races), "rows": n}


def watch_day(date: str | None = None, cfg: dict | None = None, poll_sec: int = 60,
              now_fn=dt.datetime.now, sleep_fn=time.sleep, recheck: bool = True) -> dict:
    """当日、各レースの発走30分前・10分前にオッズを保存する。最終レースの発走時刻を過ぎたら終わる。

    recheck=True なら、10分前のときにそのレースを最新オッズで判断し直し、新しく買いになった買い目を
    その日の予想に足す（keiba.weekly.late_recheck。前に出した買い目は消さない）。
    """
    cfg = cfg or load_config()
    col = Collector(cfg)
    date = date or dt.date.today().isoformat()
    races = [r for r in _races(col, date) if r["start_time"]]
    if not races:
        log.info("%s はレースが無いか、発走時刻が分かりません", date)
        return {"date": date, "saved": 0}
    day = dt.date.fromisoformat(date)
    due = []
    for r in races:
        h, m = map(int, r["start_time"].split(":"))
        start = dt.datetime.combine(day, dt.time(h, m))
        for label, mins in BEFORE_MIN.items():
            due.append((start - dt.timedelta(minutes=mins), start, label, r))
    due.sort(key=lambda x: x[0])
    done: set = set()
    saved = added = 0
    pr = None
    while len(done) < len(due):
        now = now_fn()
        for i, (at, start, label, r) in enumerate(due):
            if i in done or now < at:
                continue
            if now <= start:  # 発走後に取っても意味が無いので飛ばす
                save_snapshot(col, r["race_id"], label, r["start_time"], date=date)
                saved += 1
                log.info("%s %s のオッズを保存", r["race_id"], label)
                if recheck and label == "10分前":
                    try:
                        from .predict import Predictor
                        from .weekly import late_recheck
                        pr = pr or Predictor(cfg, collector=col)
                        added += len(late_recheck(date, r["race_id"], cfg, pr))
                    except Exception as e:  # noqa: BLE001
                        log.warning("直前の見直しに失敗 %s: %s", r["race_id"], e)
            done.add(i)
        if len(done) < len(due):
            sleep_fn(poll_sec)
    return {"date": date, "saved": saved, "planned": len(due), "added": added}
