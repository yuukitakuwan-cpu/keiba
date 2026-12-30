import numpy as np
import pandas as pd

from keiba.edge_features import add_track_bias


def _day():
    rows = []
    for rn in (1, 2, 3):
        for h in range(1, 7):
            # 1R・2R は内の馬（1〜3番）が上位、3R は外の馬が上位
            inner_wins = rn < 3
            pos = h if inner_wins else 7 - h
            rows.append({"race_id": f"r{rn}", "date": pd.Timestamp("2024-05-01"), "venue_code": "05",
                         "surface": "芝", "race_no": rn, "horse_no": h, "field_size": 6, "finish_pos": pos,
                         "early_pos": h / 6, "rel_early_pos": h / 6 - 3.5 / 6, "_obs": 1})
    return pd.DataFrame(rows)


def test_track_bias_uses_only_earlier_races():
    d = add_track_bias(_day())
    by = d.groupby("race_id")[["bias_n", "bias_frame"]].first()
    assert by.loc["r1", "bias_n"] == 0 and np.isnan(by.loc["r1", "bias_frame"])
    assert by.loc["r2", "bias_n"] == 1 and by.loc["r2", "bias_frame"] < 0   # 1R の結果だけ（内有利）
    # 3R の結果（外有利）は 3R 自身の値に入らない
    assert by.loc["r3", "bias_n"] == 2 and by.loc["r3", "bias_frame"] < 0
    # 内有利の日は内の馬ほど fit がプラス
    r3 = d[d["race_id"] == "r3"].set_index("horse_no")
    assert r3.loc[1, "bias_frame_fit"] > 0 > r3.loc[6, "bias_frame_fit"]


def test_watch_day_saves_30_and_10_minutes_before(monkeypatch):
    import datetime as dt

    from keiba import odds_watch
    monkeypatch.setattr(odds_watch, "Collector", lambda cfg: object())
    monkeypatch.setattr(odds_watch, "_races", lambda col, date: [
        {"race_id": "A", "start_time": "10:00"}, {"race_id": "B", "start_time": "10:30"}])
    saved = []
    monkeypatch.setattr(odds_watch, "save_snapshot",
                        lambda col, rid, label, st, date=None: saved.append((rid, label, clock[0].strftime("%H:%M")))
                        or 1)
    clock = [dt.datetime(2026, 11, 28, 9, 0)]

    def sleep(sec):
        clock[0] += dt.timedelta(seconds=sec)

    r = odds_watch.watch_day("2026-11-28", cfg={}, poll_sec=60, now_fn=lambda: clock[0], sleep_fn=sleep,
                             recheck=False)
    assert saved == [("A", "30分前", "09:30"), ("A", "10分前", "09:50"),
                     ("B", "30分前", "10:00"), ("B", "10分前", "10:20")]
    assert r["saved"] == 4
