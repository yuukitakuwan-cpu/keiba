import numpy as np
import pandas as pd

from keiba.predict import TRACK_CONDITIONS, add_track_alternatives


def test_track_alternatives_match_prior_rate_formula():
    hist = pd.DataFrame({"horse_id": ["a", "a", "a", "b"], "sire_id": ["s", "s", "s", "s"],
                         "track_condition": ["重", "重", "良", "重"], "is_top3": [1, 0, 1, 0],
                         "date": pd.to_datetime(["2026-01-01"] * 4)})
    tgt = pd.DataFrame({"horse_id": ["a", "c"], "sire_id": ["s", None]})
    out = add_track_alternatives(tgt, hist)
    gt = 0.5
    # 馬 a の重：2走1回 → (1 + 2*0.5) / (2 + 2) = 0.5、良：1走1回 → (1+1)/(1+2)
    assert abs(out.loc[0, "h_track_top3@重"] - 0.5) < 1e-9
    assert abs(out.loc[0, "h_track_top3@良"] - 2 / 3) < 1e-9
    # 走ったことのない馬場は全体の率
    assert abs(out.loc[0, "h_track_top3@不良"] - gt) < 1e-9
    assert abs(out.loc[1, "h_track_top3@重"] - gt) < 1e-9
    # 父 s の重：3走1回 → (1 + 30*0.5) / (3 + 30)
    assert abs(out.loc[0, "sire_track_top3@重"] - 16 / 33) < 1e-9
    assert np.isnan(out.loc[1, "sire_track_top3@重"])  # 父が分からない馬は空
    assert all(f"h_track_top3@{c}" in out for c in TRACK_CONDITIONS)


def test_parse_shutuba_reads_new_track_and_weather_format():
    from keiba.parsers.racecard import parse_shutuba
    html = """<html><body><div class="RaceName">テスト</div>
    <div class="RaceData01">09:50発走 /<span> ダ1600m</span> 左
    / <span class="Icon_Weather02 Icon_W04" role="img" aria-label="雨" title="雨"></span>
    <span class="Item04"> 稍</span><span class="Item05">/ 直線：弱横風</span></div>
    <div class="RaceData02"><span>5回</span><span>東京</span><span>7日目</span><span>未勝利</span><span>12頭</span></div>
    </body></html>"""
    r = parse_shutuba(html, "202605050701", "2026-11-28")["race"]
    assert r["track_condition"] == "稍重" and r["weather"] == "雨"


def test_parse_shutuba_reads_turf_track_in_item03():
    from keiba.parsers.racecard import parse_shutuba
    html = """<html><body><div class="RaceName">ジャパンC</div>
    <div class="RaceData01">15:40発走 /<span> 芝2400m</span> 左&nbsp;C
    / <span class="Icon_Weather02 Icon_W01" role="img" aria-label="晴" title="晴"></span>
    <span class="Item03"> 良</span><span class="Item05">/ 直線：中横風</span></div>
    <div class="RaceData02"><span>5回</span><span>東京</span><span>8日目</span><span>オープン</span><span>18頭</span></div>
    </body></html>"""
    r = parse_shutuba(html, "202605050812", "2026-11-29")["race"]
    assert r["track_condition"] == "良" and r["weather"] == "晴" and r["surface"] == "芝"
