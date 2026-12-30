"""競馬予想・分析アプリの画面（Streamlit）。

起動：  streamlit run app.py

画面づくりの方針（人間工学）
- よく使う順に並べる：今日の予想 → レース詳細 → 成績と目標 → データ分析 → データ・モデル
- 判断を最初に、大きく：「買い候補 / 見送り」をレースごとの先頭に。色だけでなくアイコン＋文字で示す
- 一度に見せる情報を絞る：要点だけ表に出し、根拠・細かい数字は折りたたみ（段階的な表示）
- いまの状態がいつも見える：サイドバーにモデルの調子・データの期間・取得の進み具合
- 時間のかかる操作は確認してから実行（誤操作の防止）
- スマホでも押しやすい大きさ・読みやすい文字の大きさ
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from keiba import db
from keiba.config import load_config, resolve_path
from keiba.constants import VENUES
from keiba.stats import DIMENSIONS, FILTER_COLUMNS, apply_filters, summarize

st.set_page_config(page_title="競馬予想", page_icon="🏇", layout="wide",
                   initial_sidebar_state="collapsed")

# 配色：カテゴリ（青・オレンジ）と状態色（良い・注意・悪い）は役割を分けて使う
BLUE, ORANGE = "#2a78d6", "#eb6834"
GOOD, WARN, BAD = "#0ca30c", "#fab219", "#d03b3b"
MUTED, GRID = "#898781", "#e1e0d9"
TARGET_ROI = 1.20  # 目標の回収率

st.markdown("""
<style>
html, body, [class*="css"] {font-size: 16px;}
/* 読みやすさ：日本語に合う書体・行間・十分なコントラスト */
html, body, .stApp, .stMarkdown, button, input, textarea, select {
  font-family: "Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP", "Yu Gothic UI", "Meiryo", sans-serif;}
.stMarkdown p, .stMarkdown li {line-height: 1.7;}
[data-testid="stCaptionContainer"], .stCaption {color: #4f4d48 !important; font-size: .88rem; line-height: 1.6;}
h4 {margin-top: 1.4rem !important; padding-bottom: .25rem; border-bottom: 2px solid rgba(42,120,214,.25);}
/* 数字は桁がそろう書体で */
[data-testid="stMetricValue"], [data-testid="stDataFrame"] {font-variant-numeric: tabular-nums;}
[data-testid="stMetricLabel"] p {font-size: .9rem; color: #4f4d48;}
/* 結果の色（色だけに頼らず、文字でも分かるようにしてある） */
.kpi.good {border-color: rgba(12,163,12,.55); background: rgba(12,163,12,.06);}
.kpi.bad {border-color: rgba(208,59,59,.55); background: rgba(208,59,59,.05);}
.kpi.good .kpi-v {color: #0a7d0a;} .kpi.bad .kpi-v {color: #b42f2f;}
.next {border-left: 4px solid #2a78d6; background: rgba(42,120,214,.07); padding: .55rem .9rem; border-radius: .4rem;
       margin: .3rem 0 .8rem; font-size: .95rem;}
/* 上の固定ヘッダー（約3.75rem）にタブが隠れないように */
.block-container {padding-top: 4.5rem; padding-left: 1.2rem; padding-right: 1.2rem; max-width: 1280px;}
.stTabs [data-baseweb="tab"] p {font-size: 1rem; font-weight: 600;}
/* ボタン・入力は指でも押しやすい高さに */
.stButton button, .stDownloadButton button {min-height: 44px; font-weight: 600;}
/* レースカード */
.rc-head {display:flex; align-items:baseline; gap:.5rem; flex-wrap:wrap; margin-bottom:.15rem;}
.rc-no {font-size:1.35rem; font-weight:700;}
.rc-name {font-size:1.05rem; font-weight:600;}
.rc-sub {color:var(--rc-muted, #4f4d48); font-size:.88rem; margin-bottom:.4rem;}
.badge {display:inline-block; padding:.15rem .6rem; border-radius:999px; font-size:.85rem; font-weight:700;
        line-height:1.5; white-space:nowrap;}
.b-buy  {background:#0ca30c; color:#fff;}
.b-skip {background:rgba(137,135,129,.18); color:inherit;}
.b-warn {background:#fab219; color:#0b0b0b;}
.b-bad  {background:#d03b3b; color:#fff;}
.marks {font-size:.98rem; line-height:1.7;}
.marks b {display:inline-block; width:1.3rem;}
.kpi-note {font-size:.85rem; color:#4f4d48;}
.kpis {display:grid; grid-template-columns:repeat(4, 1fr); gap:.6rem; margin:.4rem 0 .6rem;}
.kpi {border:1px solid rgba(137,135,129,.25); border-radius:.6rem; padding:.5rem .8rem;}
.kpi-l {font-size:.85rem; color:#4f4d48;}
.kpi-v {font-size:1.5rem; font-weight:700; font-variant-numeric:tabular-nums;}
.bets {margin:.2rem 0 .4rem; font-size:.95rem;}
.bets > div {display:flex; align-items:baseline; gap:.3rem; padding:.3rem 0;
             border-bottom:1px solid rgba(137,135,129,.2);}
.bets .amt {margin-left:auto; font-weight:700; font-variant-numeric:tabular-nums;}
/* 馬券風の買い目（結果つき） */
.tk {position:relative; display:flex; align-items:stretch; min-height:6.3rem; margin:.45rem 0; border-radius:.35rem; overflow:hidden;
     background:#fbfaf3; color:#1d1c1a; border:1px solid #cfcab8; box-shadow:0 1px 2px rgba(0,0,0,.08);}
.tk-l {flex:0 0 5.2rem; padding:.35rem .45rem; border-right:1px dashed #bdb7a2; line-height:1.25; min-width:0;}
.tk-date {font-size:.7rem; white-space:nowrap;}
.tk-venue {font-size:1.15rem; font-weight:800; letter-spacing:.1em;}
.tk-r {font-size:.8rem;}
.tk-r b {display:inline-block; background:#1d1c1a; color:#fbfaf3; padding:0 .35rem; margin-right:.2rem;
         font-size:1rem; border-radius:.15rem;}
.tk-name {font-size:.72rem; margin-top:.2rem; overflow:hidden; text-overflow:ellipsis; white-space:nowrap;}
.tk-type {flex:0 0 1.9rem; display:flex; align-items:center; justify-content:center; writing-mode:vertical-rl;
          font-size:.98rem; font-weight:800; letter-spacing:.15em; border-right:1px solid #cfcab8; background:#f1eedf;}
.tk-c {flex:1; padding:.3rem .45rem; min-width:0;}
.tk-row {display:flex; align-items:center; flex-wrap:wrap; gap:.1rem .35rem; padding:.12rem 0;}
.tk-combo {display:flex; flex-wrap:wrap; align-items:center; gap:.1rem; font-weight:700;}
.tk-box {display:inline-block; min-width:1.3rem; text-align:center; border:1.5px solid #1d1c1a; border-radius:.15rem;
         font-size:.95rem; line-height:1.4; padding:0 .12rem; background:#fff;}
.tk-amt {margin-left:auto; font-weight:700; font-variant-numeric:tabular-nums; white-space:nowrap;}
.tk-row.hit .tk-box {background:#fde3df; border-color:#c8281e; color:#c8281e;}
.tk-row.hit .tk-amt::after {content:" 的中"; color:#c8281e;}
.tk-foot {font-size:.78rem; border-top:1px dotted #bdb7a2; margin-top:.2rem; padding-top:.15rem; display:flex; flex-wrap:wrap; gap:0 .6rem; white-space:nowrap;}
.tk-foot .pay {margin-left:auto; font-weight:800;}
.tk-stamp {position:absolute; left:1.6rem; bottom:.15rem; transform:rotate(-12deg); pointer-events:none;
           border:3px double; border-radius:.4rem; padding:0 .35rem; font-size:.95rem; font-weight:900;
           letter-spacing:.1em; opacity:.9; background:rgba(251,250,243,.75);}
.tk.hit .tk-stamp {color:#c8281e; border-color:#c8281e;}
.tk.miss .tk-stamp {color:#7d7a72; border-color:#7d7a72;}
.res-line {font-size:.9rem; margin:.2rem 0;}
.res-line b {display:inline-block; min-width:1.6rem; text-align:center; border-radius:.2rem; padding:0 .25rem;
             background:rgba(137,135,129,.18); margin-right:.15rem;}
.sp {height: 1.75rem;}
/* 会場別：大きな買い目カード */
.bt-head {font-size:1.05rem; margin:.9rem 0 .2rem; display:flex; gap:.4rem; align-items:baseline; flex-wrap:wrap;}
.bt-head b {font-size:1.35rem;}
.bt-sum {margin-left:auto; font-weight:700; font-variant-numeric:tabular-nums;}
.bt-wrap {display:grid; grid-template-columns:repeat(auto-fill, minmax(16rem, 1fr)); gap:.7rem; margin-bottom:.4rem;}
.bt {border:2px solid #2a78d6; border-radius:.8rem; padding:.7rem .9rem; background:rgba(42,120,214,.05);}
.bt.hit {border-color:#0ca30c; background:rgba(12,163,12,.08);}
.bt.miss {border-color:#b9b6ad; background:rgba(137,135,129,.07); opacity:.85;}
.bt-top {display:flex; align-items:center; gap:.4rem; margin-bottom:.4rem;}
.bt-type {background:#2a78d6; color:#fff; font-weight:800; padding:.15rem .7rem; border-radius:999px; font-size:1rem;}
.bt.hit .bt-type {background:#0a7d0a;} .bt.miss .bt-type {background:#7d7a72;}
.bt-tag {border:1px solid #b7791f; color:#8a5a12; border-radius:999px; padding:0 .5rem; font-size:.8rem; font-weight:700;}
.bt-tag.bt-late {border-color:#2a78d6; color:#1d5aa6;}
.bt-race {margin-left:auto; font-weight:700; color:#4f4d48;}
.bt-combo {display:flex; align-items:flex-start; gap:.3rem; flex-wrap:wrap; margin:.2rem 0 .5rem;}
.bt-h {display:flex; flex-direction:column; align-items:center; min-width:3.2rem;}
.bt-n {font-size:2rem; font-weight:900; line-height:1.1; border:2.5px solid #1d1c1a; border-radius:.35rem;
       min-width:2.8rem; text-align:center; background:#fff; color:#1d1c1a; font-variant-numeric:tabular-nums;}
.bt-nm {font-size:.8rem; margin-top:.2rem; max-width:6.5rem; text-align:center; line-height:1.25; word-break:break-all;}
.bt-sep {font-size:1.4rem; font-weight:800; padding-top:.35rem; color:#4f4d48;}
.bt-bottom {display:flex; align-items:baseline; gap:.6rem; flex-wrap:wrap; border-top:1px dashed rgba(137,135,129,.5);
            padding-top:.4rem;}
.bt-amt {font-size:1.5rem; font-weight:900; font-variant-numeric:tabular-nums;}
.bt-odds {color:#4f4d48; font-weight:700;}
.bt-wait {margin-left:auto; color:#4f4d48;}
.bt-res {margin-left:auto; font-weight:800;}
.bt.hit .bt-res {color:#0a7d0a;}
@media (max-width: 640px) {
  .sp {display: none;}
  html, body, [class*="css"] {font-size: 15px;}
  .block-container {padding-left: .6rem; padding-right: .6rem;}
  .kpis {grid-template-columns:repeat(2, 1fr);}
  .kpi-v {font-size:1.25rem;}
  h1 {font-size: 1.45rem;} h2 {font-size: 1.2rem;} h3 {font-size: 1.05rem;}
}
</style>
""", unsafe_allow_html=True)

CFG = load_config()
ENGINE = db.get_engine(CFG)
ROOT = Path(__file__).resolve().parent
REPORT_DIR = resolve_path(CFG, CFG["weekly"]["report_dir"])
PCT = st.column_config.NumberColumn(format="%.1f%%")
YEN = st.column_config.NumberColumn(format="%d 円")


def pct_cols(df: pd.DataFrame, cols) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df:
            df[c] = df[c] * 100
    return df


def badge(text: str, kind: str) -> str:
    return f'<span class="badge b-{kind}">{text}</span>'


def decision_badge(decision: str | None) -> str:
    if decision == "購入候補あり":
        return badge("✓ 買い候補", "buy")
    if decision == "見送り推奨":
        return badge("− 見送り", "skip")
    return badge("? 判断なし", "warn")


def upset_badge(score) -> str:
    if score is None:
        return ""
    s = int(score)
    if s >= 70:
        return badge(f"荒れ度 {s} ▲高", "bad")
    if s >= 50:
        return badge(f"荒れ度 {s} やや高", "warn")
    return badge(f"荒れ度 {s}", "skip")


def chart_layout(fig, height=340, title=None):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10), title=title,
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      hoverlabel=dict(font_size=14), font=dict(size=13))
    fig.update_xaxes(showgrid=False, linecolor=GRID, title=None)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


# 大きな表は cache_resource（毎回コピーしない。cache_data だと再表示のたびに数秒かかる）。中身は書き換えないこと
@st.cache_resource(max_entries=1, show_spinner="データを読み込んでいます…")
def stats_data(mtime: float) -> dict | None:
    """画面「データ分析」用の軽いデータ（keiba.stats.build_stats_frame で作ったファイル）。"""
    from keiba.stats import load_stats_frame
    return load_stats_frame(CFG)


@st.cache_resource(show_spinner="モデルと履歴データを準備しています…")
def predictor():
    from keiba.predict import Predictor
    return Predictor(CFG)


@st.cache_data(ttl=600)
def db_status() -> dict:
    c = db.read_sql(ENGINE, """
        SELECT (SELECT COUNT(*) FROM races) AS races, (SELECT COUNT(*) FROM entries) AS entries,
               (SELECT COUNT(*) FROM horses) AS horses,
               (SELECT COUNT(*) FROM horses WHERE detail_fetched IN (1, true)) AS horses_detail,
               (SELECT MIN(date) FROM races) AS first, (SELECT MAX(date) FROM races) AS last,
               (SELECT COUNT(*) FROM races r WHERE EXISTS (SELECT 1 FROM odds o
                                                            WHERE o.race_id = r.race_id AND o.status = 'result'))
                   AS odds_races
    """).iloc[0]
    return {k: c[k] for k in c.index}


@st.cache_data(ttl=300)
def race_results(race_ids: tuple) -> dict:
    """確定した着順と払戻。{race_id: {"pos": {馬番: 着順}, "pay": DataFrame}}（結果がまだのレースは含めない）"""
    ids = [str(r) for r in race_ids if r and str(r).isalnum()]
    if not ids:
        return {}
    ph = ",".join(f"'{r}'" for r in ids)
    ent = db.read_sql(ENGINE, f"SELECT race_id, horse_no, finish_pos FROM entries WHERE race_id IN ({ph})")
    pay = db.read_sql(ENGINE, f"SELECT race_id, bet_type, combination, payout FROM payouts WHERE race_id IN ({ph})")
    out = {}
    for rid, g in ent.groupby("race_id"):
        if g["finish_pos"].notna().any():
            out[rid] = {"pos": {int(h): (None if pd.isna(f) else int(f)) for h, f in zip(g["horse_no"], g["finish_pos"])},
                        "pay": pay[pay["race_id"] == rid]}
    return out


def _combo_html(bet_type: str, combo: str) -> str:
    sep = "→" if bet_type in ("馬単", "三連単") else "-"
    return '<span class="tk-combo">' + sep.join(f'<span class="tk-box">{x}</span>' for x in str(combo).split("-")) + "</span>"


def ticket_html(race: dict, bets: list, result: dict | None) -> str:
    """勝負馬券を券種ごとに馬券風のカードにする。結果があれば的中・ハズレと払戻を付ける。"""
    pay = {}
    if result is not None:
        pr = result["pay"]
        pay = {(b, c): p for b, c, p in zip(pr["bet_type"], pr["combination"], pr["payout"])}
    d = str(race.get("date") or "")[:10]
    try:
        dd = dt.date.fromisoformat(d)
        d = f"{dd.year}.{dd.month}.{dd.day}"
    except ValueError:
        pass
    left = (f'<div class="tk-l"><div class="tk-date">{d}</div><div class="tk-venue">{race.get("venue") or ""}</div>'
            f'<div class="tk-r"><b>{race.get("race_no") or ""}</b>レース</div>'
            f'<div class="tk-name">{race.get("race_name") or ""}</div></div>')
    by_type: dict = {}
    for b in bets:
        by_type.setdefault(b["券種"], []).append(b)
    html = []
    for bt, bs in by_type.items():
        rows, total, back = [], 0, 0.0
        for b in bs:
            amt = int(b.get("金額") or 0)
            got = pay.get((bt, str(b["買い目"])), 0) * amt / 100
            total, back = total + amt, back + got
            rows.append(f'<div class="tk-row{" hit" if got > 0 else ""}">{_combo_html(bt, b["買い目"])}'
                        f'<span class="tk-amt">{amt:,}円</span></div>')
        if result is None:
            state, stamp, paytxt = "", "", '<span class="pay">結果待ち</span>'
        elif back > 0:
            state, stamp = " hit", '<div class="tk-stamp">的中</div>'
            paytxt = f'<span class="pay" style="color:#c8281e">払戻 {back:,.0f}円</span>'
        else:
            state, stamp, paytxt = " miss", '<div class="tk-stamp">ハズレ</div>', '<span class="pay">払戻 0円</span>'
        html.append(f'<div class="tk{state}">{left}<div class="tk-type">{bt}</div><div class="tk-c">{"".join(rows)}'
                    f'<div class="tk-foot"><span>合計 {total:,}円</span>{paytxt}</div></div>{stamp}</div>')
    return "".join(html)


def compare_table(horses: pd.DataFrame, result: dict) -> pd.DataFrame:
    """予想着順と実際の着順を並べた表（予想着順が無い古い予想は推定勝率の順）。"""
    h = horses.copy()
    if "予想着順" not in h:
        h = h.sort_values("推定勝率", ascending=False)
        h["予想着順"] = range(1, len(h) + 1)
    act = h["馬番"].map(lambda n: result["pos"].get(int(n)))
    h["実際の着順"] = pd.array(act, dtype="Int64")
    h["ずれ"] = h["実際の着順"] - pd.array(h["予想着順"], dtype="Int64")
    keep = [c for c in ("予想着順", "実際の着順", "ずれ", "印", "馬番", "馬名", "単勝オッズ", "人気") if c in h]
    return h.sort_values("予想着順")[keep].reset_index(drop=True)


def horse_view(horses: pd.DataFrame, result: dict | None) -> pd.DataFrame:
    """1頭1行：予想の順位・印・推定勝率・オッズ・人気・実際の着順（結果がまだなら空）を並べた表。"""
    h = horses.copy()
    if "予想着順" not in h:
        h = h.sort_values("推定勝率", ascending=False)
        h["予想着順"] = range(1, len(h) + 1)
    pos = (result or {}).get("pos", {})
    h["着順"] = pd.array([pos.get(int(n)) for n in h["馬番"]], dtype="Int64")
    h["推定勝率"] = h["推定勝率"].astype(float) * 100 if "推定勝率" in h else np.nan
    out = pd.DataFrame({"予想": h["予想着順"].astype(int), "印": h.get("印", ""), "馬番": h["馬番"].astype(int),
                        "馬名": h["馬名"], "推定勝率": h["推定勝率"], "単勝オッズ": h.get("単勝オッズ"),
                        "人気": pd.array(h.get("人気"), dtype="Int64") if "人気" in h else pd.NA, "着順": h["着順"]})
    return out.sort_values("予想").reset_index(drop=True)


HORSE_VIEW_CFG = {
    "予想": st.column_config.NumberColumn(help="モデルの予想順位"),
    "推定勝率": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=60,
                                             help="モデルが見た勝つ確率"),
    "単勝オッズ": st.column_config.NumberColumn(format="%.1f 倍"),
    "着順": st.column_config.NumberColumn(help="実際の着順（結果がまだなら空）"),
}


def result_line(result: dict, horses: pd.DataFrame) -> str:
    """「結果 1着 8◎ 2着 5 3着 7○」と、予想との順位相関。"""
    marks = dict(zip(horses["馬番"].astype(int), horses["印"])) if "印" in horses else {}
    top = sorted((f, n) for n, f in result["pos"].items() if f and f <= 3)
    parts = [f'{f}着 <b>{n}</b>{marks.get(n) or ""}' for f, n in top]
    t = compare_table(horses, result).dropna(subset=["実際の着順"])
    rho = ""
    if len(t) >= 4:
        r = t["予想着順"].astype(float).rank().corr(t["実際の着順"].astype(float).rank())
        rho = f'　<span class="kpi-note">予想との順位相関 {r:.2f}</span>'
    return f'<div class="res-line">結果　{"　".join(parts)}{rho}</div>'


@st.cache_resource(ttl=6 * 3600, show_spinner="バックテストのデータを読み込んでいます…", max_entries=2)
def backtest_inputs(path: str, mtime: float):
    """成績タブ用：walk-forward の予測・出走表・確定オッズ・払戻（予測ファイルが変わるまで使い回す）。"""
    from keiba.backtest import load_market
    pred = pd.read_csv(path, dtype={"race_id": str, "horse_id": str})
    ids = list(pred["race_id"].unique())
    ent = db.read_sql(ENGINE, "SELECT e.race_id, e.horse_no, r.date, e.odds_win, e.popularity FROM entries e "
                              "JOIN races r ON r.race_id=e.race_id")
    ent = ent[ent["race_id"].isin(set(ids))]
    ent["date"] = pd.to_datetime(ent["date"])
    odds, pays = load_market(ENGINE, ids)
    return pred, ent, odds, pays


@st.cache_resource(ttl=600, show_spinner=False)
def current_model():
    """採用中のモデル（読み込みに数秒かかるので使い回す。10分ごとに読み直し）。"""
    from keiba.model import load_current
    try:
        return load_current(CFG)
    except Exception:  # noqa: BLE001
        return None


def model_meta() -> dict | None:
    cur = current_model()
    return cur.meta if cur else None


@st.cache_resource(ttl=6 * 3600, max_entries=16, show_spinner="バックテストを計算しています…")
def cached_backtest(path: str, mtime: float, strategies: tuple, alpha: float) -> dict:
    """成績タブのバックテスト（同じ条件なら計算し直さない。ほかのタブを触っても待たされない）。"""
    from keiba.backtest import run_backtest
    pred, ent, odds, pays = backtest_inputs(path, mtime)
    return run_backtest(pred, ent, odds, pays, list(strategies), alpha=alpha)


def prediction_files() -> dict[str, Path]:
    if not REPORT_DIR.exists():
        return {}
    return {p.stem.replace("predictions_", ""): p for p in sorted(REPORT_DIR.glob("predictions_*.json"))}


# ======================================================================= サイドバー（状態表示）
with st.sidebar:
    st.markdown("## 🏇 競馬予想")
    if CFG.get("betting", {}).get("strategy", "market_win") == "market_win":
        budget = 10000
    else:
        budget = st.number_input("1レースの予算（円）", 1000, 1_000_000, 10000, step=1000,
                                 help="買い目の金額は 1/4 ケリーで配分します。1レースで使うのは最大で予算の半分です。")

    meta = model_meta()
    s = db_status()
    st.markdown("#### 状態")
    if meta is None:
        st.markdown(badge("! モデルなし", "warn"), unsafe_allow_html=True)
        st.caption("『データ・モデル』で学習してください。")
    else:
        m = meta.get("metrics", {})
        ll, mk, a = m.get("logloss_win"), m.get("logloss_win_market"), meta.get("market_alpha")
        mm = m.get("market_model") or {}
        if mm.get("logloss_win") is not None and mm["logloss_win"] < mm.get("logloss_win_market", 0):
            st.markdown(badge("✓ 予想は使える状態", "buy"), unsafe_allow_html=True)
        elif ll is not None and mk is not None and ll < mk:
            st.markdown(badge("✓ 予想は使える状態", "buy"), unsafe_allow_html=True)
        elif a:
            st.markdown(badge("△ 市場と合わせて使う状態", "warn"), unsafe_allow_html=True)
        else:
            st.markdown(badge("✕ 市場に負けている", "bad"), unsafe_allow_html=True)
            st.caption("今はオッズ以上の情報を持てていないため、買い候補はほとんど出ません。")
        st.caption(f"モデル：{meta.get('data_until')} までのデータで学習")
    st.caption(f"データ：{s['last'] or '-'} のレースまで")
    st.caption("買い方：単勝で狙い目の馬を軸に、単勝・複勝・ワイド・三連複。金額は『今日の予想』の予算から自動で配分。")

    with st.expander("詳しい数字"):
        if meta is not None:
            if mm.get("logloss_win") is not None:
                st.caption(f"勝率の誤差 {mm['logloss_win']:.4f}（オッズだけ {mm.get('logloss_win_market', 0):.4f}）。"
                           "小さいほど正確。差はわずかなので、買い候補は約10レースに1回です。")
            st.caption(f"版 {meta['version']}｜合成比率 α={a}")
            if m.get("top1_win_hit") is not None:
                st.caption(f"検証：◎の勝率 {m['top1_win_hit']:.0%}（1番人気 {m.get('fav_win_hit') or 0:.0%}）")
            o, om = m.get("order_blend") or m.get("order") or {}, m.get("order_market") or {}
            if o:
                st.caption(f"着順の一致度：順位相関 {o['spearman']:.3f}（人気順 {om.get('spearman', float('nan')):.3f}）・"
                           f"上位3頭の的中 {o['top3_overlap']:.0%}（人気順 {om.get('top3_overlap', float('nan')):.0%}）")
        st.caption(f"{int(s['races']):,} レース（{s['first'] or '-'} 〜 {s['last'] or '-'}）")
        hd, h = int(s["horses_detail"]), int(s["horses"])
        st.progress(hd / h if h else 0.0, text=f"馬の詳細 {hd:,} / {h:,}")
        st.caption(f"確定オッズのあるレース {int(s['odds_races']):,}")
        if st.button("表示を更新", use_container_width=True):
            db_status.clear()
            st.rerun()

# 画面の切り替え：選んだ画面のコードだけを動かす（st.tabs は全タブを毎回計算するため遅い）
PAGES = ["📋 今日の予想", "🏟️ 会場別", "🔍 レース詳細", "🧮 損しない買い方", "🏁 レース結果", "🎯 成績と目標", "📊 データ分析",
         "⚙️ データ・モデル"]
if "page" not in st.session_state:
    _qp = st.query_params.get("p")
    st.session_state["page"] = PAGES[int(_qp)] if _qp and _qp.isdigit() and int(_qp) < len(PAGES) else PAGES[0]
PAGE = st.segmented_control("画面", PAGES, key="page", label_visibility="collapsed") or PAGES[0]
st.query_params["p"] = str(PAGES.index(PAGE))

# ======================================================================= 今日の予想
def _job_running() -> bool:
    p = st.session_state.get("day_job")
    return p is not None and p.poll() is None


def start_day_job(args: list[str]) -> None:
    log = resolve_path(CFG, "data/logs/app_predict.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        st.session_state["day_job"] = subprocess.Popen([sys.executable, "-m", "keiba", *args], cwd=ROOT,
                                                       stdout=f, stderr=subprocess.STDOUT)
    st.session_state["day_job_seen"] = True


def read_day_status() -> dict:
    p = resolve_path(CFG, "data/logs/day_status.json")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def day_job_panel() -> None:
    """予想を作っている間は数秒ごとに進み具合を表示し、終わったら画面を更新する（画面は固まらない）。"""
    running = _job_running()

    @st.fragment(run_every=2 if running else None)
    def _panel():
        s = read_day_status()
        if _job_running():
            total = s.get("total") or 0
            frac = min(1.0, (s.get("done") or 0) / total) if total else 0.0
            st.progress(frac, text=f"{s.get('date', '')}：{s.get('step', '準備中')}"
                                   + (f"（{s.get('done')}/{total}）" if total else "") + "…")
        elif st.session_state.pop("day_job_seen", False):
            st.rerun()
        elif s.get("state") == "error":
            st.error(f"前回の予想は失敗しました：{s.get('step')}（data/logs/app_predict.log）")
    _panel()


def _plan_history(files: dict, budget: float, rule: dict) -> pd.DataFrame:
    from keiba.dayplan import allocate_day, day_reserves, settle, split_day
    hist = []
    for d_, pth in sorted(files.items()):
        rs = json.loads(pth.read_text(encoding="utf-8"))["races"]
        b_, _, _ = split_day(rs, rule)
        pl = settle(allocate_day(b_, budget, rule, day_reserves(rs)),
                    race_results(tuple(x["race"].get("race_id") for x in rs)))
        fin = pl[pl["結果"] != "結果待ち"] if len(pl) else pl
        hist.append({"日付": d_, "買い": len(pl), "的中": int((fin["結果"] == "的中").sum()) if len(fin) else 0,
                     "購入額": int(fin["金額"].sum()) if len(fin) else 0,
                     "払戻": int(fin["払戻"].sum()) if len(fin) else 0})
    return pd.DataFrame(hist)


if PAGE == "📋 今日の予想":
    from keiba.dayplan import allocate_day, day_reserves, day_rule, settle, split_day
    rule = day_rule(CFG)
    files = prediction_files()
    today = dt.date.today()
    if "day_date" not in st.session_state:
        st.session_state["day_date"] = dt.date.fromisoformat(
            next((d for d in sorted(files) if d >= str(today)), max(files) if files else str(today)))
    c1, c2, c3, c4 = st.columns([2, 2, 1.4, 1.4])
    sel_date = c1.date_input("開催日", key="day_date", format="YYYY/MM/DD")
    day_budget = c2.number_input("この日の予算（円）", 100, 10_000_000, 10000, step=1000, key="day_budget",
                                 help="買い候補に自動で配分します（期待値の高い馬に多め、1点は予算の"
                                      f"{rule['cap']:.0%}まで、{rule['unit']}円単位）。買い候補が少ない日は使い切りません。")
    sel = str(sel_date)
    have = sel in files
    c3.markdown("<div class='sp'></div>", unsafe_allow_html=True)
    c4.markdown("<div class='sp'></div>", unsafe_allow_html=True)
    busy = _job_running()
    if c3.button("予想を作る" if not have else "作り直す", type="primary" if not have else "secondary",
                 use_container_width=True, disabled=busy,
                 help="出馬表・オッズを取得して全レースを予想します（約5分）。"):
        start_day_job(["auto-predict", "--date", sel, "--budget", str(int(day_budget)), "--no-results"])
        st.rerun()
    if c4.button("オッズを更新", use_container_width=True, disabled=busy or not have,
                 type="primary" if have else "secondary",
                 help="オッズだけ取り直して、買い候補と配分を判断し直します（1〜2分）。"):
        start_day_job(["day-refresh", "--date", sel, "--budget", str(int(day_budget))])
        st.rerun()
    day_job_panel()

    if not have:
        st.info(f"{sel} の予想はまだありません。『予想を作る』を押してください"
                "（土日の朝 8:40 には自動で作ります）。")
    else:
        data = json.loads(files[sel].read_text(encoding="utf-8"))
        races = data["races"]
        buys, watch, skips = split_day(races, rule)
        plan = allocate_day(buys, day_budget, rule, day_reserves(races))
        if len(plan):
            skips = skips[~skips["race_id"].isin(set(plan["race_id"]))]
        results = race_results(tuple(r["race"].get("race_id") for r in races))
        plan = settle(plan, results)
        spent = int(plan["金額"].sum()) if len(plan) else 0
        done = plan[plan["結果"] != "結果待ち"] if len(plan) else plan
        kpis = [("予算", f"{int(day_budget):,} 円"), ("使う額", f"{spent:,} 円"),
                ("買い候補", f"{int((plan['区分'] != '準候補').sum()) if len(plan) else 0} 点"
                            + (f"＋準候補 {int((plan['区分'] == '準候補').sum())}" if len(plan) and
                               (plan["区分"] == "準候補").any() else "")),
                ("見送り", f"{len(skips)} レース")]
        tone = [""] * 4
        if len(done):
            back = float(done["払戻"].sum())
            gain = back - float(done["金額"].sum())
            kpis[3] = ("結果（確定分）", f"{gain:+,.0f} 円（{back / done['金額'].sum():.0%}）")
            tone[3] = " good" if gain >= 0 else " bad"
        st.markdown('<div class="kpis">' + "".join(
            f'<div class="kpi{t}"><div class="kpi-l">{k}</div><div class="kpi-v">{v}</div></div>'
            for (k, v), t in zip(kpis, tone)) + "</div>", unsafe_allow_html=True)
        # 次にすること（迷わないように1行で）
        waiting = int((plan["結果"] == "結果待ち").sum()) if len(plan) else 0
        if plan.empty:
            nxt = "買い候補はありません。締切前に『オッズを更新』すると出ることがあります。下の「注目」も確認してください。"
        elif waiting:
            nxt = (f"買う前に『オッズを更新』→ 下の「買い候補」{waiting}点を発走の早い順に購入"
                   f"（合計 {int(plan.loc[plan['結果'] == '結果待ち', '金額'].sum()):,} 円）。")
        else:
            nxt = "この日のレースはすべて結果が出ました。答え合わせは下の表とレースごとの予想で確認できます。"
        st.markdown(f'<div class="next">▶ {nxt}</div>', unsafe_allow_html=True)
        odds_at = sorted({str(r.get("odds_status") or "").split("（")[1][:11]
                          for r in races if "（" in str(r.get("odds_status") or "")})
        st.caption(f"予想 {data.get('created_at', '-').replace('T', ' ')}｜モデル {data.get('model')}｜"
                   + (f"オッズ {odds_at[0]}〜{odds_at[-1]} 時点" if odds_at else "オッズなし")
                   + "｜オッズは締切まで動くので、買う前に『オッズを更新』してください。")

        st.markdown("#### 買い候補")
        if plan.empty:
            st.success("この日は買い候補がありません。条件に届かないレースを見送るのも大切な戦略です。")
        else:
            show = pd.DataFrame({
                "発走": plan["発走"], "レース": plan["レース"],
                "券種": plan["券種"] + np.where(plan["区分"] == "準候補", "（準）",
                                                np.where(plan["区分"] == "直前追加", "（直前）", "")),
                "買い目": plan["買い目"].astype(str).str.replace("-", "－"), "軸の馬": plan["馬名"],
                "金額": plan["金額"], "オッズ": plan["オッズ"],
                "結果": plan["結果"].map({"的中": "✅ 的中", "ハズレ": "－ ハズレ", "結果待ち": "⏳ 結果待ち"}),
                "払戻": plan["払戻"]})
            st.dataframe(show, hide_index=True, use_container_width=True, column_config={
                "オッズ": st.column_config.NumberColumn(format="%.1f 倍"), "金額": YEN, "払戻": YEN,
                "券種": st.column_config.TextColumn(help="（準）＝準候補。買い候補が少ない日に最低額で足した買い目。"
                                                       "（直前）＝発走10分前の見直しで最新オッズから新しく買いになった買い目")})
            with st.expander("この表の見方・買い方の説明・詳しい数字"):
                bt_sum = plan.groupby("券種", sort=False)["金額"].agg(["size", "sum"])
                st.markdown("\n".join([
                    "- **買い方**：単勝で狙い目の馬（軸）を決め、単勝・複勝・ワイド（人気上位3頭へ）・"
                    "三連複（人気上位2頭と）を買います。",
                    "- **内訳**：" + "、".join(f"{k} {int(v['size'])}点 {int(v['sum']):,}円"
                                              for k, v in bt_sum.iterrows()),
                    "- **（準）準候補**：買い候補が少ない日に、最低額で足した買い目。利益を狙うものではなく、"
                    "年によって結果が大きくぶれます（config.yaml の day_plan で変更）。",
                    "- **（直前）直前追加**：発走10分前に最新オッズで見直して、新しく買いになった買い目。"
                    "前に出した買い目は消さず、予算の残りから金額を配ります。",
                    "- 複勝・ワイドのオッズは下限の値です。"]))
                det = plan[["発走", "レース", "区分", "券種", "買い目", "馬番", "勝率", "期待値"]].rename(
                    columns={"馬番": "軸", "勝率": "的中確率"}).copy()
                det["的中確率"] = det["的中確率"] * 100
                st.dataframe(det, hide_index=True, use_container_width=True, column_config={
                    "的中確率": PCT, "期待値": st.column_config.NumberColumn(format="%.2f", help="的中確率×オッズ")})
        st.markdown(f"#### 注目（オッズ次第） {len(watch)} 頭")
        if watch.empty:
            st.caption("ありません。")
        else:
            st.caption("締切前にオッズが「買いになるオッズ」以上になっていたら、買い候補になります。")
            st.dataframe(watch[["発走", "レース", "馬番", "馬名", "今のオッズ", "買いになるオッズ"]],
                         hide_index=True, use_container_width=True, column_config={
                             "今のオッズ": st.column_config.NumberColumn(format="%.1f 倍"),
                             "買いになるオッズ": st.column_config.NumberColumn(format="%.1f 倍以上")})
        with st.expander(f"見送り {len(skips)} レース（理由つき）"):
            st.dataframe(skips[["発走", "レース", "レース名", "理由"]], hide_index=True, use_container_width=True,
                         height=min(400, 38 + 35 * max(1, len(skips))))

        # ---- レースごとの予想（配分した金額で馬券を表示）
        tickets: dict = {}
        for r_, bt_, c_, a_ in (zip(plan["race_id"], plan["券種"], plan["買い目"], plan["金額"]) if len(plan) else []):
            tickets.setdefault(r_, []).append({"券種": bt_, "買い目": str(c_), "金額": int(a_)})
        st.markdown("#### レースごとの予想")
        f1, f2 = st.columns([2, 3])
        only = f1.segmented_control("表示", ["買い候補だけ", "すべて"],
                                    default="すべて" if plan.empty else "買い候補だけ", key="today_filter") or "すべて"
        venues = sorted({r["race"].get("venue") for r in races if r["race"].get("venue")})
        vsel = f2.pills("競馬場", venues, selection_mode="multi", default=venues, key="today_venues") or venues
        buy_ids = set(plan["race_id"]) if len(plan) else set()
        shown = [r for r in races if r["race"].get("venue") in vsel
                 and (only == "すべて" or r["race"].get("race_id") in buy_ids)]
        shown.sort(key=lambda r: (r["race"].get("start_time") or "99:99", r["race"].get("venue") or ""))
        cols = st.columns(3)
        for i, r in enumerate(shown):
            race = r["race"]
            rid = race.get("race_id")
            bets = tickets.get(rid, [])
            with cols[i % 3].container(border=True):
                st.markdown(
                    f'<div class="rc-head"><span class="rc-no">{race.get("venue", "")}{race.get("race_no", "")}R</span>'
                    f'<span>{race.get("start_time") or ""}</span>'
                    f'{decision_badge("購入候補あり" if bets else "見送り推奨")}'
                    f'{upset_badge(r["upset"].get("スコア"))}</div>'
                    f'<div class="rc-name">{race.get("race_name") or ""}</div>'
                    f'<div class="rc-sub">{race.get("surface") or ""}{race.get("distance") or ""}m・'
                    f'{race.get("field_size") or "?"}頭・{race.get("class_code") or ""}'
                    f'・{r["pace"].get("ペース") or ""}ペース予想</div>', unsafe_allow_html=True)
                marks = [h for h in r["horses"] if h.get("印") in ("◎", "○", "▲")]
                lines = []
                for h in marks:
                    odds = f'{h["単勝オッズ"]:.1f}倍' if h.get("単勝オッズ") else "オッズなし"
                    lines.append(f'<b>{h["印"]}</b>{int(h["馬番"])} {h.get("馬名") or ""}'
                                 f'　<span class="kpi-note">勝率{(h.get("推定勝率") or 0):.0%}・{odds}</span>')
                res = results.get(rid)
                if res is not None:
                    lines = [ln + f'　→ <b style="width:auto">{res["pos"].get(int(h["馬番"])) or "-"}着</b>'
                             for ln, h in zip(lines, marks)]
                st.markdown(f'<div class="marks">{"<br>".join(lines)}</div>', unsafe_allow_html=True)
                if res is not None:
                    st.markdown(result_line(res, pd.DataFrame(r["horses"])), unsafe_allow_html=True)
                if bets:
                    st.markdown(f"**勝負馬券 {len(bets)}点・{sum(b['金額'] for b in bets):,}円**")
                    st.markdown(ticket_html(race, bets, res), unsafe_allow_html=True)
                else:
                    reason = skips.loc[skips["race_id"] == rid, "理由"]
                    if len(reason):
                        st.caption(reason.iloc[0])
                with st.expander("全馬：推定勝率・予想・着順" if res is not None else "全馬：推定勝率・予想"):
                    st.dataframe(horse_view(pd.DataFrame(r["horses"]), res), hide_index=True,
                                 use_container_width=True, column_config=HORSE_VIEW_CFG)
                    for n, ctext in list(r.get("comments", {}).items())[:5]:
                        st.caption(f"{n}番：{ctext}")
                    for h in r["upset"].get("穴馬候補", []):
                        st.caption(f"穴馬候補 {h.get('馬番')} {h.get('馬名')}（{h.get('人気')}番人気）：{h.get('理由')}")
                    for n in r.get("notes", []):
                        st.caption(f"⚠ {n}")

        # ---- この日の全馬を1つの表で（レース・推定勝率・予想・着順）
        with st.expander("この日の全馬を1つの表で見る（推定勝率・予想・着順）"):
            allh = []
            for r in sorted(races, key=lambda r: (r["race"].get("start_time") or "99:99", r["race"].get("venue") or "")):
                if not r.get("horses"):
                    continue
                v = horse_view(pd.DataFrame(r["horses"]), results.get(r["race"].get("race_id")))
                v.insert(0, "レース", f'{r["race"].get("venue", "")}{r["race"].get("race_no", "")}R')
                v.insert(0, "発走", r["race"].get("start_time") or "")
                allh.append(v)
            if allh:
                av = pd.concat(allh, ignore_index=True)
                g1, g2 = st.columns([2, 3])
                top_only = g1.toggle("各レースの予想3位まで", value=True, key="all_top3")
                if top_only:
                    av = av[av["予想"] <= 3]
                if av["着順"].notna().any():
                    hit1 = av[(av["予想"] == 1) & av["着順"].notna()]
                    g2.caption(f"予想1位の馬：1着 {int((hit1['着順'] == 1).sum())} / {len(hit1)} レース、"
                               f"3着以内 {int((hit1['着順'] <= 3).sum())} レース")
                st.dataframe(av, hide_index=True, use_container_width=True, height=480, column_config=HORSE_VIEW_CFG)

        # ---- これまでの答え合わせ（同じ予算・同じ配り方で、保存してある全部の日を計算し直す）
        with st.expander("これまでの答え合わせ（この配り方で買っていたら）"):
            hdf = _plan_history(files, day_budget, rule)
            if hdf.empty or hdf["購入額"].sum() == 0:
                st.caption("結果の出た買い候補はまだありません。")
            else:
                hdf["回収率"] = hdf["払戻"] / hdf["購入額"].replace(0, np.nan) * 100
                tot = hdf[["買い", "的中", "購入額", "払戻"]].sum()
                st.markdown(f"合計：{int(tot['購入額']):,} 円 → {int(tot['払戻']):,} 円"
                            f"（回収率 **{tot['払戻'] / tot['購入額']:.0%}**・的中 {int(tot['的中'])}/{int(tot['買い'])}）")
                st.dataframe(hdf.sort_values("日付", ascending=False), hide_index=True, use_container_width=True,
                             column_config={"購入額": YEN, "払戻": YEN, "回収率": PCT})
            st.caption("オッズ入りモデルの勝率が無い古い予想の日は、買い候補が出ないため数に入りません。")

# ======================================================================= 会場別（1日・1会場の全レース）
def big_tickets_html(race: dict, bets: list, result: dict | None, names: dict) -> str:
    """大きく見やすい買い目カード（1点＝1枚）。馬番の下に馬名、金額と結果を大きく表示。"""
    pay = {}
    if result is not None:
        pr = result["pay"]
        pay = {(b, str(c)): p for b, c, p in zip(pr["bet_type"], pr["combination"], pr["payout"])}
    out = []
    for b in bets:
        bt, combo, amt = b["券種"], str(b["買い目"]), int(b.get("金額") or 0)
        sep = "→" if bt in ("馬単", "三連単") else "－"
        nums = combo.split("-")
        horses = "".join(f'<div class="bt-h"><div class="bt-n">{n}</div><div class="bt-nm">{names.get(int(n), "")}</div></div>'
                         + (f'<div class="bt-sep">{sep}</div>' if i < len(nums) - 1 else "")
                         for i, n in enumerate(nums))
        got = pay.get((bt, combo), 0) * amt / 100 if result is not None else None
        if got is None:
            state, foot = "", '<span class="bt-wait">結果待ち</span>'
        elif got > 0:
            state, foot = " hit", f'<span class="bt-res">的中　払戻 {got:,.0f}円</span>'
        else:
            state, foot = " miss", '<span class="bt-res">ハズレ</span>'
        tag = ('<span class="bt-tag">準候補</span>' if b.get("区分") == "準候補" else
               '<span class="bt-tag bt-late">直前追加</span>' if b.get("区分") == "直前追加" else "")
        odds = f'{b["オッズ"]:.1f}倍' if b.get("オッズ") else ""
        out.append(
            f'<div class="bt{state}"><div class="bt-top"><span class="bt-type">{bt}</span>{tag}'
            f'<span class="bt-race">{race.get("venue", "")}{race.get("race_no", "")}R</span></div>'
            f'<div class="bt-combo">{horses}</div>'
            f'<div class="bt-bottom"><span class="bt-amt">{amt:,}円</span><span class="bt-odds">{odds}</span>{foot}</div></div>')
    return '<div class="bt-wrap">' + "".join(out) + "</div>"


if PAGE == "🏟️ 会場別":
    from keiba.dayplan import allocate_day, day_reserves, day_rule, settle, split_day
    vrule = day_rule(CFG)
    vfiles = prediction_files()
    if not vfiles:
        st.info("予想がまだありません。『今日の予想』で予想を作ってください。")
    else:
        vdates = sorted(vfiles, reverse=True)
        today_s = str(dt.date.today())
        v1, v2, v3 = st.columns([1.3, 2.5, 1.3], vertical_alignment="bottom")
        vdate = v1.selectbox("開催日", vdates, index=vdates.index(today_s) if today_s in vdates else 0, key="v_date")
        vdata = json.loads(vfiles[vdate].read_text(encoding="utf-8"))
        vraces = vdata["races"]
        vvenues = sorted({r["race"].get("venue") for r in vraces if r["race"].get("venue")})
        vsel = v2.segmented_control("会場", vvenues, default=vvenues[0] if vvenues else None, key=f"v_venue_{vdate}")
        vbudget = v3.number_input("この日の予算（円）", 100, 10_000_000, int(st.session_state.get("day_budget", 10000)),
                                  1000, key="v_budget", help="『今日の予想』と同じ配り方で、1日の予算を全会場の買い目に配ります")
        if not vsel:
            st.info("会場を選んでください。")
        else:
            # 金額は1日全体で配る（今日の予想と同じ）→ この会場の分だけを表示
            buys, _, skips = split_day(vraces, vrule)
            plan = allocate_day(buys, vbudget, vrule, day_reserves(vraces))
            vres = race_results(tuple(r["race"].get("race_id") for r in vraces))
            plan = settle(plan, vres)
            mine = [r for r in vraces if r["race"].get("venue") == vsel]
            mine.sort(key=lambda r: int(r["race"].get("race_no") or 0))
            ids = {r["race"]["race_id"] for r in mine}
            vp = plan[plan["race_id"].isin(ids)] if len(plan) else plan
            done = vp[vp["結果"] != "結果待ち"] if len(vp) else vp

            k = [st.grid(4, min_column_width=150)] * 4  # スマホでは2列×2段に折り返す
            k[0].metric("レース", f"{len(mine)} R", border=True)
            k[1].metric("買うレース", f"{vp['race_id'].nunique() if len(vp) else 0} R", border=True)
            k[2].metric("この会場の金額", f"{int(vp['金額'].sum()) if len(vp) else 0:,} 円", border=True)
            if len(done):
                g = float(done["払戻"].sum()) - float(done["金額"].sum())
                k[3].metric("結果（確定分）", f"{g:+,.0f} 円（{done['払戻'].sum() / done['金額'].sum():.0%}）", border=True)
            else:
                k[3].metric("結果（確定分）", "—", border=True)
            st.caption(f"{vdate} {vsel}｜予想 {vdata.get('created_at', '-').replace('T', ' ')}｜"
                       "オッズは締切まで動くので、買う前に『今日の予想』で『オッズを更新』してください。")

            # ---- この会場の買い目（大きく）
            st.markdown(f"#### {vsel}の買い目")
            if vp.empty:
                st.success("この会場は買い目がありません（すべて見送り）。")
            else:
                for r in mine:
                    rid = r["race"]["race_id"]
                    rb = vp[vp["race_id"] == rid]
                    if rb.empty:
                        continue
                    race = r["race"]
                    names = {int(h["馬番"]): h.get("馬名") or "" for h in r["horses"]}
                    st.markdown(f'<div class="bt-head"><b>{race.get("race_no")}R</b>　{race.get("start_time") or ""}　'
                                f'{race.get("race_name") or ""}<span class="bt-sum">{len(rb)}点・{int(rb["金額"].sum()):,}円'
                                f'</span></div>', unsafe_allow_html=True)
                    st.markdown(big_tickets_html(race, rb.to_dict("records"), vres.get(rid), names),
                                unsafe_allow_html=True)

            # ---- 全レースの予想（1Rから順に）
            st.markdown(f"#### {vsel}の全レース")
            only_top = st.toggle("各レースの予想5位までを表示（オフで全頭）", value=True, key="v_top5")
            for r in mine:
                race, rid = r["race"], r["race"]["race_id"]
                rb = vp[vp["race_id"] == rid] if len(vp) else vp
                res = vres.get(rid)
                with st.container(border=True):
                    badge_ = decision_badge("購入候補あり" if len(rb) else "見送り推奨")
                    st.markdown(
                        f'<div class="rc-head"><span class="rc-no">{race.get("race_no")}R</span>'
                        f'<span>{race.get("start_time") or ""}</span><span class="rc-name">{race.get("race_name") or ""}</span>'
                        f'{badge_}{upset_badge((r.get("upset") or {}).get("スコア"))}</div>'
                        f'<div class="rc-sub">{race.get("surface") or ""}{race.get("distance") or ""}m・'
                        f'{race.get("field_size") or "?"}頭・{race.get("class_code") or ""}・'
                        f'{(r.get("pace") or {}).get("ペース") or ""}ペース予想</div>', unsafe_allow_html=True)
                    if res is not None:
                        st.markdown(result_line(res, pd.DataFrame(r["horses"])), unsafe_allow_html=True)
                    if len(rb):
                        st.markdown(f"**買い目 {len(rb)}点・{int(rb['金額'].sum()):,}円**：" + "、".join(
                            f"{x['券種']} {str(x['買い目']).replace('-', '－')}（{int(x['金額']):,}円）"
                            for _, x in rb.iterrows()))
                    else:
                        reason = skips.loc[skips["race_id"] == rid, "理由"]
                        st.caption("見送り：" + (reason.iloc[0] if len(reason) else "買い目なし"))
                    if r.get("horses"):
                        hv = horse_view(pd.DataFrame(r["horses"]), res)
                        if only_top:
                            hv = hv[hv["予想"] <= 5]
                        st.dataframe(hv, hide_index=True, column_config=HORSE_VIEW_CFG,
                                     height=38 + 35 * len(hv))

# ======================================================================= レース詳細
if PAGE == "🔍 レース詳細":
    st.caption("締切前に最新のオッズで予想し直すときに使います。")
    c1, c2, c3, c4 = st.columns([2, 2, 1, 1])
    today = dt.date.today()
    nxt = today if today.weekday() >= 5 else today + dt.timedelta(days=5 - today.weekday())
    pdate = c1.date_input("日付", nxt, key="p_date")
    venue = c2.selectbox("競馬場", list(VENUES.values()), index=4)
    rno = c3.number_input("R", 1, 12, 11)
    c4.markdown("<div class='sp'></div>", unsafe_allow_html=True)
    if c4.button("予想する", type="primary", use_container_width=True):
        try:
            pr = predictor()
            with st.spinner("出馬表・オッズを取得して予想しています…（初めての馬は血統の取得に時間がかかります）"):
                st.session_state["pred"] = pr.predict_race(str(pdate), venue, int(rno), budget=budget)
        except Exception as e:  # noqa: BLE001
            st.error(f"予想できませんでした：{e}")
    p = st.session_state.get("pred")
    if p is not None:
        r, u, s_ = p.race, p.upset, p.bet_summary
        with st.container(border=True):
            st.markdown(
                f'<div class="rc-head"><span class="rc-no">{r["venue"]}{r["race_no"]}R</span>'
                f'<span class="rc-name">{r["race_name"]}</span>{decision_badge(s_["判断"])}'
                f'{upset_badge(u["スコア"])}</div>'
                f'<div class="rc-sub">{r["date"]}｜{r["surface"]}{r["distance"]}m {r.get("direction") or ""}'
                f'{r.get("inout") or ""}｜{r.get("class_code") or ""}｜{r.get("field_size")}頭｜'
                f'馬場 {r.get("track_condition") or "未発表"}｜オッズ：{p.odds_status}</div>', unsafe_allow_html=True)
            res = race_results((r.get("race_id"),)).get(r.get("race_id"))
            if res is not None:
                st.markdown(result_line(res, p.table), unsafe_allow_html=True)
            if s_["判断"] == "購入候補あり":
                st.markdown(f"### 勝負馬券 {s_['点数']}点・合計 {s_['合計金額']:,} 円（平均期待値 {s_['平均期待値']}）")
                st.markdown(ticket_html(r, p.bets.to_dict("records"), res), unsafe_allow_html=True)
                st.dataframe(pct_cols(p.bets, ["推定確率"]).drop(columns=["ケリー"]), hide_index=True,
                             use_container_width=True, column_config={
                                 "推定確率": PCT, "オッズ": st.column_config.NumberColumn(format="%.1f"),
                                 "期待値": st.column_config.NumberColumn(format="%.2f"), "金額": YEN})
            else:
                st.markdown(f"**見送り推奨**：{s_['理由']}")
            for n in p.notes:
                st.warning(n, icon="⚠️")

        if res is not None:
            st.markdown("#### 推定勝率・予想・着順")
            st.dataframe(horse_view(p.table, res), hide_index=True, use_container_width=True,
                         column_config=HORSE_VIEW_CFG)
        st.markdown("#### 各馬の評価")
        tb = p.table.copy()
        st.dataframe(tb.drop(columns=["推定複勝率", "買い目用勝率"], errors="ignore"), hide_index=True,
                     use_container_width=True, column_config={
                         "推定勝率": st.column_config.ProgressColumn(
                             format="%.2f", min_value=0, max_value=max(0.3, float(tb["推定勝率"].max()))),
                         "単勝オッズ": st.column_config.NumberColumn(format="%.1f"),
                         "期待値(単)": st.column_config.NumberColumn(format="%.2f",
                                                                  help="1.0 を超えると理論上プラス"),
                         "根拠": st.column_config.TextColumn(width="large")})
        st.caption("推定勝率はモデルの予想（バーの長さ）。期待値は、オッズ入りモデルの勝率（買い目用勝率）×オッズ。")

        pc = p.pace
        with st.expander(f"展開予想：{pc['ペース']}ペース", expanded=False):
            st.write(pc["コメント"])
            st.write(f"逃げ候補：{', '.join(pc['逃げ候補']) or 'なし'}　／　先行候補：{', '.join(pc['先行候補']) or 'なし'}")
            st.table(pd.DataFrame([(k, "、".join(v)) for k, v in pc["隊列"].items() if v], columns=["位置", "馬"]))
            st.write(f"このコースで有利：脚質 **{pc['有利な脚質'] or 'データ不足'}** ／ 枠 **{pc['有利な枠'] or 'データ不足'}**"
                     f"（過去 {pc['コース過去レース数']} レース）")
            for name, tbl in pc["コース成績"].items():
                st.markdown(f"**{name}**")
                st.dataframe(pct_cols(tbl, ["勝率", "複勝率", "単勝回収率", "複勝回収率"]), use_container_width=True,
                             column_config={c: PCT for c in ("勝率", "複勝率", "単勝回収率", "複勝回収率")})
        with st.expander(f"荒れ度：{u['スコア']} / 100（{u['判定']}）"):
            st.progress(min(1.0, u["スコア"] / 100))
            st.dataframe(u["根拠"], hide_index=True, use_container_width=True)
            for h in u["穴馬候補"]:
                st.write(f"- 穴馬候補 {h['馬番']} {h['馬名']}（{h['人気']}番人気）：{h['理由']}")
        st.caption("期待値＝推定確率×オッズ。複勝・ワイドは下限オッズで計算。組み合わせの確率は推定勝率から Harville 法で計算。")

# ======================================================================= 損しない買い方
if PAGE == "🧮 損しない買い方":
    from keiba.dutch import (EXCLUSIVE, ORDERED, TYPE_CODE, combo_prob, drop_to_profit, dutch, make_combos,
                             summary as dutch_summary)
    st.caption("本命・対抗・穴を選んで資金を入れると、買い目のどれが当たっても払戻がほぼ同じになるように金額を分けます"
               "（オッズに反比例して配る「ダッチング」）。買い目が1つも当たらなければ資金はなくなります。")
    dfiles = prediction_files()
    if not dfiles:
        st.info("予想ファイルがありません。『今日の予想』で予想を作ると、ここでレースを選べます。")
    else:
        d1, d2 = st.columns([1.2, 3])
        dd = d1.selectbox("開催日", sorted(dfiles, reverse=True), key="dt_date")
        draces = json.loads(dfiles[dd].read_text(encoding="utf-8"))["races"]
        draces.sort(key=lambda r: (r["race"].get("start_time") or "99:99", r["race"].get("venue") or ""))
        dlabels = {r["race"]["race_id"]: f'{r["race"].get("start_time") or ""} {r["race"].get("venue", "")}'
                                         f'{r["race"].get("race_no", "")}R {r["race"].get("race_name") or ""}'
                   for r in draces}
        drid = d2.selectbox("レース", list(dlabels), format_func=dlabels.get, key="dt_race")
        dr = next(r for r in draces if r["race"]["race_id"] == drid)
        hs = pd.DataFrame(dr["horses"])
        hs["馬番"] = hs["馬番"].astype(int)
        names = {int(n): f"{int(n)} {m}" for n, m in zip(hs["馬番"], hs["馬名"])}
        win_file = {int(n): float(o) for n, o in zip(hs["馬番"], hs["単勝オッズ"]) if pd.notna(o)}

        e1, e2, e3, e4 = st.columns([3.2, 1.3, 1.2, 1.5])
        btype = e1.radio("券種", list(TYPE_CODE), horizontal=True, key="dt_type")
        dmode = e2.radio("買い方", ["ボックス", "本命を軸に流す"], key="dt_mode",
                         help="ボックス：選んだ馬の全組み合わせ。軸流し：本命を必ず含む組み合わせ（馬単・三連単は本命1着固定）",
                         disabled=btype in ("単勝", "複勝"))
        dbudget = e3.number_input("資金（円）", 100, 10_000_000, 3000, 100, key="dt_budget")
        lives = st.session_state.setdefault("dt_live", {})
        e4.markdown("<div class='sp'></div>", unsafe_allow_html=True)
        if e4.button(f"{btype}の最新オッズを取得", use_container_width=True, key="dt_fetch",
                     help="このレース・この券種の最新オッズを取ります（数秒）"):
            from keiba.collect import Collector
            with st.spinner("オッズを取得しています…"):
                rows = Collector(CFG).fetch_odds(drid, (TYPE_CODE[btype],), cache=False, date=dd)
            got = {x["combination"]: float(x["odds"]) for x in rows if x.get("odds")}
            if got:
                lives[(drid, btype)] = {"odds": got, "at": str(rows[0].get("official_datetime") or "")[5:16]}
            else:
                st.warning("オッズを取得できませんでした（発売前か、取得の回数上限の可能性があります）。")
        live = lives.get((drid, btype))
        if live:
            omap, src = live["odds"], f"最新オッズ（{live['at']} 時点）"
        elif btype == "単勝" and win_file:
            omap, src = {str(k): v for k, v in win_file.items()}, f"予想ファイルのオッズ（{dr.get('odds_status') or '時点不明'}）"
        else:
            omap, src = {}, ""

        marks = dict(zip(hs["馬番"], hs["印"])) if "印" in hs else {}
        order = list(hs.sort_values("予想着順", ascending=True)["馬番"]) if "予想着順" in hs else list(hs["馬番"])
        fav = next((n for n in order if marks.get(n) == "◎"), order[0])
        sec = next((n for n in order if marks.get(n) == "○" and n != fav), order[1] if len(order) > 1 else fav)
        holes = [int(h["馬番"]) for h in (dr.get("upset") or {}).get("穴馬候補", []) if h.get("馬番") is not None]

        def hl(n):
            o = win_file.get(n)
            return f"{names[n]}（単勝{o:.1f}倍）" if o else names[n]

        f1, f2, f3 = st.columns([1, 1, 2])
        honmei = f1.selectbox("本命", order, index=order.index(fav), format_func=hl, key=f"dt_h_{drid}")
        rest = [n for n in order if n != honmei]
        taikou = f2.selectbox("対抗", [None] + rest, index=(rest.index(sec) + 1) if sec in rest else 0,
                              format_func=lambda n: "なし" if n is None else hl(n), key=f"dt_t_{drid}")
        rest2 = [n for n in rest if n != taikou]
        ana = f3.multiselect("穴（複数可）", rest2, default=[n for n in holes if n in rest2][:2], format_func=hl,
                             key=f"dt_a_{drid}")
        others = ([taikou] if taikou is not None else []) + list(ana)
        role = {honmei: "本命", **({taikou: "対抗"} if taikou is not None else {}), **{n: "穴" for n in ana}}
        combos = make_combos(btype, honmei, others, "axis" if dmode == "本命を軸に流す" else "box")
        sep = "→" if btype in ORDERED else "-"

        def label(c):
            xs = [int(x) for x in c.split("-")]
            return sep.join(str(x) for x in xs) + "（" + "・".join(f"{role.get(x, '')}{names[x].split(' ', 1)[1]}"
                                                                  for x in xs) + "）"

        if not combos:
            need = 2 if btype in ("馬連", "ワイド", "馬単") else 3
            st.info(f"{btype}は{need}頭以上を選んでください。")
        elif not omap:
            st.info(f"{btype}のオッズがまだありません。『{btype}の最新オッズを取得』を押してください。")
        else:
            missing = [c for c in combos if c not in omap]
            sel_odds = {label(c): omap[c] for c in combos if c in omap}
            pw = {int(n): float(v) for n, v in zip(hs["馬番"], hs["買い目用勝率" if "買い目用勝率" in hs else "推定勝率"])
                  if pd.notna(v)}
            probs = {label(c): combo_prob(pw, btype, c) for c in combos if c in omap}
            plan = dutch(sel_odds, int(dbudget))
            if missing:
                st.caption(f"オッズの無い買い目（発売なし・取消など）は外しました：{', '.join(missing)}")
            if plan.empty:
                st.warning(f"資金が足りません（1点あたり最低100円、{len(sel_odds)}点で{100 * len(sel_odds):,}円以上）。")
            else:
                s = dutch_summary(plan, probs if btype in EXCLUSIVE else None)
                k = st.columns(4)
                k[0].metric("使う金額", f"{s['合計']:,} 円", f"{len(plan)} 点", delta_color="off")
                k[1].metric("どれか1つ当たったときの払戻", f"{s['最低払戻']:,} 円〜")
                k[2].metric("そのときの収支", f"{s['最低収支']:+,} 円",
                            "どれが当たっても損しない" if s["損しない"] else "どれが当たっても少し損",
                            delta_color="normal" if s["損しない"] else "inverse")
                k[3].metric("合成オッズ", f"{s['合成オッズ']:.2f} 倍",
                            help="買い目をまとめて1つの馬券と見たときのオッズ。1倍を超えれば損しない分け方ができる")
                show = plan.rename(columns={"馬": "買い目"})
                show["モデルの確率"] = [probs.get(x, 0) * 100 for x in plan["馬"]]
                st.dataframe(show, hide_index=True, use_container_width=True, column_config={
                    "オッズ": st.column_config.NumberColumn(format="%.1f 倍"), "金額": YEN,
                    "当たったときの払戻": YEN, "収支": YEN,
                    "モデルの確率": st.column_config.NumberColumn(format="%.2f%%", help="モデルの勝率から出した的中確率")})
                if btype in EXCLUSIVE:
                    st.caption(f"モデルで見ると、買い目のどれかが当たる確率は {s['当たる確率']:.1%}、"
                               f"1つも当たらない（資金がなくなる）確率は {1 - s['当たる確率']:.1%}。"
                               f"この買い方の期待値は {s['期待値']:.2f}（1.0 を超えれば理論上プラス）。")
                else:
                    st.caption(f"{btype}は2つ以上が同時に当たることがあり、その分払戻は増えます。"
                               "オッズは下限の値で計算しています。")
                if not s["損しない"]:
                    drop = drop_to_profit(sel_odds)
                    st.warning("オッズが低すぎて、どう分けても全部を損しないようにはできません（合成オッズが1倍以下）。"
                               + (f"オッズの低い「{'」「'.join(drop)}」を外すと損しない分け方ができます"
                                  "（外した買い目が当たると資金はなくなります）。" if drop else ""))
                st.caption(f"使ったオッズ：{src}。オッズは締切まで動くので、買う直前にもう一度取得してください。")

# ======================================================================= レース結果
@st.cache_resource(ttl=6 * 3600, max_entries=2, show_spinner="2026年の予想と結果を読み込んでいます…")
def results_year(path: str, mtime: float, year: int) -> pd.DataFrame:
    from keiba.results import load_year
    return _disk_cache(f"results_year_{year}", mtime, lambda: load_year(ENGINE, path, year))


def _disk_cache(name: str, mtime: float, make):
    """重い計算の結果をファイルにも保存し、アプリを開き直しても使い回す（元の予想ファイルが変わったら作り直す）。"""
    from keiba import multibet
    tag = f"{int(mtime)}_{int(Path(multibet.__file__).stat().st_mtime)}"
    f = resolve_path(CFG, f"data/cache/{name}_{tag}.pkl")
    if f.exists():
        try:
            return pd.read_pickle(f)
        except Exception:  # noqa: BLE001
            pass
    out = make()
    f.parent.mkdir(parents=True, exist_ok=True)
    for old in f.parent.glob(f"{name}_*.pkl"):
        old.unlink(missing_ok=True)
    out.to_pickle(f)
    return out


@st.cache_resource(ttl=6 * 3600, max_entries=2,
                   show_spinner="複勝・ワイド・三連複のオッズから買い目を計算しています…（初回だけ30秒ほど）")
def results_bets(path: str, mtime: float, year: int) -> pd.DataFrame:
    """その年の4券種の買い目（1点100円の前提・払戻倍率つき）。"""
    return _disk_cache(f"results_bets_{year}", mtime, lambda: _results_bets(path, mtime, year))


def _results_bets(path: str, mtime: float, year: int) -> pd.DataFrame:
    from keiba.backtest import load_market
    from keiba.multibet import COMBO_TYPES, RESERVE_TYPES, year_bets
    df = results_year(path, mtime, year)
    odds, pays = load_market(ENGINE, list(df["race_id"].unique()), COMBO_TYPES)
    names = df[["race_id", "venue", "race_no", "race_name"]].drop_duplicates("race_id")
    horse = df.set_index(["race_id", "horse_no"])["horse_name"]
    parts = [year_bets(df, odds, pays).assign(区分="買い候補", 準候補券種="")]
    parts += [year_bets(df, odds, pays, reserve=rt).assign(準候補券種=rt) for rt in RESERVE_TYPES]
    b = pd.concat(parts, ignore_index=True).merge(names, on="race_id", how="left")
    b["軸の馬"] = [f"{x} {horse.get((r, x), '')}" for r, x in zip(b["race_id"], b["軸"])]
    return b


if PAGE == "🏁 レース結果":
    from keiba.multibet import BET_TYPES, RESERVE, RESERVE_TYPES, RULES, by_type, stake, topup
    from keiba.results import WF_PRED, monthly, race_table, summary
    RES_YEAR = 2026
    _wf = resolve_path(CFG, WF_PRED)
    if not _wf.exists():
        st.info("予想のファイル（data/backtest/market_wf_pred.pkl）がありません。")
    else:
        ydf = results_year(str(_wf), _wf.stat().st_mtime, RES_YEAR)
        if ydf.empty:
            st.info(f"{RES_YEAR}年の予想がありません。")
        else:
            st.caption(f"{RES_YEAR}年のレースごとに、モデルの予想と実際の結果を並べ、4つの券種で買っていた場合の収支を"
                       f"出します。予想は {RES_YEAR}年より前のデータだけで学習したモデルのもの（後出しではありません）。"
                       "※買う判断に確定オッズを使っているため、実際より少し良く見えます。")
            dmin, dmax = ydf["date"].min().date(), ydf["date"].max().date()
            c1, c2, c3, c4 = st.columns([2, 1.6, 1.4, 1.4])
            rng = c1.date_input("期間", (dmin, dmax), min_value=dmin, max_value=dmax, key="res_range")
            venues = ["すべて"] + sorted(ydf["venue"].dropna().unique().tolist())
            vsel = c2.selectbox("競馬場", venues, key="res_venue")
            mode = c3.radio("金額", ["1点100円", "1日の予算で配分"], key="res_mode")
            bud = c4.number_input("1日の予算（円）", 1000, 1_000_000, 10000, 1000, key="res_budget",
                                  disabled=mode == "1点100円")
            t1, t2, t3 = st.columns([3, 2.2, 1.6])
            types = t1.pills("買う券種", list(BET_TYPES), selection_mode="multi", default=list(BET_TYPES),
                             key="res_types") or []
            _mpd = int(((CFG.get("betting", {}) or {}).get("day_plan", {}) or {}).get("min_per_day", 3))
            min_day = t2.segmented_control("1日の最低点数（足りない日は準候補で補う）", [0, 1, 2, 3],
                                           default=_mpd if _mpd in (0, 1, 2, 3) else 3, key="res_min_day",
                                           format_func=lambda x: "補わない" if x == 0 else f"{x}点")
            min_day = 0 if min_day is None else int(min_day)
            _rt = ((CFG.get("betting", {}) or {}).get("day_plan", {}) or {}).get("reserve_type", RESERVE["券種"])
            rtype = t3.selectbox("準候補の券種", list(RESERVE_TYPES),
                                 index=list(RESERVE_TYPES).index(_rt) if _rt in RESERVE_TYPES else 0, key="res_rtype",
                                 disabled=min_day == 0)
            with st.expander("買い方のルール"):
                st.markdown("軸＝オッズ入りモデルで単勝の期待値が高い馬（オッズ20倍以下・勝率5%以上）。"
                            "相手は人気上位の馬に限ります。\n\n" +
                            "\n".join(f"- **{k}**：{v['説明']}" for k, v in RULES.items()) +
                            "\n\n2019〜2024年で選び、2025年で確かめたルールです。回収率は 2019〜2024年 / 2025年で、"
                            "単勝 111% / 99%、複勝 112% / 111%、ワイド 109% / 118%、三連複 109% / 122%、"
                            "4つ合計 110% / 116%。どの券種も年によって 70〜140% とぶれます。")
            lo, hi = (rng[0], rng[1]) if isinstance(rng, (list, tuple)) and len(rng) == 2 else (dmin, dmax)
            sel = ydf[(ydf["date"].dt.date >= lo) & (ydf["date"].dt.date <= hi)]
            if vsel != "すべて":
                sel = sel[sel["venue"] == vsel]
            races = race_table(sel)
            allb = results_bets(str(_wf), _wf.stat().st_mtime, RES_YEAR)
            inr = allb["race_id"].isin(set(sel["race_id"]))
            main_b = allb[inr & (allb["区分"] == "買い候補") & allb["券種"].isin(types)].drop(columns="区分")
            ab = topup(main_b, allb[inr & (allb["区分"] == "準候補") & (allb["準候補券種"] == rtype)], min_day)
            bets = stake(ab, "day" if mode != "1点100円" else "flat", 100, bud)
            sm = summary(races, bets)

            k = st.columns(4)
            k[0].metric("収支", f"{sm['収支']:+,.0f} 円")
            k[1].metric("回収率", "—" if pd.isna(sm["回収率"]) else f"{sm['回収率']:.0%}",
                        None if pd.isna(sm["回収率"]) else f"目標 {TARGET_ROI:.0%} まで {TARGET_ROI - sm['回収率']:+.0%}"
                        if sm["回収率"] < TARGET_ROI else "目標達成", delta_color="off")
            k[2].metric("購入", f"{sm['購入額']:,.0f} 円", f"{sm['購入点数']} 点中 {sm['的中']} 点的中",
                        delta_color="off")
            k[3].metric("本命の勝率", "—" if pd.isna(sm["本命の勝率"]) else f"{sm['本命の勝率']:.1%}",
                        f"1番人気 {sm['1番人気の勝率']:.1%}" if not pd.isna(sm["1番人気の勝率"]) else None,
                        delta_color="off", help="本命＝モデルの勝率が一番高い馬。比較は単勝1番人気の勝率")
            st.caption(f"対象 {sm['レース数']:,} レース（{lo}〜{hi}）　買ったレース {bets['race_id'].nunique()}　"
                       f"本命の複勝率 {sm['本命の複勝率']:.1%}")

            if not bets.empty:
                st.markdown("#### 券種ごとの収支")
                bt = by_type(bets)
                rv_ = bets[bets["区分"] == "準候補"]
                if len(rv_):
                    st.caption(f"うち準候補（{rtype}）{len(rv_)}点：購入 {rv_['金額'].sum():,.0f}円 → 払戻 "
                               f"{rv_['払戻'].sum():,.0f}円（回収率 {rv_['払戻'].sum() / rv_['金額'].sum():.0%}）")
                st.dataframe(bt, hide_index=True, use_container_width=True, column_config={
                    "購入額": YEN, "払戻": YEN, "収支": YEN,
                    "回収率": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=2)})

                mb = bets.assign(月=pd.to_datetime(bets["date"]).dt.strftime("%Y-%m"))
                mt = mb.groupby(["月", "券種"])[["金額", "払戻"]].sum().reset_index()
                mt["収支"] = mt["払戻"] - mt["金額"]
                mon = monthly(bets)
                fig = go.Figure()
                colors = {"単勝": "#1f4e8c", "複勝": "#2e7d5b", "ワイド": "#d08a1c", "三連複": "#8b3a8f"}
                for t_ in [t for t in BET_TYPES if t in set(mt["券種"])]:
                    x_ = mt[mt["券種"] == t_]
                    fig.add_bar(x=x_["月"], y=x_["収支"], name=t_, marker_color=colors.get(t_))
                fig.add_scatter(x=mon["月"], y=mon["累計収支"], name="累計収支（合計）", mode="lines+markers",
                                line=dict(color="#222", width=3))
                fig.update_layout(barmode="relative", legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
                fig.update_xaxes(type="category")
                st.plotly_chart(chart_layout(fig, 320, "月ごとの収支（券種別）と累計"), use_container_width=True)
                with st.expander("月ごとの表"):
                    st.dataframe(mon, hide_index=True, use_container_width=True, column_config={
                        "購入額": YEN, "払戻": YEN, "収支": YEN, "累計収支": YEN,
                        "回収率": st.column_config.NumberColumn(format="%.2f")})

            st.markdown("#### 買っていた馬券")
            if bets.empty:
                st.caption("この期間・競馬場・券種では、ルールに当てはまる買い目がありませんでした。")
            else:
                only_hit = st.toggle("的中だけ", key="res_only_hit")
                bv = pd.DataFrame({
                    "日付": pd.to_datetime(bets["date"]).dt.date,
                    "レース": bets["venue"].fillna("") + bets["race_no"].astype("Int64").astype(str) + "R",
                    "レース名": bets["race_name"], "区分": bets["区分"], "券種": bets["券種"], "買い目": bets["買い目"],
                    "軸の馬": bets["軸の馬"], "確率": bets["確率"] * 100, "オッズ": bets["オッズ"],
                    "期待値": bets["期待値"], "金額": bets["金額"], "払戻": bets["払戻"],
                    "結果": np.where(bets["払戻"] > 0, "的中", "ハズレ")})
                if only_hit:
                    bv = bv[bv["結果"] == "的中"]
                st.dataframe(bv.sort_values(["日付", "レース"], ascending=False), hide_index=True,
                             use_container_width=True, height=380,
                             column_config={"確率": PCT, "オッズ": st.column_config.NumberColumn(format="%.1f"),
                                            "期待値": st.column_config.NumberColumn(format="%.2f"),
                                            "金額": YEN, "払戻": YEN})
                st.caption("確率はモデルの勝率から出した的中確率。複勝・ワイドのオッズは下限の値です。")

            st.markdown("#### レースごとの予想と結果")
            only = st.toggle("本命が外れたレースだけ", key="res_only_miss")
            rv = races.copy()
            if only:
                rv = rv[rv["本命の着順"].notna() & (rv["本命の着順"] != 1)]
            rv["本命の勝率"] = rv["本命の勝率"] * 100
            if not bets.empty:
                pl = bets.groupby("race_id").agg(購入=("金額", "sum"), 払戻=("払戻", "sum"))
                rv = rv.merge(pl, left_on="race_id", right_index=True, how="left")
            else:
                rv["購入"], rv["払戻"] = np.nan, np.nan
            st.dataframe(rv.sort_values(["日付", "race_id"], ascending=False).drop(columns=["race_id"]),
                         hide_index=True, use_container_width=True, height=420, column_config={
                             "本命の勝率": PCT, "本命のオッズ": st.column_config.NumberColumn(format="%.1f"),
                             "購入": YEN, "払戻": YEN})

            with st.expander("1レースの全馬と買い目を見る"):
                opts = races.sort_values(["日付", "race_id"], ascending=False)
                labels = {r_.race_id: f"{r_.日付} {r_.レース} {r_.レース名 or ''}" for r_ in opts.itertuples()}
                rid = st.selectbox("レース", list(labels), format_func=labels.get, key="res_race")
                if rid:
                    h = sel[sel["race_id"] == rid].sort_values("p_is_win", ascending=False)
                    hv = pd.DataFrame({"予想順": range(1, len(h) + 1), "馬番": h["horse_no"].to_numpy(),
                                       "馬名": h["horse_name"].to_numpy(),
                                       "モデルの勝率": h["p_is_win"].to_numpy() * 100,
                                       "オッズの勝率": h["mkt_p"].to_numpy() * 100,
                                       "単勝オッズ": h["odds_win"].to_numpy(),
                                       "期待値": (h["p_is_win"] * h["odds_win"]).to_numpy(),
                                       "人気": h["popularity"].astype("Int64").to_numpy(),
                                       "着順": h["finish_pos"].astype("Int64").to_numpy()})
                    st.dataframe(hv, hide_index=True, use_container_width=True, column_config={
                        "モデルの勝率": PCT, "オッズの勝率": PCT,
                        "単勝オッズ": st.column_config.NumberColumn(format="%.1f"),
                        "期待値": st.column_config.NumberColumn(format="%.2f")})
                    rb = bets[bets["race_id"] == rid]
                    if len(rb):
                        st.dataframe(rb[["券種", "買い目", "軸の馬", "オッズ", "期待値", "金額", "払戻"]],
                                     hide_index=True, use_container_width=True, column_config={
                                         "オッズ": st.column_config.NumberColumn(format="%.1f"),
                                         "期待値": st.column_config.NumberColumn(format="%.2f"),
                                         "金額": YEN, "払戻": YEN})
                    else:
                        st.caption("このレースは買い目なし（見送り）。")
                    st.caption("オッズの勝率＝確定単勝オッズから出した勝率。モデルの勝率がこれより高い馬が軸の候補です。")
            st.caption(f"予想があるのは {dmin}〜{dmax}。それより後のレースは、予想ファイルを作り直すと加わります。")


# ======================================================================= 成績と目標
if PAGE == "🎯 成績と目標":
    from keiba.backtest import DEFAULT_STRATEGIES, Strategy, compare, equity_curve, run_backtest
    wf_path = resolve_path(CFG, "data/backtest/walk_forward_predictions.csv")
    st.caption(f"目標：回収率 {TARGET_ROI:.0%}。一日ごとの回収率は大きくぶれるので、月単位の平均と"
               "95%信頼区間（ぶれ幅）で判断します。買う判断には確定オッズを使うため、実際より良く見える可能性があります。")
    if not wf_path.exists():
        st.info("まだバックテストの予測がありません。下の『予測を作り直す』で作ってください。")
    else:
        names = [s.name for s in DEFAULT_STRATEGIES]
        g1, g2 = st.columns([3, 2])
        main = g1.selectbox("評価する買い方", names, index=len(names) - 1)
        _cur = current_model()
        _a = CFG["betting"].get("market_alpha")
        if not isinstance(_a, (int, float)):
            _a = _cur.meta.get("market_alpha", 0.5) if _cur else 0.5
        alpha = g2.slider("合成比率 α（1=モデルだけ）", 0.0, 1.0, float(_a), 0.05,
                          help="期待値の判断に使う勝率 ∝ モデル^α × 市場^(1-α)。初期値は学習時に検証データで決めた値。")
        with st.expander("自分の買い方を追加して比べる"):
            a1, a2, a3 = st.columns(3)
            btype = a1.selectbox("券種", ["単勝", "複勝", "馬連", "ワイド", "三連複"])
            mev = a2.number_input("期待値の下限", 0.5, 5.0, 1.2, 0.05)
            mpr = a3.number_input("推定確率の下限", 0.0, 0.9, 0.02, 0.01)
            chosen = st.multiselect("比べる買い方", names, default=names[:2])
        custom = Strategy(f"自分：{btype} 期待値{mev}以上 確率{mpr:.0%}以上", "ev", (btype,), mev, mpr)
        strategies = [s for s in DEFAULT_STRATEGIES if s.name in set(chosen) | {main}] + [custom]
        res = cached_backtest(str(wf_path), wf_path.stat().st_mtime, tuple(strategies), float(alpha))
        bets = res[main]

        if bets.empty:
            st.warning(f"『{main}』は、この期間に買い目が1つもありませんでした。"
                       "モデルが市場に勝てていない（α≈0）か、オッズデータが足りない可能性があります。")
        else:
            day = bets.groupby("date")[["金額", "払戻"]].sum()
            day["回収率"] = day["払戻"] / day["金額"]
            by_race = bets.groupby("race_id")[["金額", "払戻"]].sum().to_numpy()
            rng = np.random.default_rng(0)
            idx = rng.integers(0, len(by_race), size=(1000, len(by_race)))
            boot = by_race[idx, 1].sum(1) / by_race[idx, 0].sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            roi = bets["払戻"].sum() / bets["金額"].sum()
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("期間の回収率", f"{roi:.0%}", f"目標まで {roi - TARGET_ROI:+.0%}", delta_color="normal")
            k2.metric("95%信頼区間", f"{lo:.0%} 〜 {hi:.0%}",
                      help="レースを入れ替えて1000回計算したときの範囲。下限が100%を超えれば、勝てている可能性が高い。")
            k3.metric(f"{TARGET_ROI:.0%} を超えた日", f"{(day['回収率'] >= TARGET_ROI).mean():.0%}",
                      help=f"{int((day['回収率'] >= TARGET_ROI).sum())} / {len(day)} 日")
            k4.metric("収支", f"{int(bets['払戻'].sum() - bets['金額'].sum()):,} 円")
            if lo > 1.0:
                st.success("✓ 信頼区間の下限が100%を超えています。", icon="✅")
            elif hi < 1.0:
                st.error("✕ 信頼区間の上限も100%未満です。この買い方では負けが続く見込みです。", icon="⛔")
            else:
                st.info("− まだデータが少なく、勝てているかどうか判断できません。", icon="ℹ️")

            d = day.reset_index()
            d["date"] = pd.to_datetime(d["date"]).dt.strftime("%m/%d")
            d["状態"] = np.where(d["回収率"] >= 1, "100%以上", "100%未満")
            fig = px.bar(d, x="date", y="回収率", color="状態",
                         color_discrete_map={"100%以上": BLUE, "100%未満": ORANGE},
                         hover_data={"金額": ":,", "払戻": ":,.0f", "回収率": ":.0%", "状態": False})
            fig.update_traces(marker_line_width=0)
            fig.add_hline(y=1.0, line_color=MUTED, line_width=1, annotation_text="100%",
                          annotation_position="top left")
            fig.add_hline(y=TARGET_ROI, line_color=GOOD, line_dash="dash", line_width=2,
                          annotation_text=f"目標 {TARGET_ROI:.0%}", annotation_position="top left")
            fig.update_layout(yaxis_tickformat=".0%", bargap=0.3, xaxis_type="category",
                              legend=dict(orientation="h", y=-0.15, title=None))
            st.plotly_chart(chart_layout(fig, 340, "日ごとの回収率"), use_container_width=True)

            mo = bets.assign(月=pd.to_datetime(bets["date"]).dt.strftime("%Y-%m")).groupby("月")[["金額", "払戻"]].sum()
            mo["回収率"] = mo["払戻"] / mo["金額"]
            fig = go.Figure(go.Scatter(x=mo.index, y=mo["回収率"], mode="lines+markers",
                                       line=dict(color=BLUE, width=2), marker=dict(size=9),
                                       hovertemplate="%{x}<br>回収率 %{y:.0%}<extra></extra>"))
            fig.add_hline(y=1.0, line_color=MUTED, line_width=1)
            fig.add_hline(y=TARGET_ROI, line_color=GOOD, line_dash="dash", line_width=2,
                          annotation_text=f"目標 {TARGET_ROI:.0%}", annotation_position="top left")
            fig.update_layout(yaxis_tickformat=".0%", showlegend=False, xaxis_type="category")
            st.plotly_chart(chart_layout(fig, 280, "月ごとの回収率"), use_container_width=True)

        st.markdown("#### 買い方の比較")
        cmp_ = compare(res)
        st.dataframe(pct_cols(cmp_, ["回収率", "的中率(点)", "的中率(レース)"]), hide_index=True,
                     use_container_width=True,
                     column_config={c: PCT for c in ("回収率", "的中率(点)", "的中率(レース)")} |
                     {c: YEN for c in ("投資額", "払戻額", "収支", "最大ドローダウン")})
        curves = pd.concat([equity_curve(v).assign(買い方=k) for k, v in res.items() if len(v)], ignore_index=True)
        if len(curves):
            fig = px.line(curves, x="date", y="累積収支", color="買い方",
                          color_discrete_sequence=[BLUE, ORANGE, "#1baf7a", "#eda100", "#e87ba4", "#008300",
                                                   "#6250d6", "#e34948"])
            fig.update_traces(line_width=2)
            fig.add_hline(y=0, line_color=MUTED, line_width=1)
            fig.update_layout(hovermode="x unified", legend=dict(orientation="h", y=-0.2, title=None),
                              yaxis_title="累積収支（円）")
            st.plotly_chart(chart_layout(fig, 400, "収支の推移"), use_container_width=True)
        if any(len(v) for v in res.values()) and backtest_inputs(str(wf_path), wf_path.stat().st_mtime)[2].empty:
            st.warning("確定オッズ（複勝・馬連・ワイド・三連複）が無いため、それらの券種は計算できません。")

    with st.expander("バックテストの予測を作り直す（データ量によって数分〜数十分）"):
        bc1, bc2 = st.columns(2)
        bt_from = bc1.date_input("開始日", dt.date.today() - dt.timedelta(days=180), key="bt_from")
        step = bc2.selectbox("学習し直す間隔（月）", [1, 2, 3, 6], index=0)
        if st.button("作り直す"):
            from keiba.model import load_training_frame, walk_forward
            with st.spinner("walk-forward で予測しています…"):
                feat = load_training_frame(ENGINE, CFG)
                pred = walk_forward(feat, CFG, str(bt_from), step_months=step)
                wf_path.parent.mkdir(parents=True, exist_ok=True)
                pred.to_csv(wf_path, index=False)
            st.rerun()

    st.markdown("#### 週次レポート")
    reps = sorted(REPORT_DIR.glob("weekly_*.md"), reverse=True) if REPORT_DIR.exists() else []
    if reps:
        f = st.selectbox("レポート", reps, format_func=lambda p: p.stem.replace("weekly_", ""))
        st.markdown(Path(f).read_text(encoding="utf-8"))
    else:
        st.caption("まだありません（日曜の夜の週次処理で作られます）。")

# ======================================================================= データ分析
if PAGE == "📊 データ分析":
    from keiba.stats import stats_cache_path
    _sp = stats_cache_path(CFG)
    sd = stats_data(_sp.stat().st_mtime) if _sp.exists() else None
    _job = st.session_state.get("stats_job")
    _busy = _job is not None and _job.poll() is None
    h1, h2 = st.columns([3, 1.3])
    if sd is not None:
        h1.caption(f"{sd['last']} までのデータ（{sd['rows']:,} 頭・{sd['built_at'].replace('T', ' ')} 作成）。"
                   "毎週の結果取り込みのあとに自動で新しくなります。")
    if h2.button("作り直し中…（約2分半）" if _busy else "最新のデータで作り直す", disabled=_busy,
                 use_container_width=True, key="stats_rebuild",
                 help="データベースの最新の内容で、この画面用のデータを作り直します（裏で動きます。約2分半）"):
        _log = resolve_path(CFG, "data/logs/stats_cache.log")
        with open(_log, "a", encoding="utf-8") as f:
            st.session_state["stats_job"] = subprocess.Popen([sys.executable, "-m", "keiba", "stats-cache"],
                                                             cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        st.rerun()
    if sd is None:
        st.info("この画面用のデータがまだありません。右上の『最新のデータで作り直す』を押してください（約2分半）。"
                if not _busy else "この画面用のデータを作っています（約2分半）。終わったらページを読み直してください。")
    else:
        df = sd["df"]
        c1, c2 = st.columns([2, 3])
        dim = c1.selectbox("切り口", list(DIMENSIONS), index=list(DIMENSIONS).index("脚質"))
        metric = c2.segmented_control("グラフ", ["複勝率", "勝率", "単勝回収率", "複勝回収率"], default="複勝率") or "複勝率"
        with st.expander("絞り込み（例：東京 × ダート × 1600 × 重 × 差し）"):
            fc = st.columns(3)
            filters = {}
            for i, (label, col) in enumerate(FILTER_COLUMNS.items()):
                vals = sd["options"].get(col, [])
                sel_ = fc[i % 3].multiselect(label, vals, key=f"f_{col}")
                if sel_:
                    filters[col] = sel_
            dc = st.columns(2)
            dfrom = dc[0].date_input("期間（から）", df["date"].min().date(), key="s_from")
            dto = dc[1].date_input("期間（まで）", df["date"].max().date(), key="s_to")
            filters["date_from"], filters["date_to"] = str(dfrom), str(dto)
            min_runs = st.slider("表示する最小出走数", 1, 200, 10 if len(DIMENSIONS[dim]) > 1 or dim in (
                "父", "母父", "騎手", "調教師", "生産者") else 1)
        d = apply_filters(df, filters)
        t = summarize(d, DIMENSIONS[dim], CFG["stats"]["min_runs_warning"], min_runs=min_runs)
        st.caption(f"対象：{d['race_id'].nunique():,} レース / {len(d):,} 頭。出走数 "
                   f"{CFG['stats']['min_runs_warning']} 未満は「参考値」。回収率は100円ずつ買った場合。")
        if t.empty:
            st.warning("該当するデータがありません。")
        else:
            key = DIMENSIONS[dim]
            t["項目"] = t[key].astype(str).agg(" × ".join, axis=1)
            top = t.head(25)
            fig = px.bar(top, x="項目", y=metric, color_discrete_sequence=[BLUE],
                         hover_data={"出走数": True, metric: ":.1%"})
            fig.update_traces(marker_line_width=0)
            if "回収率" in metric:
                fig.add_hline(y=1.0, line_color=MUTED, line_width=1, annotation_text="100%")
            fig.update_layout(yaxis_tickformat=".0%", bargap=0.3)
            st.plotly_chart(chart_layout(fig, 360, f"{dim}別の{metric}（出走数の多い順 上位25）"),
                            use_container_width=True)
            show_ = pct_cols(t, ["勝率", "連対率", "複勝率", "単勝回収率", "複勝回収率"])
            st.dataframe(show_[["項目", "出走数", "1着", "2着", "3着", "勝率", "連対率", "複勝率", "勝率95%CI",
                                "複勝率95%CI", "単勝回収率", "複勝回収率", "注意"]], hide_index=True,
                         use_container_width=True,
                         column_config={c: PCT for c in ("勝率", "連対率", "複勝率", "単勝回収率", "複勝回収率")})
            st.download_button("CSVで保存", t.to_csv(index=False).encode("utf-8-sig"), "stats.csv")

# ======================================================================= データ・モデル
if PAGE == "⚙️ データ・モデル":
    s = db_status()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("レース数", f"{int(s['races']):,}")
    m2.metric("出走データ", f"{int(s['entries']):,}")
    m3.metric("馬の詳細", f"{int(s['horses_detail']):,} / {int(s['horses']):,}")
    m4.metric("確定オッズ", f"{int(s['odds_races']):,} レース")
    st.caption(f"期間：{s['first'] or '-'} 〜 {s['last'] or '-'}")

    st.markdown("#### 過去データの取得")
    st.caption("バックグラウンドで動きます（間隔3秒以上・1本ずつ）。止めても次回は続きから再開します。")
    col1, col2 = st.columns(2)
    d_from = col1.date_input("開始日", dt.date.today() - dt.timedelta(days=30))
    d_to = col2.date_input("終了日", dt.date.today())
    opts = st.multiselect("取得するもの", ["確定オッズ", "馬の詳細（血統・生産者）", "騎手の所属"],
                          default=["確定オッズ", "馬の詳細（血統・生産者）", "騎手の所属"])
    log_path = resolve_path(CFG, "data/logs/app_collect.log")
    if st.button("取得を開始", type="primary"):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-m", "keiba", "collect", "--start", str(d_from), "--end", str(d_to)]
        if "確定オッズ" not in opts:
            args.append("--no-odds")
        if "馬の詳細（血統・生産者）" not in opts:
            args.append("--no-horses")
        if "騎手の所属" not in opts:
            args.append("--no-jockeys")
        with open(log_path, "a", encoding="utf-8") as f:
            subprocess.Popen(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
        st.success("開始しました。下の『進み具合』で確認できます。")
    with st.expander("進み具合（ログの最後）"):
        if log_path.exists():
            st.code("".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-15:]))
        st.button("更新", key="log_refresh")

    st.markdown("#### モデル")
    runs = db.read_sql(ENGINE, "SELECT version, created_at, train_until, valid_from, adopted, note, metrics "
                               "FROM model_runs ORDER BY created_at DESC LIMIT 10")
    if len(runs):
        mt = pd.json_normalize(runs["metrics"].map(json.loads))
        show_ = pd.concat([runs[["version", "adopted", "train_until", "note"]], mt[[
            c for c in ("races", "order_blend.spearman", "order.spearman", "order_market.spearman", "order.top3_overlap",
                        "order.trio_hit", "top1_win_hit", "fav_win_hit", "logloss_win", "logloss_win_market",
                        "market_alpha")
            if c in mt]]], axis=1)
        show_.columns = [{"version": "版", "adopted": "採用", "train_until": "データ最終日", "note": "メモ",
                          "races": "検証レース", "top1_win_hit": "◎勝率", "fav_win_hit": "1番人気勝率",
                          "logloss_win": "logloss(モデル)", "logloss_win_market": "logloss(市場)",
                          "market_alpha": "α", "order_blend.spearman": "順位相関(予想)", "order.spearman": "順位相関(モデルのみ)", "order_market.spearman": "順位相関(人気順)",
                          "order.top3_overlap": "上位3頭的中", "order.trio_hit": "3連複的中"}.get(x, x)
                         for x in show_.columns]
        st.dataframe(show_, hide_index=True, use_container_width=True)
        st.caption("順位相関は予想の並びと実際の着順の一致度（1 で完全一致）。logloss は小さいほど良い。モデルが市場より小さくなれば、オッズ以上の情報を持てている。")
    else:
        st.info("まだ学習したモデルがありません。")
    with st.popover("今のデータで学習し直す"):
        st.write("数分〜十数分かかり、採用すると今のモデルと入れ替わります。")
        if st.button("学習して採用する", type="primary"):
            from keiba.model import adopt, train
            with st.spinner("学習中…"):
                b, m = train(ENGINE, CFG)
                adopt(b, CFG, ENGINE, note="画面から学習")
                predictor.clear()
            st.success(f"モデル {b.version} を採用しました。")
