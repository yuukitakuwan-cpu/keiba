"""コマンドラインの入口。  python -m keiba <コマンド> --help"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_collect(a) -> None:
    from .collect import Collector
    from .config import load_config
    cfg = load_config(a.config)
    end = dt.date.fromisoformat(a.end) if a.end else dt.date.today()
    if a.start:
        start = dt.date.fromisoformat(a.start)
    else:
        years = a.years or cfg["collect"]["default_years"]
        start = end.replace(year=end.year - years)
    col = Collector(cfg)
    stats = col.run(start, end, race_limit=a.race_limit, horse_limit=a.horse_limit,
                    odds=not a.no_odds, horses=not a.no_horses, jockeys=not a.no_jockeys)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def _parse_filters(items):
    """--filter venue=東京 --filter distance=1600 --filter style=差し,追込"""
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        vals = [int(x) if x.isdigit() else x for x in v.split(",")]
        out[k] = vals if len(vals) > 1 else vals[0]
    return out


def cmd_stats(a) -> None:
    import pandas as pd

    from . import db
    from .config import load_config
    from .features import load_base
    from .stats import DIMENSIONS, apply_filters, format_table, summarize
    cfg = load_config(a.config)
    if a.list:
        print("切り口:", " / ".join(DIMENSIONS))
        return
    by = DIMENSIONS.get(a.by, a.by.split(","))
    df = load_base(db.get_engine(cfg))
    df = apply_filters(df, _parse_filters(a.filter))
    t = summarize(df, by, cfg["stats"]["min_runs_warning"], min_runs=a.min_runs)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.unicode.east_asian_width", True)
    print(format_table(t).head(a.top).to_string(index=False))
    if a.csv:
        t.to_csv(a.csv, index=False, encoding="utf-8-sig")


def cmd_train(a) -> None:
    from . import db
    from .config import load_config
    from .model import adopt, load_current, record_run, train
    cfg = load_config(a.config)
    eng = db.get_engine(cfg)
    bundle, m = train(eng, cfg, valid_from=a.valid_from, until=a.until)
    print("検証結果:", json.dumps(m, ensure_ascii=False, indent=2))
    print("\n特徴量の重要度（上位20）:")
    print(bundle.importance().head(20).to_string(index=False))
    cur = load_current(cfg)
    if a.force or cur is None:
        adopt(bundle, cfg, eng, note="手動学習")
        print(f"\nモデル {bundle.version} を採用しました。")
    else:
        record_run(bundle, cfg, eng, adopted=False, note="手動学習（未採用）")
        print(f"\nモデル {bundle.version} を保存しました（採用は --force で）。")


def cmd_backtest(a) -> None:
    import pandas as pd

    from . import db
    from .backtest import DEFAULT_STRATEGIES, compare, load_market, run_backtest
    from .config import load_config, resolve_path
    from .features import load_base
    from .model import load_training_frame, walk_forward
    cfg = load_config(a.config)
    eng = db.get_engine(cfg)
    feat = load_training_frame(eng, cfg)
    pred = walk_forward(feat, cfg, a.start, a.end, step_months=a.step)
    if pred.empty:
        print("予測できる期間がありません（学習データが足りない可能性があります）")
        return
    ent = feat[["race_id", "horse_no", "date", "odds_win", "popularity"]]
    odds, pays = load_market(eng, list(pred["race_id"].unique()))
    from .model import load_current
    cur = load_current(cfg)
    alpha = cfg["betting"].get("market_alpha")
    if not isinstance(alpha, (int, float)):
        alpha = cur.meta.get("market_alpha", 0.5) if cur else 0.5
    print(f"モデルと市場の合成比率 α={alpha}（1=モデルだけ）")
    res = run_backtest(pred, ent, odds, pays, DEFAULT_STRATEGIES, alpha=alpha)
    out = compare(res)
    pd.set_option("display.width", 250)
    pd.set_option("display.unicode.east_asian_width", True)
    print(out.to_string(index=False))
    d = resolve_path(cfg, "data/backtest")
    d.mkdir(parents=True, exist_ok=True)
    pred.to_csv(d / "walk_forward_predictions.csv", index=False)
    print(f"\n予測を {d / 'walk_forward_predictions.csv'} に保存しました（画面のバックテストで使います）")


def cmd_predict(a) -> None:
    from .predict import Predictor, format_text
    p = Predictor()
    r = p.predict_race(a.date, a.venue, a.race, budget=a.budget)
    print(format_text(r))


def cmd_auto_predict(a) -> None:
    from .weekly import auto_predict
    out = auto_predict(a.date, budget=a.budget, fetch_results=not a.no_results)
    print(f"保存しました: {out}" if out else "開催がありません")


def cmd_day_refresh(a) -> None:
    from .weekly import refresh_odds
    out = refresh_odds(a.date, budget=a.budget)
    print(f"保存しました: {out}" if out else "開催がありません")


def cmd_weekly(a) -> None:
    from .weekly import weekly
    print(f"レポート: {weekly()}")


def cmd_stats_cache(a) -> None:
    from .config import load_config
    from .stats import build_stats_frame
    out = build_stats_frame(load_config(a.config))
    print(f"データ分析用のデータを作りました：{out['rows']:,} 行（{out['last']} まで）")


def cmd_jravan(a) -> None:
    from .config import load_config
    from .jravan.download import DEFAULT_SPECS, import_file, run
    cfg = load_config(a.config)
    if a.import_file:
        print(json.dumps(import_file(__import__("pathlib").Path(a.import_file), cfg), ensure_ascii=False))
        return
    specs = tuple(x.strip().upper() for x in a.spec.split(",")) if a.spec else DEFAULT_SPECS
    res = run(specs, setup=a.setup, since=a.since, cfg=cfg, until=a.until)
    print(json.dumps(res, ensure_ascii=False, indent=2))


def cmd_edge(a) -> None:
    from pathlib import Path

    from .config import load_config
    from .edge import run_experiments
    from .edge_features import EXPERIMENTS
    cfg = load_config(a.config)
    from .edge import combo_distortion
    names = ["bias", "speed2", "trouble", "pace", "combo"] if a.exp == "all" else [x.strip() for x in a.exp.split(",")]
    feats = [n for n in names if n != "combo"]
    if feats:
        out = run_experiments(feats, cfg, cache=Path(a.cache) if a.cache else None)
        print(out[["実験", "LogLoss", "改善幅", "回収率", "購入数", "採否"]].to_string(index=False))
    if "combo" in names:
        c = combo_distortion(cfg)
        print(c[["lam", "買い方", "点数", "回収率", "100%超えの年", "年数"]].to_string(index=False))


def cmd_odds_snapshot(a) -> None:
    from .config import load_config
    from .odds_watch import snapshot_day
    label = {"prev": "前日", "morning": "朝"}.get(a.label, a.label)
    print(json.dumps(snapshot_day(a.date, label, load_config(a.config)), ensure_ascii=False))


def cmd_odds_watch(a) -> None:
    from .config import load_config
    from .odds_watch import watch_day
    print(json.dumps(watch_day(a.date, load_config(a.config)), ensure_ascii=False))


def cmd_news(a) -> None:
    """その日の重賞（または指定レース）の出走馬のニュースを集めて news/features/ に保存する。"""
    from .collect import Collector
    from .config import load_config
    from .news import NewsCollector, graded_races, save_features
    col = Collector(load_config(a.config))
    nc = NewsCollector(col, window_days=a.days)
    targets = [(a.race_id, "")] if a.race_id else graded_races(col, a.date)
    if not targets:
        print("この日の重賞が見つかりません")
    for rid, name in targets:
        df = nc.race_features(rid, a.date)
        path = save_features(df)
        print(f"{rid} {name}: {int((df['n_articles'] > 0).sum())}/{len(df)} 頭に記事 → {path}")


def cmd_news_show(a) -> None:
    """news/features/{race_id}.csv の各馬について、記事の見出しと馬名を含む文を表示する（読んで記入する用）。"""
    import pandas as pd
    from .collect import Collector
    from .config import load_config
    from .news import NEWS_DIR, NewsCollector, sentences_with
    col = Collector(load_config(a.config))
    nc = NewsCollector(col)
    df = pd.read_csv(NEWS_DIR / "features" / f"{a.race_id}.csv", dtype=str).fillna("")
    for r in df.itertuples():
        print(f"\n=== {r.horse_no} {r.name}（記事 {r.n_articles}・好 {r.n_pos}・不安 {r.n_neg}）")
        for no in r.article_nos.split():
            art = nc.article(int(no))
            print(f"- [{no}] {art.published:%m/%d %H:%M} {art.title}")
            for sent in sentences_with(art.body, r.name)[: a.max_sents]:
                print(f"    {sent.strip()[:200]}")


def cmd_news_backfill(a) -> None:
    """DB にある過去の重賞について、当時（直前の金曜21時まで）のニュースを集める。"""
    from . import db
    from .collect import Collector
    from .config import load_config
    from .news import NewsCollector, save_features
    col = Collector(load_config(a.config))
    nc = NewsCollector(col, window_days=a.days)
    grades = tuple(a.grades.split(","))
    races = db.read_sql(col.engine, "select race_id, date, race_name, grade from races where date between :s and :e "
                                    "order by date desc", {"s": a.start, "e": a.end})
    races = races[races["grade"].isin(grades)]
    from .news import NEWS_DIR
    for r in races.itertuples():
        if a.skip_existing and (NEWS_DIR / "features" / f"{r.race_id}.csv").exists():
            continue
        df = nc.race_features(r.race_id, r.date)
        save_features(df)
        print(f"{r.date} {r.race_name}: {int((df['n_articles'] > 0).sum())}/{len(df)} 頭に記事", flush=True)


def cmd_news_eval(a) -> None:
    from .collect import Collector
    from .config import load_config
    from .news import evaluate, load_features
    col = Collector(load_config(a.config))
    print(json.dumps(evaluate(load_features(), col.engine), ensure_ascii=False, indent=2, default=str))


def cmd_history(a) -> None:
    from .collect import Collector
    from .config import load_config
    col = Collector(load_config(a.config))
    hids = col.entrant_horse_ids(a.date, a.venue, a.race)
    stats = col.collect_horse_history(hids, max_races=a.max_races)
    if not a.no_horses:
        stats["horse_details"] = col.collect_horse_details(horse_ids=hids)
    print(json.dumps(stats, ensure_ascii=False, indent=2))


def cmd_reparse(a) -> None:
    from .collect import Collector
    from .config import load_config
    from .fetcher import Fetcher
    cfg = load_config(a.config)
    Collector(cfg, fetcher=Fetcher(cfg, offline=True)).reparse_all()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m keiba", description="競馬予想・分析アプリ")
    p.add_argument("--config", help="config.yaml のパス")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="過去レースのデータを取得してDBに保存する（再開可能）")
    c.add_argument("--start", help="開始日 YYYY-MM-DD（省略時は --years 年前）")
    c.add_argument("--end", help="終了日 YYYY-MM-DD（省略時は今日）")
    c.add_argument("--years", type=int, help="何年分取るか（--start を省略したとき）")
    c.add_argument("--race-limit", type=int, help="取得するレース数の上限（試し用）")
    c.add_argument("--horse-limit", type=int, help="詳細を取得する馬の数の上限（試し用）")
    c.add_argument("--no-odds", action="store_true", help="確定オッズを取らない")
    c.add_argument("--no-horses", action="store_true", help="馬の詳細を取らない")
    c.add_argument("--no-jockeys", action="store_true", help="騎手の所属を取らない")
    c.set_defaults(func=cmd_collect)

    s = sub.add_parser("stats", help="切り口ごとの成績を集計する")
    s.add_argument("--by", default="脚質", help="切り口（--list で一覧）または列名をカンマ区切り")
    s.add_argument("--filter", action="append", help="絞り込み 例: venue=東京 surface=ダート distance=1600")
    s.add_argument("--min-runs", type=int, default=1)
    s.add_argument("--top", type=int, default=50)
    s.add_argument("--csv", help="結果をCSVに保存")
    s.add_argument("--list", action="store_true", help="切り口の一覧を表示")
    s.set_defaults(func=cmd_stats)

    t = sub.add_parser("train", help="予測モデルを学習する（時系列で検証）")
    t.add_argument("--valid-from", help="検証期間の開始日（省略時は直近 model.valid_months か月）")
    t.add_argument("--until", help="この日までのデータで学習")
    t.add_argument("--force", action="store_true", help="成績に関係なく本番モデルとして採用する")
    t.set_defaults(func=cmd_train)

    b = sub.add_parser("backtest", help="walk-forward で予測して、買い方ごとの回収率を比べる")
    b.add_argument("--start", required=True, help="バックテスト開始日")
    b.add_argument("--end", help="終了日")
    b.add_argument("--step", type=int, default=1, help="何か月ごとに学習し直すか")
    b.set_defaults(func=cmd_backtest)

    r = sub.add_parser("predict", help="レース予想を出す")
    r.add_argument("--date", required=True, help="開催日 YYYY-MM-DD")
    r.add_argument("--venue", required=True, help="競馬場（例 東京）")
    r.add_argument("--race", type=int, required=True, help="R番号")
    r.add_argument("--budget", type=int, default=10000, help="予算（円）")
    r.set_defaults(func=cmd_predict)

    ap = sub.add_parser("auto-predict", help="その日の全レースを自動で予想して保存する（土日の朝用）")
    ap.add_argument("--date", help="開催日（省略時は今日）")
    ap.add_argument("--budget", type=int, default=10000)
    ap.add_argument("--no-results", action="store_true", help="前日までの結果の取り込みを省く（速い）")
    ap.set_defaults(func=cmd_auto_predict)

    dr = sub.add_parser("day-refresh", help="その日の予想のオッズだけ取り直して買い目を判断し直す")
    dr.add_argument("--date", required=True)
    dr.add_argument("--budget", type=int, default=10000)
    dr.set_defaults(func=cmd_day_refresh)

    w = sub.add_parser("weekly", help="結果の取り込み→答え合わせ→再学習（日曜の夜用）")
    w.set_defaults(func=cmd_weekly)

    sc = sub.add_parser("stats-cache", help="画面『データ分析』用の軽いデータを作り直す（約3分）")
    sc.set_defaults(func=cmd_stats_cache)

    jv = sub.add_parser("jravan", help="JRA-VAN Data Lab.（JV-Link）からデータを取り込む")
    jv.add_argument("--setup", action="store_true", help="過去分をまとめて取る（初回。JRA-VAN のダイアログが出ることがあります）")
    jv.add_argument("--since", help="開始日 YYYY-MM-DD（--setup 時の省略値は5年前、それ以外は今年の1月1日）")
    jv.add_argument("--until", help="終了日 YYYY-MM-DD（過去分を範囲で追加するとき。例 --setup --since 2000-01-01 --until 2021-01-01）")
    jv.add_argument("--spec", help="データ種別をカンマ区切りで（既定 RACE,DIFN,SLOP,WOOD）")
    jv.add_argument("--import-file", help="書き出し済みのファイルを取り込み直す（通信しない）")
    jv.set_defaults(func=cmd_jravan)

    ed = sub.add_parser("edge", help="エッジ探索：特徴量を1つずつ足して効くか確かめる（2025年以降は封印）")
    ed.add_argument("--exp", default="all", help="bias,speed2,trouble,pace,combo のカンマ区切り（既定 all）")
    ed.add_argument("--cache", help="開発用の特徴量を保存・再利用するファイル（.pkl）")
    ed.set_defaults(func=cmd_edge)

    os_ = sub.add_parser("odds-snapshot", help="その日の全レースのオッズを保存する（前日の夜・当日の朝用）")
    os_.add_argument("--date", help="開催日（省略時は今日。--label 前日 のときは明日）")
    os_.add_argument("--label", default="朝", choices=["前日", "朝", "prev", "morning"],
                     help="前日（=prev）/ 朝（=morning）")
    os_.set_defaults(func=cmd_odds_snapshot)

    ow = sub.add_parser("odds-watch", help="当日ずっと動き、各レースの発走30分前・10分前のオッズを保存する")
    ow.add_argument("--date", help="開催日（省略時は今日）")
    ow.set_defaults(func=cmd_odds_watch)

    nw = sub.add_parser("news", help="重賞の出走馬のニュースを集めて news/features/ に保存する（金曜の夜用）")
    nw.add_argument("--date", required=True, help="開催日 YYYY-MM-DD")
    nw.add_argument("--race-id", help="レースID（省略時はその日の重賞すべて）")
    nw.add_argument("--days", type=int, default=14, help="何日前までの記事を使うか")
    nw.set_defaults(func=cmd_news)

    ns = sub.add_parser("news-show", help="集めたニュースの見出しと該当する文を表示する（記入用）")
    ns.add_argument("--race-id", required=True)
    ns.add_argument("--max-sents", type=int, default=4, help="記事1本あたり何文まで出すか")
    ns.set_defaults(func=cmd_news_show)

    nb = sub.add_parser("news-backfill", help="過去の重賞のニュースを当時の締め切りで集める")
    nb.add_argument("--start", required=True)
    nb.add_argument("--end", required=True)
    nb.add_argument("--grades", default="G1,G2,G3")
    nb.add_argument("--days", type=int, default=14)
    nb.add_argument("--skip-existing", action="store_true", help="news/features に CSV があるレースは飛ばす")
    nb.set_defaults(func=cmd_news_backfill)

    ne = sub.add_parser("news-eval", help="ニュース特徴量が結果を当てていたかを確かめる")
    ne.set_defaults(func=cmd_news_eval)

    hs = sub.add_parser("history", help="その日の出走馬の過去レースをまとめて取得する（大きいレースの前に）")
    hs.add_argument("--date", required=True, help="開催日 YYYY-MM-DD")
    hs.add_argument("--venue", help="競馬場（省略時は全場）")
    hs.add_argument("--race", type=int, help="R番号（省略時は全レース）")
    hs.add_argument("--max-races", type=int, help="1頭あたり新しい順に何レースまで取るか")
    hs.add_argument("--no-horses", action="store_true", help="馬の血統・プロフィールを取らない")
    hs.set_defaults(func=cmd_history)

    rp = sub.add_parser("reparse", help="キャッシュ済みの結果ページを読み直す（通信しない）")
    rp.set_defaults(func=cmd_reparse)

    a = p.parse_args(argv)
    _setup_logging(a.verbose)
    try:
        a.func(a)
    except KeyboardInterrupt:
        print("\n中断しました。もう一度同じコマンドを実行すると続きから再開します。", file=sys.stderr)
        sys.exit(130)


if __name__ == "__main__":
    main()
