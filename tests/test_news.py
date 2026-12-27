import datetime as dt
import json

import pandas as pd

from keiba import news


def test_parse_search_double_encoded():
    html = ('<div class="NewsList"><a href="https://news.netkeiba.com/?pid=news_view&no=353664">'
            '<h2 class="NewsTitle">【有馬記念】見出し</h2></a></div>'
            '<div class="NewsList"><a href="https://news.netkeiba.com/?pid=news_view&no=353600">'
            '<h2 class="NewsTitle">別の見出し</h2></a></div>')
    raw = json.dumps(json.dumps({"data": html}))
    assert news.parse_search(raw) == [(353664, "【有馬記念】見出し"), (353600, "別の見出し")]


def test_parse_article():
    html = ('<html><head><title>【有馬記念】タイトル | 競馬ニュース - netkeiba</title></head><body>'
            '<ul class="Nk_DataList"><li class="Time">2026年12月22日(火) 05時30分</li></ul>'
            '<div class="NewsArticle_Body">ロブチェンは状態がいい。<a href="https://db.netkeiba.com/horse/2023107089/">'
            'ロブチェン</a></div></body></html>')
    a = news.parse_article(html, 1)
    assert a.title == "【有馬記念】タイトル"
    assert a.published == dt.datetime(2026, 12, 22, 5, 30)
    assert a.horse_ids == ["2023107089"]


def test_count_terms_only_sentences_with_name():
    text = "ロブチェンは状態がいい。上積みもある。別の馬は疲れが心配。ロブチェンに不安はない。"
    sents = news.sentences_with(text, "ロブチェン")
    pos, neg = news.count_terms(sents)
    assert len(sents) == 2 and pos == 1 and neg == 1


def test_default_cutoff_is_friday_evening():
    assert news.default_cutoff("2026-12-27") == dt.datetime(2026, 12, 25, 21, 0)  # 日曜 → 金曜
    assert news.default_cutoff("2026-12-26") == dt.datetime(2026, 12, 25, 21, 0)  # 土曜 → 金曜
    assert news.default_cutoff("2027-01-11") == dt.datetime(2027, 1, 8, 21, 0)    # 月曜祝日 → 金曜


def test_save_features_keeps_manual_columns(tmp_path):
    base = {c: "" for c in news.FEATURE_COLUMNS}
    df = pd.DataFrame([{**base, "race_id": "1", "horse_id": "a", "n_articles": 1},
                       {**base, "race_id": "1", "horse_id": "b", "n_articles": 0}])
    p = news.save_features(df, tmp_path)
    old = pd.read_csv(p, dtype=str).fillna("")
    old.loc[old["horse_id"] == "a", "追い切り評価"] = "S"
    old.to_csv(p, index=False)
    df.loc[0, "n_articles"] = 3
    news.save_features(df, tmp_path)
    new = pd.read_csv(p, dtype=str).fillna("")
    assert new.loc[new["horse_id"] == "a", "追い切り評価"].item() == "S"
    assert new.loc[new["horse_id"] == "a", "n_articles"].item() == "3"


def test_estimate_interpolates_publish_time():
    nc = news.NewsCollector.__new__(news.NewsCollector)
    nc._cal = {100: dt.datetime(2026, 12, 1), 200: dt.datetime(2026, 12, 11)}
    assert nc.estimate(150) == dt.datetime(2026, 12, 6)
    assert nc.estimate(250) is None  # 取った範囲の外は見積もらない


def test_parse_training_grades():
    text = "（馬トク取材班） 【調教評価】 レガレイラ G クロワデュノール A ロブチェン B スポーツ報知 ほかの文"
    assert news.parse_training_grades(text) == {"レガレイラ": "G", "クロワデュノール": "A", "ロブチェン": "B"}


def test_no_at_skips_runs_of_missing_articles():
    nc = news.NewsCollector.__new__(news.NewsCollector)
    base = dt.datetime(2026, 9, 1)
    missing = set(range(5000, 5040))  # 40番続く欠番

    def published_at(no):
        return None if no in missing else base + dt.timedelta(minutes=no)
    nc.published_at = published_at
    when = base + dt.timedelta(minutes=7000)
    assert abs(nc.no_at(when, 1, 10000) - 7000) <= 20
