"""重賞の出走馬のニュースを netkeiba ニュースから集め、1頭1行の「ニュース特徴量」にする。

- 記事は news.netkeiba.com の検索API（馬名で検索）と記事ページから取る。robots.txt は全許可。
  取得は Fetcher（3秒以上あける・キャッシュ）を通す。記事ページは一度取ったら取り直さない。
- 未来の情報を使わないよう、記事の公開日時が「締め切り」より前のものだけを使う。
  締め切りの既定は「レース直前の金曜 21:00」（金曜の夜に集める運用に合わせる）。
- 記事本文はローカルのキャッシュ（data/、Git には上げない）にだけ置く。
  Git に上げるのは、数えた結果（件数・好材料/不安材料の語数など）と記事番号・見出しだけ。

人が読んで付ける項目（追い切り評価・陣営の調子など）は、CSV の空欄の列に後から書き込む。
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import urllib.parse as up
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

log = logging.getLogger(__name__)

NEWS_BASE = "https://news.netkeiba.com/"
NEWS_DIR = Path("news")
NO_SLACK = 1500  # 過去のレースで読む記事番号の範囲に足す余裕

# 馬名を含む文の中で数える語。誤検出を減らすため、短すぎる語・一般的すぎる語は入れない
POSITIVE = ["好調", "絶好調", "上積み", "良化", "上向き", "仕上がりは万全", "万全", "上々", "抜群", "文句なし",
            "手応え十分", "自信", "具合がいい", "状態はいい", "状態がいい", "状態は良", "デキはいい", "デキがいい",
            "動きは軽快", "鋭い伸び", "先着", "好気配", "気配がいい", "順調", "前進", "メイチ"]
NEGATIVE = ["不安", "心配", "疲れ", "反動", "物足り", "重め", "太め", "硬さ", "張り", "跛行", "様子見",
            "取り消", "回避", "いまひとつ", "いま一つ", "今ひとつ", "課題", "割り引", "割引", "微妙",
            "気になる", "遅れ", "出遅れ", "かかる", "折り合いを欠", "テンション", "ソエ", "外傷"]

FEATURE_COLUMNS = ["race_id", "date", "race_name", "horse_id", "horse_no", "name", "n_articles", "n_mentions",
                   "n_pos", "n_neg", "tone", "latest", "article_nos",
                   # 人が読んで付ける列（空欄で出す）
                   "追い切り評価", "陣営の調子", "好材料", "不安材料", "メモ"]


@dataclass
class Article:
    no: int
    title: str
    published: dt.datetime | None
    body: str
    horse_ids: list[str] = field(default_factory=list)


def parse_search(raw: str) -> list[tuple[int, str]]:
    """検索APIの応答 → [(記事番号, 見出し)]。応答は JSON 文字列が二重に包まれている。"""
    d = raw
    for _ in range(3):
        if isinstance(d, str) and d[:1] in ('"', "{", "["):
            try:
                d = json.loads(d)
                continue
            except ValueError:
                break
        break
    html = d.get("data", "") if isinstance(d, dict) else str(d)
    soup = BeautifulSoup(html, "html.parser")
    out = []
    for a in soup.select("a[href*='news_view']"):
        m = re.search(r"no=(\d+)", a["href"])
        if not m:
            continue
        t = a.select_one(".NewsTitle")
        out.append((int(m.group(1)), (t or a).get_text(" ", strip=True)))
    seen, uniq = set(), []
    for no, title in out:
        if no not in seen:
            seen.add(no)
            uniq.append((no, title))
    return uniq


def parse_total(raw: str) -> int | None:
    """検索APIの応答にある全件数（data-count）。"""
    m = re.search(r'data-count=\\*"(\d+)', raw)
    return int(m.group(1)) if m else None


def parse_article(html: str, no: int) -> Article:
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one(".NewsArticle_Body")
    title = soup.title.get_text(strip=True).split(" | ")[0] if soup.title else ""
    published = None
    t = soup.select_one("li.Time")
    m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日(?:\([^)]*\))?\s*(?:(\d{1,2})時(\d{1,2})分)?",
                  t.get_text(" ", strip=True) if t else html)
    if m:
        y, mo, d, h, mi = (int(x) if x else 0 for x in m.groups())
        published = dt.datetime(y, mo, d, h, mi)
    text = body.get_text(" ", strip=True) if body else ""
    hids = sorted(set(re.findall(r"db\.netkeiba\.com/horse/(\d{10})", str(body) if body else "")))
    return Article(no=no, title=title, published=published, body=text, horse_ids=hids)


def parse_training_grades(text: str) -> dict[str, str]:
    """スポーツ報知の「【調教評価】 馬名 G 馬名 A …」の一覧 → {馬名: 評価}。G が最高、次に A・B・C。"""
    out = {}
    for block in re.findall(r"【調教評価】(.*?)(?:スポーツ報知|【|$)", text, flags=re.S):
        for name, grade in re.findall(r"([^\s\d（）()【】]+)\s+([GSABCD])(?=\s|$)", block):
            out[name] = grade
    return out


def sentences_with(text: str, name: str) -> list[str]:
    return [s for s in re.split(r"(?<=[。！？!?])", text) if name in s]


def count_terms(sents: list[str]) -> tuple[int, int]:
    pos = sum(s.count(w) for s in sents for w in POSITIVE)
    neg = sum(s.count(w) for s in sents for w in NEGATIVE)
    return pos, neg


def default_cutoff(race_date: str) -> dt.datetime:
    """締め切り＝そのレースの直前の金曜 21:00（土日・月曜祝日のどのレースも同じ金曜で切る）。
    金曜の夜に集める運用と、過去分の集め直し（backfill）で同じ条件にするため。"""
    d = dt.date.fromisoformat(race_date)
    back = (d.weekday() - 4) % 7 or 7  # 金曜のレースはその前の週の金曜
    f = d - dt.timedelta(days=back)
    return dt.datetime(f.year, f.month, f.day, 21, 0)


class NewsCollector:
    def __init__(self, collector, window_days: int = 14, pages: int = 2):
        self.col = collector
        self.fetcher = collector.fetcher
        self.window_days = window_days
        self.pages = pages
        self._cal: dict[int, dt.datetime] = {}  # 記事番号 → 公開日時（取った記事から）
        self._range: tuple[int, int] | None = None  # 過去のレースで使う記事番号の範囲

    def _card(self, race_id: str, race_date: str) -> dict:
        """出馬表。過去のレースは DB（結果）から作る。"""
        if dt.date.fromisoformat(race_date) < dt.date.today():
            card = _card_from_db(self.col.engine, race_id)
            if card and card["entries"] and all(e.get("horse_name") for e in card["entries"]):
                return card
        return self.col.fetch_racecard(race_id, race_date)

    def _search_url(self, keyword: str, page: int) -> str:
        return (f"{NEWS_BASE}?pid=api_get_news_search&input=UTF-8&output=json&limit=30"
                f"&page={page}&keyword={up.quote(keyword)}")

    def search_page(self, keyword: str, page: int) -> tuple[list[tuple[int, str]], int | None]:
        # 検索結果は日々変わるので1日だけキャッシュ
        raw = self.fetcher.get_html(self._search_url(keyword, page), max_age_sec=86400)
        return parse_search(raw), parse_total(raw)

    def search_pages(self, keyword: str, max_pages: int, first: int = 1):
        """検索結果を1ページ（30件）ずつ返す（新しい記事から）。"""
        for page in range(first, first + max_pages):
            got, _ = self.search_page(keyword, page)
            yield got
            if len(got) < 30:
                return

    def published_at(self, no: int) -> dt.datetime | None:
        """記事番号の公開日時。記事が無い番号は近くの番号で代用する。"""
        for k in range(6):
            try:
                a = self.article(no - k)
            except Exception:  # noqa: BLE001
                continue
            if a.published:
                return a.published
        return None

    def no_at(self, when: dt.datetime, lo: int, hi: int) -> int:
        """公開日時が when 以下になる最大の記事番号（二分探索）。"""
        while hi - lo > 20:
            mid = (lo + hi) // 2
            t = None
            for probe in range(mid, max(lo, mid - 60), -7):  # 欠番が続く所は、さらに前の番号で代わりに見る
                t = self.published_at(probe)
                if t is not None:
                    break
            if t is None or t > when:
                hi = mid
            else:
                lo = mid
        return lo

    def first_page_before(self, keyword: str, no_max: int, total: int) -> int:
        """検索結果で、記事番号が no_max 以下の記事が始まるページ（二分探索）。"""
        lo, hi = 1, max(1, (total + 29) // 30)
        while lo < hi:
            mid = (lo + hi) // 2
            got, _ = self.search_page(keyword, mid)
            if got and min(n for n, _ in got) > no_max:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def search(self, keyword: str) -> list[tuple[int, str]]:
        return [x for page in self.search_pages(keyword, self.pages) for x in page]

    def article(self, no: int) -> Article:
        a = parse_article(self.fetcher.get_html(f"{NEWS_BASE}?pid=news_view&no={no}"), no)
        if a.published:
            self._cal[no] = a.published
        return a

    def estimate(self, no: int) -> dt.datetime | None:
        """記事番号から公開日時を見積もる（取った記事の番号と日時の間を直線で）。番号は時間とともに増える。
        取った範囲の外は見積もらない（外挿は外れやすいため）。"""
        if len(self._cal) < 2:
            return None
        nos = sorted(self._cal)
        if no < nos[0] or no > nos[-1]:
            return None
        if no in self._cal:
            return self._cal[no]
        i = next(k for k, n in enumerate(nos) if n > no)
        lo, hi = nos[i - 1], nos[i]
        t0, t1 = self._cal[lo], self._cal[hi]
        return t0 + (t1 - t0) * ((no - lo) / (hi - lo))

    def horse_articles(self, name: str, cutoff: dt.datetime, max_pages: int | None = None) -> list[Article]:
        """馬名で検索し、締め切り前 window_days 日以内の記事（本文か見出しに馬名を含む）を返す。

        記事番号は新しいほど大きい。番号から見積もった日時が窓の外の記事は取りに行かず、
        窓より古い記事が出たらそこで止める（過去のレースでも、取る記事を窓の中だけに絞れる）。"""
        start = cutoff - dt.timedelta(days=self.window_days)
        slack = dt.timedelta(days=3)  # 番号からの日時の見積もりは公開順のずれで外れることがある
        arts = []
        first = 1
        if self._range:  # 過去のレース：締め切りの記事番号より古い記事が始まるページから読む
            got, total = self.search_page(name, 1)
            if total and got and min(n for n, _ in got) > self._range[1]:
                first = self.first_page_before(name, self._range[1], total)
        for page in self.search_pages(name, max_pages or self.pages, first=first):
            if self._range and page and max(n for n, _ in page) < self._range[0]:
                return arts
            for no, _title in sorted(page, reverse=True):
                if self._range and not (self._range[0] <= no <= self._range[1]):
                    continue
                est = self.estimate(no)
                if est is not None and est > cutoff + slack:
                    continue
                if est is not None and est < start - slack:
                    continue
                try:
                    a = self.article(no)
                except Exception as e:  # noqa: BLE001 記事1本の失敗で全体を止めない
                    log.warning("記事 %s を取れませんでした: %s", no, e)
                    continue
                if a.published is None:
                    continue
                if a.published < start:
                    if self._range:  # 過去のレースは番号の範囲で止める（公開順のずれで古い記事が混ざっても続ける）
                        continue
                    return arts
                if a.published <= cutoff and (name in a.body or name in a.title):
                    arts.append(a)
        return arts

    def race_features(self, race_id: str, race_date: str, cutoff: dt.datetime | None = None) -> pd.DataFrame:
        card = self._card(race_id, race_date)
        cutoff = cutoff or default_cutoff(race_date)
        self._range = None
        if cutoff < dt.datetime.now() - dt.timedelta(days=2):
            # 締め切りと窓の始まりに当たる記事番号を先に探す（検索結果の奥を全部読まずに済む）
            got, _ = self.search_page(card["entries"][0].get("horse_name") or "競馬", 1)
            top = max((n for n, _ in got), default=0)
            if top:
                start = cutoff - dt.timedelta(days=self.window_days)
                lo = max(1, top - 200_000)
                n_cut = self.no_at(cutoff, lo, top)
                n_start = self.no_at(start, lo, n_cut)
                # 記事番号は公開順と少しずれる（下書き時に番号が付くため、数百番前後する）ので、両端に余裕を持たせる
                self._range = (max(1, n_start - NO_SLACK), n_cut + NO_SLACK)
        rows = []
        for e in card["entries"]:
            if e.get("cancelled"):
                continue
            name = e.get("horse_name") or e.get("name") or ""
            # 過去のレースは検索結果の奥まで見る（新しい記事が先に並ぶため）
            deep = 40 if cutoff < dt.datetime.now() - dt.timedelta(days=2) else None
            arts = self.horse_articles(name, cutoff, max_pages=deep) if name else []
            sents = [s for a in arts for s in sentences_with(a.title + "。" + a.body, name)]
            grade, grade_src = "", ""
            for a in sorted(arts, key=lambda x: x.published):  # 新しい評価で上書き
                g = parse_training_grades(a.body).get(name)
                if g:
                    grade, grade_src = g, f"調教評価(スポーツ報知) 記事{a.no}"
            pos, neg = count_terms(sents)
            rows.append({
                "race_id": race_id, "date": race_date, "race_name": card["race"].get("race_name"),
                "horse_id": e.get("horse_id"), "horse_no": e.get("horse_no"), "name": name,
                "n_articles": len(arts), "n_mentions": len(sents), "n_pos": pos, "n_neg": neg,
                "tone": round((pos - neg) / (pos + neg + 1), 3),
                "latest": max((a.published for a in arts), default=None),
                "article_nos": " ".join(str(a.no) for a in arts),
                "追い切り評価": grade, "メモ": grade_src,
            })
        df = pd.DataFrame(rows)
        for c in FEATURE_COLUMNS:
            if c not in df:
                df[c] = ""
        return df[FEATURE_COLUMNS]


def _card_from_db(engine, race_id: str) -> dict | None:
    from . import db
    race = db.read_sql(engine, "select * from races where race_id = :r", {"r": race_id})
    if race.empty:
        return None
    ent = db.read_sql(engine, "select e.horse_id, e.horse_no, h.name horse_name from entries e "
                              "left join horses h using(horse_id) where e.race_id = :r order by e.horse_no",
                      {"r": race_id})
    return {"race": race.iloc[0].to_dict(), "entries": ent.to_dict("records")}


def save_features(df: pd.DataFrame, out_dir: Path = NEWS_DIR) -> Path:
    """news/features/{race_id}.csv に保存する。人が書き込んだ列は上書きしない。"""
    out_dir = Path(out_dir) / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    race_id = str(df["race_id"].iloc[0])
    path = out_dir / f"{race_id}.csv"
    if path.exists():
        old = pd.read_csv(path, dtype=str).fillna("")
        manual = ["追い切り評価", "陣営の調子", "好材料", "不安材料", "メモ"]
        keep = old.set_index("horse_id")[manual]
        df = df.set_index(df["horse_id"].astype(str))
        for c in manual:
            filled = keep[c].reindex(df.index).fillna("")
            df[c] = filled.where(filled != "", df[c])
        df = df.reset_index(drop=True)
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def load_features(news_dir: Path = NEWS_DIR) -> pd.DataFrame:
    files = sorted((Path(news_dir) / "features").glob("*.csv"))
    if not files:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    return pd.concat([pd.read_csv(f, dtype={"race_id": str, "horse_id": str}) for f in files], ignore_index=True)


def graded_races(collector, date: str) -> list[tuple[str, str]]:
    """その日の重賞の（race_id, レース名）。出馬表のグレードで判定する。"""
    out = []
    for rid in collector.upcoming_race_ids(date):
        try:
            race = collector.fetch_racecard(rid, date)["race"]
        except Exception as e:  # noqa: BLE001
            log.warning("%s の出馬表を取れませんでした: %s", rid, e)
            continue
        if race.get("grade") in ("G1", "G2", "G3"):
            out.append((rid, race.get("race_name") or ""))
    return out


def evaluate(features: pd.DataFrame, engine) -> dict:
    """ニュース特徴量が、オッズ（市場）の見立て以上に結果を当てていたかを確かめる。

    - 各馬の市場の勝率 = (1/単勝オッズ) をレース内で合計1に直したもの
    - tone（好材料と不安材料の語数の差）で馬を3つに分け、実際の勝率・3着内率と、市場の勝率の平均、
      単勝を100円ずつ買ったときの回収率を比べる
    - ロジスティック回帰で、市場の勝率に tone を足したときの係数も出す（サンプルが少ないうちは参考）
    """
    from . import db
    if features.empty:
        return {"races": 0}
    ids = ",".join(f"'{r}'" for r in features["race_id"].astype(str).unique())
    res = db.read_sql(engine, f"select race_id, horse_id, finish_pos, odds_win from entries where race_id in ({ids})")
    df = features.astype({"race_id": str, "horse_id": str}).merge(res, on=["race_id", "horse_id"], how="inner")
    df = df[df["odds_win"].notna() & (df["odds_win"] > 0)]
    if df.empty:
        return {"races": 0}
    df["market_p"] = (1 / df["odds_win"]) / df.groupby("race_id")["odds_win"].transform(lambda o: (1 / o).sum())
    df["win"] = (df["finish_pos"] == 1).astype(int)
    df["top3"] = (df["finish_pos"] <= 3).astype(int)
    df["band"] = pd.cut(df["tone"].astype(float), [-1.01, -0.2, 0.2, 1.01], labels=["不安が多い", "どちらとも", "好材料が多い"])
    rows = []
    for band, g in df.groupby("band", observed=True):
        rows.append({"区分": str(band), "頭数": len(g), "勝率": g["win"].mean(), "市場の勝率": g["market_p"].mean(),
                     "3着内率": g["top3"].mean(), "単勝回収率": (g["win"] * g["odds_win"]).sum() / len(g)})
    out = {"races": int(df["race_id"].nunique()), "horses": len(df), "bands": rows}
    try:
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        X = np.column_stack([np.log(df["market_p"].clip(1e-4)), df["tone"].astype(float), np.log1p(df["n_articles"])])
        m = LogisticRegression(C=1e6, max_iter=1000).fit(X, df["win"])
        out["coef"] = dict(zip(["log市場勝率", "tone", "log記事数"], [round(float(c), 3) for c in m.coef_[0]]))
    except Exception as e:  # noqa: BLE001
        out["coef_error"] = str(e)
    return out
