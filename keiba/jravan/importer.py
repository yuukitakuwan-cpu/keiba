"""JRA-VAN のレコード → 今の DB（races / entries / payouts / odds / horses / pedigrees / jockeys /
trainers / trainings）。

netkeiba と同じ ID を使うので、両方のデータが同じ表に並ぶ：
- race_id = 年4桁 + 競馬場2桁 + 回2桁 + 日目2桁 + R2桁（netkeiba の JRA レースIDと同じ）
- horse_id = 血統登録番号、jockey_id / trainer_id = JRA の5桁コード（netkeiba と同じ）
血統の sire_id / damsire_id だけは JRA-VAN の「繁殖登録番号」（頭に B を付ける）になる。
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from .. import db
from ..constants import CLASS_RANK, VENUES
from ..parsers.common import class_code
from .spec import parse_record

log = logging.getLogger(__name__)

# ------------------------------------------------------------------ コード表
TRACK = {  # トラックコード → (surface, direction, inout)
    "10": ("芝", "直線", None), "11": ("芝", "左", None), "12": ("芝", "左", "外"),
    "13": ("芝", "左", "内-外"), "14": ("芝", "左", "外-内"), "15": ("芝", "左", "内2周"),
    "16": ("芝", "左", "外2周"), "17": ("芝", "右", None), "18": ("芝", "右", "外"),
    "19": ("芝", "右", "内-外"), "20": ("芝", "右", "外-内"), "21": ("芝", "右", "内2周"),
    "22": ("芝", "右", "外2周"), "23": ("ダート", "左", None), "24": ("ダート", "右", None),
    "25": ("ダート", "左", "内"), "26": ("ダート", "右", "外"), "27": ("ダート", "左", None),
    "28": ("ダート", "右", None), "29": ("ダート", "直線", None),
    "51": ("障害", None, None), "52": ("障害", None, None), "53": ("障害", "左", None),
    "54": ("障害", None, None), "55": ("障害", None, "外"), "56": ("障害", None, "外-内"),
    "57": ("障害", None, "内-外"), "58": ("障害", None, "内2周"), "59": ("障害", None, "外2周"),
}
GOING = {"1": "良", "2": "稍重", "3": "重", "4": "不良"}
WEATHER = {"1": "晴", "2": "曇", "3": "雨", "4": "小雨", "5": "雪", "6": "小雪"}
GRADE = {"A": "G1", "B": "G2", "C": "G3", "D": "G3", "F": "G1", "G": "G2", "H": "G3", "L": "L"}
SEX = {"1": "牡", "2": "牝", "3": "セ"}
ABNORMAL = {"1": "取消", "2": "除外", "3": "除外", "4": "中止", "5": "失格", "7": "降着"}
AGE_COND = {"11": "2歳", "12": "3歳", "13": "3歳以上", "14": "4歳以上", "18": "3歳以上", "19": "4歳以上"}
AFFIL = {"1": "美浦", "2": "栗東", "3": "地方", "4": "海外"}
CENTER = {"0": "美浦", "1": "栗東"}
MARGIN = {"A": "アタマ", "H": "ハナ", "K": "クビ", "T": "大", "D": "同着", "Z": "10"}


def margin_text(code: str) -> str | None:
    """着差コード（3文字）→ netkeiba と同じ表記（'クビ' '1.1/2' '3/4' '大' など）。"""
    c = (code or "").replace("_", " ").ljust(3)
    if not c.strip():
        return None
    if c[0] in MARGIN:
        return MARGIN[c[0]]
    whole = c[0].strip()
    frac = {"12": "1/2", "14": "1/4", "34": "3/4"}.get(c[1:3], "")
    return f"{whole}.{frac}" if whole and frac else (whole or frac or None)


def class_name_of(cond: str) -> str | None:
    """競走条件コード（最若年条件）→ クラス名。2019年以前の「500万下」なども新しい呼び方にそろえる。"""
    if not cond or cond == "000":
        return None
    if cond == "701":
        return "新馬"
    if cond in ("702", "703"):
        return "未勝利"
    if cond == "999":
        return "オープン"
    n = int(cond)
    if n <= 5:
        return "1勝クラス"
    if n <= 10:
        return "2勝クラス"
    if n <= 16:
        return "3勝クラス"
    return "オープン"


def _i(s: str | None) -> int | None:
    s = (s or "").strip()
    return int(s) if s.isdigit() else None


def _f10(s: str | None) -> float | None:
    """'0362' → 36.2（0 や記号は None）"""
    v = _i(s)
    return v / 10 if v else None


def _date(y: str, md: str) -> str:
    return f"{y}-{md[:2]}-{md[2:]}"


def race_id_of(r: dict) -> str:
    return (r["開催年"] + r["競馬場コード"] + r["開催回[第N回]"].zfill(2) + r["開催日目[N日目]"].zfill(2)
            + r["レース番号"].zfill(2))


def _combo(s: str, width: int, ordered: bool) -> str | None:
    s = s.strip()
    if not s or not s.strip("0"):
        return None
    nums = [int(s[i:i + width]) for i in range(0, len(s), width)]
    if any(n == 0 for n in nums):
        return None
    return "-".join(str(n) for n in (nums if ordered else sorted(nums)))


# ------------------------------------------------------------------ レコード → 行
def race_row(r: dict) -> dict | None:
    if r["競馬場コード"] not in VENUES or r["データ区分"] in ("0", "9", "A", "B"):
        return None
    surface, direction, inout = TRACK.get(r["トラックコード"], (None, None, None))
    grade = GRADE.get(r["グレードコード"])
    cls = class_name_of(r["競走条件コード最若年条件"])
    if grade:
        cls = "オープン"
    age = AGE_COND.get(r["競走種別コード"])
    name = unicodedata.normalize("NFKC", r["競走名本題"]) or f"{age or ''}{cls or ''}"
    going = r["芝馬場状態コード"] if surface in ("芝", "障害") else r["ダート馬場状態コード"]
    laps = [_i(x) for x in r["ラップタイム"]]
    laps = [x / 10 for x in laps if x]
    corners = {f"{c['コーナー']}コーナー": c["各通過順位"] for c in r["コーナー通過順位"]
               if c["コーナー"] not in ("", "0") and c["各通過順位"]}
    st = r["発走時刻"]
    return {
        "race_id": race_id_of(r), "date": _date(r["開催年"], r["開催月日"]),
        "venue_code": r["競馬場コード"], "venue": VENUES[r["競馬場コード"]],
        "kai": _i(r["開催回[第N回]"]), "nichi": _i(r["開催日目[N日目]"]), "race_no": _i(r["レース番号"]),
        "race_name": name, "grade": grade, "class_name": cls, "class_code": class_code(cls, grade),
        "age_cond": age, "conditions": None, "surface": surface, "direction": direction, "inout": inout,
        "distance": _i(r["距離"]), "weather": WEATHER.get(r["天候コード"]), "track_condition": GOING.get(going),
        "start_time": f"{st[:2]}:{st[2:]}" if _i(st) else None,
        "field_size": _i(r["出走頭数"]) or _i(r["登録頭数"]),
        "pace_front3f": _f10(r["前3ハロン"]), "pace_back3f": _f10(r["後3ハロン"]),
        "lap_times": " - ".join(f"{x:.1f}" for x in laps) or None,
        "corner_orders": json.dumps(corners, ensure_ascii=False) if corners else None,
        "updated_at": dt.datetime.now(),
    }


def entry_rows(r: dict) -> tuple[dict, dict, dict, dict] | None:
    """SE → (entries, horses, jockeys, trainers) の各1行"""
    if r["競馬場コード"] not in VENUES or r["データ区分"] in ("0", "9", "A", "B"):
        return None
    horse_no = _i(r["馬番"])
    if not horse_no:
        return None
    ab = r["異常区分コード"]
    status = ABNORMAL.get(ab)
    pos = _i(r["確定着順"])
    if ab in ("1", "2", "3", "4", "5") or not pos:
        pos = None
    t = _i(r["走破タイム"])
    time_sec = (t // 1000) * 60 + (t % 1000) / 10 if t else None
    hw = _i(r["馬体重"])
    hw = hw if hw and 2 <= hw <= 998 else None
    diff = _i(r["増減差"])
    wdiff = None
    if hw and diff is not None and diff != 999:
        wdiff = -diff if r["増減符号"] == "-" else diff
    corners = [_i(r[f"{k}コーナーでの順位"]) for k in (1, 2, 3, 4)]
    passing = "-".join(str(c) for c in corners if c) or None
    l3 = _i(r["後3ハロンタイム"])
    prize = (_i(r["獲得本賞金"]) or 0) + (_i(r["獲得付加賞金"]) or 0)
    entry = {
        "race_id": race_id_of(r), "horse_no": horse_no, "frame_no": _i(r["枠番"]),
        "horse_id": r["血統登録番号"], "sex": SEX.get(r["性別コード"]), "age": _i(r["馬齢"]),
        "weight_carried": _f10(r["負担重量"]), "jockey_id": r["騎手コード"] if _i(r["騎手コード"]) else None,
        "trainer_id": r["調教師コード"] if _i(r["調教師コード"]) else None,
        "horse_weight": hw, "weight_diff": wdiff, "odds_win": _f10(r["単勝オッズ"]),
        "popularity": _i(r["単勝人気順"]) or None, "finish_pos": pos, "finish_status": status,
        "time_sec": time_sec, "margin": margin_text(r["着差コード"]) if pos and pos > 1 else None,
        "passing": passing, "last3f": l3 / 10 if l3 and l3 != 999 else None,
        "prize": prize / 100 if prize else None,
    }
    horse = {"horse_id": r["血統登録番号"], "name": r["馬名"], "updated_at": dt.datetime.now()}
    jockey = {"jockey_id": entry["jockey_id"], "name": r["騎手名略称"]} if entry["jockey_id"] else None
    trainer = ({"trainer_id": entry["trainer_id"], "name": r["調教師名略称"],
                "affiliation": AFFIL.get(r["東西所属コード"])} if entry["trainer_id"] else None)
    return entry, horse, jockey, trainer


PAY_TYPES = [("単勝払戻", "単勝", "馬番", 2, True), ("複勝払戻", "複勝", "馬番", 2, True),
             ("枠連払戻", "枠連", "組番", 1, False), ("馬連払戻", "馬連", "組番", 2, False),
             ("ワイド払戻", "ワイド", "組番", 2, False), ("馬単払戻", "馬単", "組番", 2, True),
             ("3連複払戻", "三連複", "組番", 2, False), ("3連単払戻", "三連単", "組番", 2, True)]


def payout_rows(r: dict) -> list[dict]:
    if r["競馬場コード"] not in VENUES or r["データ区分"] == "0":
        return []
    rid, out = race_id_of(r), []
    for field, bt, key, width, ordered in PAY_TYPES:
        for p in r.get(field, []):
            combo = _combo(p.get(key, ""), width, ordered)
            pay = _i(p.get("払戻金"))
            if combo and pay:
                out.append({"race_id": rid, "bet_type": bt, "combination": combo, "payout": pay,
                            "popularity": _i(p.get("人気順"))})
    return out


ODDS_TYPES = {"O1": [("単勝オッズ", "単勝", "馬番", 2, "オッズ", None), ("複勝オッズ", "複勝", "馬番", 2, "最低オッズ", "最高オッズ")],
              "O2": [("馬連オッズ", "馬連", "組番", 2, "オッズ", None)],
              "O3": [("ワイドオッズ", "ワイド", "組番", 2, "最低オッズ", "最高オッズ")],
              "O5": [("3連複オッズ", "三連複", "組番", 2, "オッズ", None)]}


def odds_rows(rec_id: str, r: dict) -> list[dict]:
    if r["競馬場コード"] not in VENUES or r["データ区分"] in ("0", "9"):
        return []
    status = "result" if r["データ区分"] in ("4", "5") else "middle"
    ann = r.get("発表月日時分", "")
    official = (f"{r['開催年']}-{ann[:2]}-{ann[2:4]} {ann[4:6]}:{ann[6:8]}" if _i(ann) else None)
    rid, out, now = race_id_of(r), [], dt.datetime.now()
    for field, bt, key, width, lo, hi in ODDS_TYPES.get(rec_id, []):
        for o in r.get(field, []):
            combo = _combo(o.get(key, ""), width, ordered=False)
            v = _f10(o.get(lo))
            if not combo or v is None:
                continue
            out.append({"race_id": rid, "bet_type": bt, "combination": combo, "status": status, "odds": v,
                        "odds_max": _f10(o.get(hi)) if hi else None, "popularity": _i(o.get("人気順")),
                        "official_datetime": official, "fetched_at": now})
    return out


def horse_master_rows(r: dict) -> tuple[dict, dict]:
    b = r["生年月日"]
    ped = r["3代血統情報"]  # 父, 母, 父父, 父母, 母父, 母母, ...

    def bid(i):
        x = ped[i]["繁殖登録番号"] if i < len(ped) else ""
        return "B" + x if x.strip("0") else None

    horse = {"horse_id": r["血統登録番号"], "name": r["馬名"],
             "birth_date": f"{b[:4]}-{b[4:6]}-{b[6:]}" if _i(b) else None,
             "breeder": r["生産者名(法人格無)"] or None, "origin": r["産地名"] or None,
             "owner": r["馬主名(法人格無)"] or None, "detail_fetched": True, "updated_at": dt.datetime.now()}
    pedigree = {"horse_id": r["血統登録番号"], "sire_id": bid(0), "sire_name": ped[0]["馬名"] or None,
                "dam_id": bid(1), "dam_name": ped[1]["馬名"] or None,
                "damsire_id": bid(4), "damsire_name": ped[4]["馬名"] or None}
    return horse, pedigree


def training_row(rec_id: str, r: dict) -> dict | None:
    d, hid = r["調教年月日"], r["血統登録番号"]
    if not _i(d) or not hid.strip("0"):
        return None
    get = lambda k: next((v for n, v in r.items() if n.startswith(k)), None)  # noqa: E731
    row = {"horse_id": hid, "date": f"{d[:4]}-{d[4:6]}-{d[6:]}", "time": r["調教時刻"],
           "kind": "坂路" if rec_id == "HC" else "ウッド", "center": CENTER.get(r["トレセン区分"]),
           "course": r.get("コース") or None,
           "t4f": _f10(get("4ハロンタイム合計")), "t3f": _f10(get("3ハロンタイム合計")),
           "t2f": _f10(get("2ハロンタイム合計")), "t1f": _f10(get("ラップタイム(200M~0M)")),
           "t5f": _f10(get("5ハロンタイム合計")), "t6f": _f10(get("6ハロンタイム合計"))}
    return row


# ------------------------------------------------------------------ 取り込み
def iter_records(path: Path) -> Iterator[bytes]:
    with open(path, "rb") as f:
        for line in f:
            line = line.rstrip(b"\r\n")
            if len(line) >= 2:
                yield line


class Importer:
    """ファイルのレコードを読み、まとめて DB に書く（同じレコードを何度入れても結果は同じ）。"""

    WANTED = {"RA", "SE", "HR", "O1", "O2", "O3", "O5", "UM", "KS", "CH", "HC", "WC"}

    def __init__(self, engine, layouts: dict, batch: int = 2000, combo_odds_since: str = "2019-01-01"):
        """combo_odds_since より前のレースは、馬連・ワイド・三連複のオッズを入れない（量が多すぎるため）。"""
        self.engine, self.layouts, self.batch = engine, layouts, batch
        self.combo_since = combo_odds_since.replace("-", "")
        self.buf: dict[str, list] = defaultdict(list)
        self.stats: Counter = Counter()

    def add(self, line: bytes) -> None:
        rec_id = line[:2].decode("ascii", errors="replace")
        if rec_id not in self.WANTED or rec_id not in self.layouts:
            self.stats["skip_" + rec_id] += 1
            return
        r = parse_record(line, self.layouts[rec_id])
        self.stats[rec_id] += 1
        b = self.buf
        if rec_id == "RA":
            row = race_row(r)
            if row:
                b["races"].append(row)
        elif rec_id == "SE":
            res = entry_rows(r)
            if res:
                e, h, j, t = res
                b["entries"].append(e)
                b["horses_min"].append(h)
                if j:
                    b["jockeys_min"].append(j)
                if t:
                    b["trainers"].append(t)
        elif rec_id == "HR":
            b["payouts"].extend(payout_rows(r))
        elif rec_id in ODDS_TYPES:
            if rec_id != "O1" and r["開催年"] + r["開催月日"] < self.combo_since:
                self.stats["old_" + rec_id] += 1
            else:
                b["odds"].extend(odds_rows(rec_id, r))
        elif rec_id == "UM":
            h, p = horse_master_rows(r)
            b["horses"].append(h)
            b["pedigrees"].append(p)
        elif rec_id == "KS":
            b["jockeys"].append({"jockey_id": r["騎手コード"], "name": r["騎手名"],
                                 "affiliation": AFFIL.get(r["騎手東西所属コード"]), "detail_fetched": True})
        elif rec_id == "CH":
            b["trainers"].append({"trainer_id": r["調教師コード"], "name": r["調教師名"],
                                  "affiliation": AFFIL.get(r["調教師東西所属コード"])})
        elif rec_id in ("HC", "WC"):
            row = training_row(rec_id, r)
            if row:
                b["trainings"].append(row)
        if sum(len(v) for v in b.values()) >= self.batch:
            self.flush()

    def flush(self) -> None:
        b, self.buf = self.buf, defaultdict(list)
        if not any(b.values()):
            return
        with self.engine.begin() as c:
            # 名前だけの行（SE から）は既存の詳しい値を消さない
            if b["horses_min"]:
                db.upsert(c, db.horses, _dedup(b["horses_min"], "horse_id"), keep_existing=("name",), update=False)
            if b["horses"]:
                db.upsert(c, db.horses, _dedup(b["horses"], "horse_id"))
            if b["jockeys_min"]:
                db.upsert(c, db.jockeys, _dedup(b["jockeys_min"], "jockey_id"), update=False)
            if b["jockeys"]:
                db.upsert(c, db.jockeys, _dedup(b["jockeys"], "jockey_id"))
            if b["trainers"]:
                db.upsert(c, db.trainers, _dedup(b["trainers"], "trainer_id"), keep_existing=("affiliation",))
            for name in ("races", "entries", "payouts", "odds", "pedigrees", "trainings"):
                if b[name]:
                    t = getattr(db, name)
                    pk = [col.name for col in t.primary_key.columns]
                    db.upsert(c, t, _dedup(b[name], *pk))

    def run(self, lines: Iterable[bytes]) -> Counter:
        for line in lines:
            self.add(line)
        self.flush()
        return self.stats


def _dedup(rows: list[dict], *keys: str) -> list[dict]:
    seen: dict = {}
    for r in rows:
        seen[tuple(r[k] for k in keys)] = r  # 後のもの（新しいデータ）を優先
    return list(seen.values())
