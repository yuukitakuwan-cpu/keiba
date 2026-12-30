"""JV-Data 仕様書（Excel版）から、レコードの項目位置を読み取る。

仕様書は JRA-VAN の SDK に含まれる `JV-Data4901.xlsx`（`data/jravan_docs/` に置く）。
位置を手で写すと間違えやすいので、Excel の「フォーマット」シートから機械的に作る。
openpyxl を使わず、xlsx（zip + XML）を直接読む。
"""
from __future__ import annotations

import json
import re
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
_M = "{%s}" % _NS["m"]


def _text(el) -> str:
    """セルの文字列（ふりがな rPh は除く）。"""
    out = []
    for ch in el:
        if ch.tag == _M + "t":
            out.append(ch.text or "")
        elif ch.tag == _M + "r":
            out.extend(t.text or "" for t in ch.iter(_M + "t"))
    return "".join(out)


def read_sheet(path: Path, name: str) -> list[dict[str, str]]:
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        ss = [_text(si) for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS)]
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = {r.get("Id"): r.get("Target") for r in ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))}
    target = None
    for s in wb.find("m:sheets", _NS):
        if s.get("name") == name:
            target = rels[s.get("{%s}id" % _NS["r"])].lstrip("/")
            target = target if target.startswith("xl/") else "xl/" + target
    if target is None:
        raise KeyError(f"シート {name} がありません")
    rows = []
    for row in ET.fromstring(z.read(target)).iter(_M + "row"):
        r = {}
        for c in row.findall("m:c", _NS):
            col = re.match(r"[A-Z]+", c.get("r")).group(0)
            v, t = c.find("m:v", _NS), c.get("t")
            if t == "s" and v is not None:
                val = ss[int(v.text)]
            elif t == "inlineStr":
                is_ = c.find("m:is", _NS)
                val = _text(is_) if is_ is not None else ""
            else:
                val = v.text if v is not None else None
            if val not in (None, ""):
                r[col] = val
        rows.append(r)
    return rows


def _num(s) -> int | None:
    if s is None:
        return None
    s = unicodedata.normalize("NFKC", str(s)).strip().strip("()").strip()
    return int(float(s)) if re.fullmatch(r"\d+(\.0)?", s) else None


def _clean(name: str) -> str:
    name = unicodedata.normalize("NFKC", name).replace("\n", "").strip()
    return re.sub(r"\s+", "", name).strip("<>")


def parse_layouts(xlsx: Path) -> dict[str, dict]:
    """{レコード種別ID: {"title", "length", "fields": [...]}}

    field = {"name", "pos"(1始まり), "len", "repeat"(1以上), "sub": [{"name","pos"(グループ内1始まり),"len"}] }
    """
    rows = read_sheet(xlsx, "フォーマット")
    out: dict[str, dict] = {}
    cur = None
    for r in rows:
        b = r.get("B", "")
        if r.get("F") == "レコード長":
            cur = {"title": _clean(re.sub(r"^[0-9０-９]+[．.]", "", b)), "length": _num(r.get("H")), "fields": []}
            continue
        if cur is None:
            continue
        if _num(b) is not None and "E" in r and _num(r.get("F")) is not None:
            name = _clean(r["E"])
            f = {"name": name, "pos": _num(r["F"]), "len": _num(r.get("H")), "repeat": _num(r.get("G")) or 1,
                 "sub": []}
            cur["fields"].append(f)
            if name == "レコード種別ID":
                m = re.search(r'"([A-Z0-9]{2})"', r.get("K", ""))
                if m:
                    out[m.group(1)] = cur
        elif re.fullmatch(r"[a-z]", r.get("C", "")) and cur["fields"] and "E" in r:
            cur["fields"][-1]["sub"].append({"name": _clean(r["E"]), "pos": _num(r.get("F")), "len": _num(r.get("H"))})
    # 繰返しグループで、親の「バイト」が1回分の長さになっているか確認
    for rec in out.values():
        for f in rec["fields"]:
            if f["sub"] and f["len"] is None:
                f["len"] = sum(s["len"] for s in f["sub"])
    return out


def load_layouts(xlsx: Path, cache: Path | None = None) -> dict[str, dict]:
    if cache and cache.exists() and cache.stat().st_mtime >= xlsx.stat().st_mtime:
        return json.loads(cache.read_text(encoding="utf-8"))
    lay = parse_layouts(xlsx)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(lay, ensure_ascii=False, indent=1), encoding="utf-8")
    return lay


def parse_record(line: bytes, layout: dict) -> dict:
    """1レコード（Shift_JIS のバイト列）→ {項目名: 値 | [値...] | [{サブ項目: 値}...]}。値は前後の空白を除いた文字列。"""
    def dec(b: bytes) -> str:
        return b.decode("cp932", errors="replace").strip().strip("　").strip()

    rec: dict = {}
    for f in layout["fields"]:
        start, ln, rep = f["pos"] - 1, f["len"], f["repeat"]
        if ln is None:
            continue
        if f["sub"]:
            items = []
            for i in range(rep):
                base = start + i * ln
                items.append({s["name"]: dec(line[base + s["pos"] - 1: base + s["pos"] - 1 + s["len"]])
                              for s in f["sub"]})
            rec[f["name"]] = items
        elif rep > 1:
            rec[f["name"]] = [dec(line[start + i * ln: start + (i + 1) * ln]) for i in range(rep)]
        else:
            rec[f["name"]] = dec(line[start: start + ln])
    return rec
