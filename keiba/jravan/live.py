"""JRA-VAN の速報オッズ（JVRTOpen）で、当日の最新オッズを取る。

netkeiba の最新オッズは1日5回までで、そのあとは20〜45分前の値になる。JRA-VAN の速報オッズは回数の制限が無く、
発表時刻つきで返る（JRA-VAN Data Lab. の契約の範囲で使う）。
JV-Link は32ビット専用なので、32ビット版 PowerShell で scripts/windows/jvlink_dump.ps1 を動かして受け取る。
"""
from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path

from ..config import load_config, resolve_path
from .importer import iter_records, odds_rows
from .spec import parse_record

log = logging.getLogger(__name__)

PS32 = Path(r"C:\Windows\SysWOW64\WindowsPowerShell\v1.0\powershell.exe")
# netkeiba のオッズ種別 → JRA-VAN 速報オッズのデータ種別
SPEC_OF = {1: "0B31", 2: "0B31", 4: "0B32", 5: "0B33", 7: "0B35"}
BET_OF = {1: "単勝", 2: "複勝", 4: "馬連", 5: "ワイド", 7: "三連複"}
_layouts: dict | None = None


def available() -> bool:
    return PS32.exists()


def race_key(race_id: str, date: str) -> str:
    """netkeiba の race_id（年・場・回・日・R）と日付 → JRA-VAN のレースキー（年月日・場・回・日・R）。"""
    return date.replace("-", "") + race_id[4:]


def _lay(cfg: dict) -> dict:
    global _layouts
    if _layouts is None:
        from .download import layouts
        _layouts = layouts(cfg)
    return _layouts


def fetch(race_id: str, date: str, types, cfg: dict | None = None, timeout: int = 60) -> list[dict]:
    """速報オッズの行（netkeiba の fetch_odds と同じ形）。取れなければ空のリスト。"""
    cfg = cfg or load_config()
    specs = sorted({SPEC_OF[t] for t in types if t in SPEC_OF})
    want = {BET_OF[t] for t in types if t in BET_OF}
    script = resolve_path(cfg, "scripts/windows/jvlink_dump.ps1")
    sid = (cfg.get("jravan", {}) or {}).get("sid", "UNKNOWN")
    out: list[dict] = []
    with tempfile.TemporaryDirectory() as td:
        for spec in specs:
            f = Path(td) / f"{spec}.txt"
            try:
                r = subprocess.run([str(PS32), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script),
                                    "-DataSpec", spec, "-FromTime", race_key(race_id, date), "-Realtime", "1",
                                    "-OutFile", str(f), "-Sid", sid],
                                   capture_output=True, timeout=timeout, text=True, encoding="cp932", errors="replace")
            except (subprocess.TimeoutExpired, OSError) as e:
                log.warning("JRA-VAN の速報オッズを取れませんでした %s %s: %s", race_id, spec, e)
                continue
            if r.returncode != 0 or not f.exists():
                log.info("JRA-VAN 速報オッズなし %s %s: %s", race_id, spec, (r.stdout or "").strip()[-80:])
                continue
            for line in iter_records(f):
                rec_id = line[:2].decode("ascii", errors="replace")
                lay = _lay(cfg).get(rec_id)
                if lay is None:
                    continue
                rows = odds_rows(rec_id, parse_record(line, lay))
                out.extend(x for x in rows if x["bet_type"] in want and x["race_id"] == race_id)
    return out
