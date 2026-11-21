"""JV-Link でダウンロード → ファイル → DB に取り込み。

JV-Link は32ビット専用なので、32ビット版 PowerShell で scripts/windows/jvlink_dump.ps1 を動かし、
受け取ったレコードを data/jravan/raw/ に書き出してから、こちら（64ビットの Python）で取り込む。

- 初回（セットアップ）：python -m keiba jravan --setup --from 2021-01-01
- 2回目以降（差分）  ：python -m keiba jravan
  データ種別ごとに「前回どこまで受け取ったか」を scrape_progress（kind='jvlink'）に覚えておく。
"""
from __future__ import annotations

import datetime as dt
import logging
import subprocess
from pathlib import Path

from .. import db
from ..config import load_config, resolve_path
from .importer import Importer, iter_records
from .spec import load_layouts

log = logging.getLogger(__name__)

PS32 = Path(r"C:\Windows\SysWOW64\WindowsPowerShell\v1.0\powershell.exe")
# 使うデータ種別：レース（成績・払戻・確定オッズ）、マスタ（馬・騎手・調教師）、坂路・ウッド調教
DEFAULT_SPECS = ("RACE", "DIFN", "SLOP", "WOOD")


def _root(cfg) -> Path:
    return resolve_path(cfg, ".")


def layouts(cfg) -> dict:
    xlsx = resolve_path(cfg, "data/jravan_docs/JV-Data4901.xlsx")
    if not xlsx.exists():
        raise FileNotFoundError(f"JV-Data 仕様書がありません: {xlsx}（JRA-VAN SDK の JV-Data4901.xlsx を置いてください）")
    return load_layouts(xlsx, resolve_path(cfg, "data/jravan/layouts.json"))


def last_timestamp(engine, spec: str) -> str | None:
    rows = db.read_sql(engine, "SELECT message FROM scrape_progress WHERE kind='jvlink' AND key=:k", {"k": spec})
    return rows["message"].iloc[0] if len(rows) and rows["message"].iloc[0] else None


def dump(cfg, spec: str, fromtime: str, option: int, out: Path, progress=print) -> str | None:
    """32ビット PowerShell で JV-Link を動かしてファイルに書き出す。返り値は最後のファイルのタイムスタンプ。"""
    script = _root(cfg) / "scripts" / "windows" / "jvlink_dump.ps1"
    args = [str(PS32), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-DataSpec", spec,
            "-FromTime", fromtime, "-Option", str(option), "-OutFile", str(out),
            "-Keep", ",".join(sorted(Importer.WANTED))]
    last = None
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="cp932", errors="replace") as p:
        for line in p.stdout:
            line = line.strip()
            if not line:
                continue
            progress(f"[{spec}] {line}")
            if line.startswith("ERROR"):
                raise RuntimeError(f"JV-Link のエラー（{spec}）: {line}")
            if line.startswith(("OPEN", "DONE")) and "last=" in line:
                last = line.split("last=")[-1].strip() or last
        p.wait()
        if p.returncode not in (0, None):
            raise RuntimeError(f"JV-Link の実行に失敗しました（{spec}、終了コード {p.returncode}）")
    return last


def run(specs=DEFAULT_SPECS, setup: bool = False, since: str | None = None, cfg: dict | None = None,
        progress=print, until: str | None = None) -> dict:
    """until を指定すると since〜until の範囲だけ取る（過去分の追加用。続きの位置は更新しない）。"""
    cfg = cfg or load_config()
    eng = db.get_engine(cfg)
    lay = layouts(cfg)
    raw = resolve_path(cfg, "data/jravan/raw")
    raw.mkdir(parents=True, exist_ok=True)
    result = {}
    for spec in specs:
        prev = last_timestamp(eng, spec)
        if setup:
            # 分割セットアップ（前年以前の過去分）。初回だけ JRA-VAN の「取得元」ダイアログが出るので、
            # 画面のある自分のターミナルで実行し「スタートキットを持っていない」を選ぶ
            start = dt.date.fromisoformat(since) if since else dt.date.today().replace(year=dt.date.today().year - 5)
            fromtime, option = start.strftime("%Y%m%d") + "000000", 4
        elif since or prev is None:
            # 通常データ（サーバーにあるのはおおむね今年の分）を指定日から
            start = dt.date.fromisoformat(since) if since else dt.date.today().replace(month=1, day=1)
            fromtime, option = start.strftime("%Y%m%d") + "000000", 1
        else:
            fromtime, option = prev, 1  # 前回の続きから（差分）
        if until:
            fromtime += "-" + dt.date.fromisoformat(until).strftime("%Y%m%d") + "000000"
        out = raw / f"{spec}_{dt.datetime.now():%Y%m%d%H%M%S}.txt"
        progress(f"[{spec}] 取得開始（{'セットアップ' if option == 4 else '差分'}、{fromtime} から）")
        last = dump(cfg, spec, fromtime, option, out, progress)
        since_combo = cfg.get("jravan", {}).get("combo_odds_since", "2019-01-01")
        stats = Importer(eng, lay, combo_odds_since=since_combo).run(iter_records(out)) if out.exists() else {}
        if last and not until:
            with eng.begin() as c:
                db.mark_done(c, "jvlink", spec, message=last)
        progress(f"[{spec}] 取り込み完了: " + ", ".join(f"{k} {v}" for k, v in sorted(dict(stats).items())
                                                         if not k.startswith("skip_")))
        result[spec] = dict(stats)
    return result


def import_file(path: Path, cfg: dict | None = None) -> dict:
    """書き出し済みのファイルを取り込み直す（通信しない）。"""
    cfg = cfg or load_config()
    return dict(Importer(db.get_engine(cfg), layouts(cfg)).run(iter_records(path)))
