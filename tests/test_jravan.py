from keiba.jravan.importer import (_combo, class_name_of, entry_rows, margin_text, odds_rows, payout_rows,
                                  race_id_of, race_row)
from keiba.jravan.spec import parse_record

KEY = {"開催年": "2026", "開催月日": "0905", "競馬場コード": "01", "開催回[第N回]": "02",
       "開催日目[N日目]": "05", "レース番号": "01"}


def test_parse_record_with_repeat_groups():
    layout = {"fields": [
        {"name": "ID", "pos": 1, "len": 2, "repeat": 1, "sub": []},
        {"name": "名前", "pos": 3, "len": 4, "repeat": 1, "sub": []},
        {"name": "値", "pos": 7, "len": 2, "repeat": 2, "sub": []},
        {"name": "組", "pos": 11, "len": 3, "repeat": 2, "sub": [
            {"name": "a", "pos": 1, "len": 1}, {"name": "b", "pos": 2, "len": 2}]},
    ]}
    line = "RA".encode() + "馬".encode("cp932") + b"  " + b"0102" + b"x10y20"
    r = parse_record(line, layout)
    assert r == {"ID": "RA", "名前": "馬", "値": ["01", "02"], "組": [{"a": "x", "b": "10"}, {"a": "y", "b": "20"}]}


def test_codes():
    assert race_id_of(KEY) == "202601020501"  # netkeiba と同じ
    assert margin_text("K  ") == "クビ"
    assert margin_text("_34") == "3/4"
    assert margin_text("112") == "1.1/2"
    assert margin_text("2__") == "2"
    assert margin_text("T__") == "大"
    assert margin_text("   ") is None
    assert class_name_of("703") == "未勝利"
    assert class_name_of("005") == "1勝クラス"
    assert class_name_of("016") == "3勝クラス"
    assert class_name_of("999") == "オープン"
    assert _combo("0911", 2, ordered=False) == "9-11"
    assert _combo("110905", 2, ordered=True) == "11-9-5"
    assert _combo("78", 1, ordered=False) == "7-8"
    assert _combo("0000", 2, ordered=False) is None


def _ra(**over):
    r = dict(KEY, データ区分="7", 競走名本題="", 競走種別コード="11", 競走条件コード最若年条件="703",
             グレードコード="", トラックコード="24", 距離="1700", 天候コード="1", 芝馬場状態コード="0",
             ダート馬場状態コード="3", 発走時刻="0950", 出走頭数="12", 登録頭数="12", 前3ハロン="295",
             後3ハロン="384", ラップタイム=["070", "106", "000"], コーナー通過順位=[
                 {"コーナー": "1", "周回数": "1", "各通過順位": "(2,*9)-5"}, {"コーナー": "", "周回数": "", "各通過順位": ""}])
    r.update(over)
    return r


def test_race_row():
    row = race_row(_ra())
    assert row["race_id"] == "202601020501" and row["date"] == "2026-09-05"
    assert (row["surface"], row["direction"], row["track_condition"]) == ("ダート", "右", "重")
    assert row["race_name"] == "2歳未勝利" and row["class_code"] == "未勝利"
    assert row["start_time"] == "09:50" and row["pace_front3f"] == 29.5
    assert row["lap_times"] == "7.0 - 10.6"
    g = race_row(_ra(グレードコード="A", 競走名本題="ジャパンカップ", 競走条件コード最若年条件="999"))
    assert g["grade"] == "G1" and g["class_code"] == "G1"
    assert race_row(_ra(データ区分="9")) is None  # レース中止


def _se(**over):
    r = dict(KEY, データ区分="7", 馬番="03", 枠番="2", 血統登録番号="2024103127", 馬名="テスト", 性別コード="2",
             馬齢="02", 負担重量="550", 騎手コード="01206", 騎手名略称="騎手", 調教師コード="01026",
             調教師名略称="調教師", 東西所属コード="2", 馬体重="498", 増減符号="-", 増減差="004",
             異常区分コード="0", 確定着順="02", 走破タイム="1485", 着差コード="_12", 単勝オッズ="0362",
             単勝人気順="04", 獲得本賞金="00024000", 獲得付加賞金="00000000", 後3ハロンタイム="391")
    r.update({f"{k}コーナーでの順位": v for k, v in ((1, "12"), (2, "12"), (3, "11"), (4, "10"))})
    r.update(over)
    return r


def test_entry_rows():
    e, h, j, t = entry_rows(_se())
    assert e["time_sec"] == 108.5 and e["odds_win"] == 36.2 and e["popularity"] == 4
    assert e["weight_diff"] == -4 and e["weight_carried"] == 55.0 and e["sex"] == "牝"
    assert e["passing"] == "12-12-11-10" and e["last3f"] == 39.1 and e["prize"] == 240.0
    assert e["finish_pos"] == 2 and e["margin"] == "1/2"
    assert t["affiliation"] == "栗東"
    e, *_ = entry_rows(_se(異常区分コード="1", 確定着順="00", 馬体重="000", 単勝人気順="00"))
    assert e["finish_status"] == "取消" and e["finish_pos"] is None
    assert e["horse_weight"] is None and e["popularity"] is None


def test_payouts_and_odds():
    hr = dict(KEY, データ区分="2", 単勝払戻=[{"馬番": "11", "払戻金": "000001120", "人気順": "02"},
                                         {"馬番": "", "払戻金": "", "人気順": ""}],
              馬単払戻=[{"組番": "1109", "払戻金": "000001360", "人気順": "006"}])
    rows = payout_rows(hr)
    assert {(r["bet_type"], r["combination"], r["payout"]) for r in rows} == {("単勝", "11", 1120), ("馬単", "11-9", 1360)}
    o1 = dict(KEY, データ区分="5", 発表月日時分="00000000",
              単勝オッズ=[{"馬番": "01", "オッズ": "0362", "人気順": "04"}, {"馬番": "02", "オッズ": "****", "人気順": ""}],
              複勝オッズ=[{"馬番": "01", "最低オッズ": "0025", "最高オッズ": "0150", "人気順": "06"}])
    rows = odds_rows("O1", o1)
    assert {(r["bet_type"], r["combination"], r["odds"], r["odds_max"], r["status"]) for r in rows} == {
        ("単勝", "1", 36.2, None, "result"), ("複勝", "1", 2.5, 15.0, "result")}
