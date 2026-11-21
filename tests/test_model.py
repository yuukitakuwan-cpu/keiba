import numpy as np
import pandas as pd

from keiba.model import _prior_rate, adjust_valid_from


def _frame(n_days=10, per_day=2):
    rows = []
    for d in range(n_days):
        for r in range(per_day):
            for h in range(3):
                rows.append({"race_id": f"{d:02d}{r}", "date": pd.Timestamp("2026-07-01") + pd.Timedelta(days=d),
                             "sire_id": None, "jockey_id": f"j{h}", "is_win": int(h == 0),
                             "is_top3": 1, "_obs": 1})
    return pd.DataFrame(rows)


def test_prior_rate_all_keys_missing():
    # 血統を取得していない（sire_id が全部空）ときも落ちずに NaN を返す
    df = _frame()
    r = _prior_rate(df, ["sire_id"], "ss", rates=("top3",))
    assert list(r.columns) == ["ss_runs", "ss_top3"]
    assert r.isna().all().all()
    r = _prior_rate(df, ["jockey_id"], "j")
    assert r["j_win_rate"].notna().all()


def test_adjust_valid_from_short_data():
    df = _frame(n_days=10, per_day=2)  # 20 レース
    # 検証開始日がデータより前 → 古い7割で学習するようにずらす
    vf = adjust_valid_from(df, pd.Timestamp("2026-01-01"), min_train_races=300)
    assert vf == pd.Timestamp("2026-07-08")
    # 検証開始日がデータより後（検証が空）でもずらす
    assert adjust_valid_from(df, pd.Timestamp("2027-01-01"), 300) == pd.Timestamp("2026-07-08")
    # 学習が十分あればそのまま
    vf = pd.Timestamp("2026-07-09")
    assert adjust_valid_from(df, vf, min_train_races=10) == vf
    assert np.isfinite(vf.value)
