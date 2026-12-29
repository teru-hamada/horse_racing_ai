from importlib import import_module

import pandas as pd
import pytest

perf = import_module("src.60_publication.trial_performance")


def sample():
    bets = pd.DataFrame(dict(race_id=["r"]*4, selection=["1","2","3","4"],
                             bet_type=["place","place","place","win"], odds_used=[19.9,20,2,3],
                             stake_yen=[100]*4, payout_yen=[300,100,0,0],
                             bet_result=["的中","返還","不的中","不的中"]))
    horses = pd.DataFrame(dict(race_id=["r"]*4, horse_number=[1,2,3,4], prediction_rank=[6,1,7,2]))
    return perf.freeze(bets, horses)


def test_freeze_rank_price_and_no_refill():
    bets = sample()
    assert bets.trial_a.tolist() == [True, True, False, False]
    assert bets.trial_b.tolist() == [True, False, False, False]
    assert len(bets) == 4


def test_history_rebuild_and_day_panel(tmp_path):
    root = tmp_path / "predictions"
    root.mkdir()
    (root / "2026-01-01_bets_results.csv").write_text("old\n")
    for day, payout in [(3, 0), (1, 0), (2, 500), (4, 0)]:
        bets = sample()
        bets.loc[0, ["payout_yen", "bet_result"]] = [payout, "的中" if payout else "不的中"]
        bets.to_csv(root / f"2026-01-0{day}_bets_results.csv", index=False)
        wins = bets.assign(variant="top3", status="unavailable")
        wins.to_csv(root / f"2026-01-0{day}_win_trial_results.csv", index=False)
    perf.update(tmp_path)
    path = tmp_path / "trial_history.csv"
    original = path.read_bytes()
    perf.update(tmp_path)
    assert original == path.read_bytes()
    df = pd.read_csv(path)
    assert len(df) == 20
    a = df[df.method.eq("trial_a")]
    assert a.total_profit.tolist() == [-100,300,200,100]
    assert a.max_drawdown.tolist() == [100,100,100,200]
    assert a.iloc[-1].total_roi == 112.5
    assert a.iloc[-1].total_refunds == 4 and a.iloc[-1].total_hits == 1
    assert df[df.method.eq("ranker")].total_roi.isna().all()
    assert "2026-01-02まで" in perf.day_panel(tmp_path, "2026-01-03", sample(), False)
    assert "2026-01-03まで" in perf.day_panel(tmp_path, "2026-01-03", sample(), True)
    assert "trial_results.html" in (tmp_path / "index.html").read_text(encoding="utf8")


def test_unconfirmed_and_empty():
    bets = sample()
    wins = bets.assign(variant="ranker", status="skipped")
    bets.loc[0, "bet_result"] = "未確認"
    with pytest.raises(ValueError):
        list(perf.daily("2026-01-01", bets, wins))
    assert all(row["roi"] is None for row in perf.daily("2026-01-01", bets.iloc[:0], wins))


def test_mid_starts_without_backfill(tmp_path):
    root = tmp_path / "predictions"
    root.mkdir()
    bets = sample()
    wins = bets.iloc[:1].assign(variant="top3", status="skipped")
    for day in ("2026-12-01", "2026-12-02"):
        if day.endswith("02"):
            mid = wins.assign(variant=perf.trial_api.MID, status="selected", bet_type="win",
                              stake_yen=100, payout_yen=1500, bet_result="的中")
            wins = pd.concat([wins, mid], ignore_index=True)
        bets.to_csv(root / f"{day}_bets_results.csv", index=False)
        wins.to_csv(root / f"{day}_win_trial_results.csv", index=False)
    perf.update(tmp_path)
    history = pd.read_csv(tmp_path / "trial_history.csv")
    assert history[history.method.eq(perf.trial_api.MID)].total_profit.tolist() == [1400]
    assert "2026-12-02開始" in (tmp_path / "trial_results.html").read_text(encoding="utf8")
    panel = perf.day_panel(tmp_path, day, bets, True, wins)
    assert "対象 1点" in panel and "1500.0%" in panel
