from importlib import import_module

import pandas as pd


trial = import_module("src.40_ai_modeling.win_ticket_trial")


def _inputs(tmp_path):
    card = tmp_path / "card.html"
    card.write_text("<div>発走時刻：10時05分</div>", encoding="utf-8")
    horses = pd.DataFrame({
        "race_id": ["r1"] * 3, "race_date": ["2026-12-05"] * 3,
        "horse_number": [1, 2, 3], "top3_probability": [0.6, 0.3, 0.1],
    })
    odds = pd.DataFrame({
        "race_id": ["r1"] * 3, "bet_type": ["win"] * 3, "selection_1": [1, 2, 3],
        "odds_min": [2.0, 4.0, 11.0], "fetched_at": ["2026-12-05T00:58:00Z"] * 3,
        "source_html": [str(card)] * 3,
    })
    ranker = horses[["race_id", "horse_number"]].assign(ranker_win_probability=[0.5, 0.2, 0.3])
    return horses, odds, ranker


def test_select_save_and_settle_separate_tickets(tmp_path):
    horses, odds, ranker = _inputs(tmp_path)
    result = trial.decide(horses, odds, model_id="top3", rank_predictions=ranker,
                          rank_model_id="ranker", decision_at="2026-12-05T10:00:00+09:00")
    assert result.selection.tolist() == ["1", "3"]
    assert result.stake_yen.tolist() == [100, 100]
    path = tmp_path / trial.FILE
    result.to_csv(path, index=False)
    saved = trial.load(path, horses)
    judged, summaries = trial.settle(saved, {
        "official_payouts": {"r1": {"win:3": 950}},
        "official_refunds": {"r1": {"horse_numbers": [1]}},
    })
    assert judged.bet_result.tolist() == ["返還", "的中"]
    assert summaries["top3"]["recovery_rate"] == 100
    assert summaries["ranker"]["recovery_rate"] == 950
    _, pending = trial.settle(saved, {})
    assert pending["ranker"]["recovery_rate"] is None


def test_unavailable_and_skipped_are_distinct(tmp_path):
    horses, odds, _ = _inputs(tmp_path)
    odds.odds_min = [1.5, 2, 3]
    result = trial.decide(horses, odds, model_id="top3", decision_at="2026-12-05T10:00:00+09:00")
    assert result.status.tolist() == ["skipped", "unavailable"]
    late = trial.decide(horses, odds, model_id="top3", decision_at="2026-12-05T10:06:00+09:00")
    assert late.status.eq("unavailable").all()
    missing = trial.decide(horses, odds.iloc[:2], model_id="top3", decision_at="2026-12-05T10:00:00+09:00")
    assert missing.status.eq("unavailable").all()
