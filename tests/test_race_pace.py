from importlib import import_module

import numpy as np
import pandas as pd

pace = import_module("src.40_ai_modeling.feature_engineering.generators.race_pace")


def test_pace_uses_prior_results_and_preserves_unknown_running_style():
    history = pd.DataFrame(
        [
            ("r1", "a", "2026-10-01", 2, 1),
            ("r1", "b", "2026-10-01", 1, 2),
            ("r2", "a", "2026-10-02", 1, 3),
            ("r2", "b", "2026-10-02", 2, 1),
            ("r2", "c", "2026-10-02", 3, 2),
        ],
        columns=["race_id", "horse_id", "race_date", "finish_position", "passing_position_1"],
    )
    targets = history.loc[history.race_id.eq("r2"), ["race_id", "horse_id", "race_date"]].iloc[::-1]
    generator = pace.RacePaceGenerator()
    features = generator.transform(targets, history, pace.FeatureContext(generator.name, generator.version))
    generator.validate_output(targets, features)
    result = features.set_index("horse_id")
    assert result.pace_recent_early_position.loc["a"] == 0
    assert result.pace_recent_early_position.loc["b"] == 1
    assert np.isnan(result.pace_recent_early_position.loc["c"])
    assert result.pace_recent_observations.loc["c"] == 0
    assert result.pace_expected_leaders.eq(1).all()
    assert result.pace_style_coverage.eq(2 / 3).all()
    assert result.pace_lead_pressure.loc["a"] == 0
    assert np.isnan(result.pace_lead_pressure.loc["c"])


def test_pace_pressure_increases_when_another_front_runner_is_entered():
    history = pd.DataFrame(
        [
            ("r1", "a", "2026-10-01", 1, 1),
            ("r1", "b", "2026-10-01", 2, 2),
            ("r2", "c", "2026-10-01", 2, 1),
            ("r2", "d", "2026-10-01", 1, 2),
        ],
        columns=["race_id", "horse_id", "race_date", "finish_position", "passing_position_1"],
    )
    targets = pd.DataFrame(
        [
            ("r3", "a", "2026-10-02"),
            ("r3", "c", "2026-10-02"),
            ("r4", "a", "2026-10-03"),
            ("r4", "b", "2026-10-03"),
        ],
        columns=["race_id", "horse_id", "race_date"],
    )
    generator = pace.RacePaceGenerator()
    result = generator.transform(targets, history, pace.FeatureContext(generator.name, generator.version))
    pressure = result.loc[result.horse_id.eq("a"), "pace_lead_pressure"]
    assert pressure.tolist() == [1.0, 0.0]
