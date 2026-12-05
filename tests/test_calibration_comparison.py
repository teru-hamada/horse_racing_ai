"""同一の生出力・オッズで3方式を比較し、公開方式を変えずに保存する。"""
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

cal = import_module('src.40_ai_modeling.common.calibration')


def comparison_input(tmp_path):
    cal.save_calibrations(tmp_path / 'calibration.json', [
        cal.ProbabilityCalibration('m'),
        cal.ProbabilityCalibration('m', 'class_weight', {'pos_weight': 4.}),
        cal.ProbabilityCalibration('m', 'sigmoid', {'slope': 1., 'intercept': -.5}),
    ])
    frame = pd.DataFrame({'race_id': ['r', 'r'], 'race_date': ['2026-10-18'] * 2,
                          'horse_id': ['h1', 'h2'], 'horse_number': [1, 2], 'odds': [3., 4.]})
    return cal.attach_probabilities(frame, [.5, .3], tmp_path, {'model_run_id': 'm'})


def test_display_probability_preserves_primary_predictions(tmp_path):
    frame = comparison_input(tmp_path)
    np.testing.assert_array_equal(frame.top3_probability, [.5, .3])
    np.testing.assert_allclose(frame.calibration_class_weight_probability, [.2, .3 / (4 - 3 * .3)])
    assert frame.calibration_method.eq('none').all()
    assert 'calibration_sigmoid_probability' not in frame


def test_missing_definition_is_not_saved_as_fake_raw_correction(tmp_path):
    frame = pd.DataFrame({'race_id': ['r'], 'odds': [3.]})
    result = cal.attach_probabilities(frame, [.5], tmp_path, {'model_run_id': 'legacy'})
    assert result.calibration_class_weight_status.iloc[0] == 'unavailable'
    assert result.calibration_class_weight_probability.isna().all()


def test_corrupt_comparison_definition_still_stops_prediction(tmp_path):
    cal.save_calibrations(tmp_path / 'calibration.json', [cal.ProbabilityCalibration('other')])
    with pytest.raises(ValueError, match='mismatch'):
        cal.attach_probabilities(pd.DataFrame({'race_id': ['r']}), [.5], tmp_path, {'model_run_id': 'm'})
