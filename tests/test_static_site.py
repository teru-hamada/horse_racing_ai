# 検証対象：予想HTMLのエスケープ、日別一覧、買い目上位表示、結果比較の表示を確認する。
# 画面掲載分の100円単位精算、返還と的中の区別、再起動後の既存ファイル検出を検証する。
#
from __future__ import annotations

import pandas as pd
from importlib import import_module

from src.public_api import (
    build_prediction_site,
    latest_prediction_file,
    prediction_date_status,
)


# レース名などのHTMLをエスケープし、確率表示と日付別一覧リンクを生成する。
def test_static_prediction_site_escapes_content_and_updates_index(tmp_path):
    predictions = pd.DataFrame([
        {
            "race_id": "r1",
            "race_number": 1,
            "race_name": "<script>alert(1)</script>",
            "course_name": "札幌",
            "horse_number": 3,
            "horse_name": "テストホース",
            "jockey_name": "テスト騎手",
            "prediction_rank": 1,
            "top3_probability": 0.75,
            "odds": 4.2,
            "expected_value_index": 3.15,
        }
    ])

    page = build_prediction_site(
        predictions, "2026-08-29", "model-test", tmp_path / "docs"
    )

    html = page.read_text(encoding="utf-8")
    index = (tmp_path / "docs" / "index.html").read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "75.0%" in html
    assert '<details class="race">' in html
    assert (
        "<summary>札幌 1R &lt;script&gt;alert(1)&lt;/script&gt;</summary>"
        in html
    )
    assert "出走馬数" not in html
    assert "model-test" not in html
    assert "r1" not in html
    assert "predictions/2026-08-29.html" in index


# 重賞レースの見出しに専用クラスを付け、対応する表示スタイルを用意する。
def test_graded_race_title_gets_gold_style_class(tmp_path):
    predictions = pd.DataFrame([{
        "race_id": "graded",
        "race_number": 11,
        "race_name": "レパードステークス(G3)",
        "course_name": "新潟",
        "horse_number": 1,
        "horse_name": "テストホース",
        "jockey_name": "テスト騎手",
        "prediction_rank": 1,
        "top3_probability": 0.6,
        "odds": 3.0,
        "expected_value_index": 1.8,
    }])

    page = build_prediction_site(
        predictions, "2026-08-30", "model-test", tmp_path / "docs"
    )
    html = page.read_text(encoding="utf-8")

    assert '<details class="race graded">' in html
    assert ".race.graded>summary{color:var(--gold)}" in html


# 買い目は上位3件だけを表示し、確率と100円当たり期待損益を分かる列で示す。
def test_static_prediction_site_includes_top_three_bets(tmp_path):
    predictions = pd.DataFrame([{
        "race_id": "r1", "race_number": 1, "race_name": "未勝利",
        "course_name": "中山", "horse_number": 1, "horse_name": "馬1",
        "jockey_name": "騎手", "prediction_rank": 1,
        "top3_probability": 0.7, "odds": 2.0, "expected_value_index": 1.4,
        "calibration_class_weight_probability": 0.4,
    }])
    bets = pd.DataFrame([
        {
            "race_id": "r1", "bet_type": "place", "bet_type_label": "複勝", "selection": str(rank),
            "estimated_probability": 0.7 - rank / 10,
            "odds_used": 2.0 + rank, "recovery_rate_percent": 200 - rank * 10,
            "bet_type_reliability": 1.0,
            "recommendation_score": 200 - rank * 10,
            "expected_profit_per_100": 100 - rank * 10,
        }
        for rank in range(1, 5)
    ])

    page = build_prediction_site(
        predictions, "2026-09-19", "model", tmp_path / "docs",
        bet_recommendations=bets,
    )
    html = page.read_text(encoding="utf-8")

    assert "grid-template-columns:minmax(max-content,1fr)" in html
    assert ".race-content>.bets,.race-content>table{width:100%;min-width:0}" in html
    assert ".bets{width:max-content;min-width:100%" in html
    assert "AIおすすめ買い目 上位3つ" in html
    assert "推定的中確率" in html
    assert '<td class="prob">40.0%（重み付け補正）</td>' in html
    assert "<td>60.0%</td>" in html
    assert predictions.loc[0, "top3_probability"] == 0.7
    assert html.count("100円当たり期待損益") == 1
    assert "<td>4</td>" not in html


# 結果比較の進捗・的中頭数・実着順と、取得できなかったレースの理由を表示する。
def test_static_prediction_site_includes_result_comparison(tmp_path):
    predictions = pd.DataFrame([
        {
            "race_id": "race-1",
            "race_number": 1,
            "race_name": "未勝利",
            "course_name": "中京",
            "horse_id": "horse-1",
            "horse_number": 4,
            "horse_name": "テストホース",
            "jockey_name": "テスト騎手",
            "prediction_rank": 1,
            "top3_probability": 0.7,
            "odds": 2.5,
            "expected_value_index": 1.75,
        }
    ])
    comparison = predictions.assign(
        finish_position=2,
        predicted_top3=True,
        actual_top3=True,
        top3_hit=True,
    )
    summary = {
        "requested_races": 2,
        "compared_races": 1,
        "failed_races": 1,
        "top3_hit_count": 1,
        "perfect_top3_races": 0,
        "failures": [{"race_id": "race-2", "message": "結果未確定"}],
    }

    page = build_prediction_site(
        predictions,
        "2026-09-06",
        "model-test",
        tmp_path / "docs",
        comparison=comparison,
        comparison_summary=summary,
    )
    html = page.read_text(encoding="utf-8")

    assert "確定結果との比較" in html
    assert 'data-comparison-status="partial"' in html
    assert "比較完了: 1 / 2 レース" in html
    assert "予測上位3頭の的中: 1 頭" in html
    assert "実着順" in html
    assert '<td>2</td><td class="hit">的中</td>' in html
    assert "race-2 (結果未確定)" in html


# 掲載された3買い目の購入・払戻・回収率を、公式の100円当たり払戻金で計算する。
def test_result_comparison_includes_return_for_displayed_100_yen_bets(tmp_path):
    predictions = pd.DataFrame([
        {
            "race_id": "race-1", "race_number": 1, "race_name": "未勝利",
            "course_name": "中京", "horse_number": horse_number,
            "horse_name": f"馬{horse_number}", "jockey_name": "騎手",
            "prediction_rank": rank, "top3_probability": 0.8 - rank / 10,
            "odds": 2.0, "expected_value_index": 1.4,
        }
        for rank, horse_number in enumerate([5, 4, 6], start=1)
    ])
    finish = {5: 1, 4: 2, 6: 3}
    comparison = predictions.assign(
        finish_position=predictions["horse_number"].map(finish),
        predicted_top3=True,
        actual_top3=True,
        top3_hit=True,
    )
    bets = pd.DataFrame([
        {
            "race_id": "race-1", "bet_type": bet_type,
            "bet_type_label": label, "selection": selection,
            "estimated_probability": 0.5, "odds_used": odds,
            "recovery_rate_percent": score,
            "bet_type_reliability": 1.0, "recommendation_score": score,
            "expected_profit_per_100": score - 100,
        }
        for bet_type, label, selection, odds, score in [
            ("exacta", "馬単", "5-4", 6.0, 160),
            ("place", "複勝", "4", 2.5, 150),
            ("win", "単勝", "4", 4.0, 140),
            ("trifecta", "3連単", "5-4-6", 20.0, 130),
        ]
    ])

    page = build_prediction_site(
        predictions, "2026-09-06", "model-test", tmp_path / "docs",
        comparison=comparison,
        comparison_summary={
            "requested_races": 1,
            "compared_races": 1,
            "official_payouts": {
                "race-1": {
                    "exacta:5-4": 600,
                        "place:4": 250,
                        "win:5": 200,
                }
            },
        },
        bet_recommendations=bets,
    )
    html = page.read_text(encoding="utf-8")

    assert "保存済みおすすめ買い目を購入" in html
    assert "3 点・購入 300円" in html
    assert "的中 2 点・払戻 850円" in html
    assert "回収率 283.3%（JRA公式払戻金）" in html
    assert "<tr><th>的中結果</th><th>券種</th>" in html
    assert "<tr><td>的中</td><td>馬単</td>" in html
    assert "<tr><td>不的中</td><td>単勝</td>" in html
    assert "<td>600円</td>" in html
    assert "<td>0円</td>" in html
    assert "5-4-6" not in html


# 保存済み予想ファイルと公開HTMLから、メモリに依存せず日別の予想・照合状態を復元する。
def test_prediction_date_status_survives_application_restart(tmp_path):
    predictions_dir = tmp_path / "data" / "predictions"
    site_dir = tmp_path / "docs"

    assert prediction_date_status(
        "2026-09-06", predictions_dir, site_dir
    ) == (False, None)

    run_dir = predictions_dir / "date_pred_test"
    run_dir.mkdir(parents=True)
    (run_dir / "predictions_2026-09-06.parquet").write_bytes(b"saved")
    assert latest_prediction_file("2026-09-06", predictions_dir) == (
        run_dir / "predictions_2026-09-06.parquet"
    )
    assert prediction_date_status(
        "2026-09-06", predictions_dir, site_dir
    ) == (True, None)

    comparison_dir = site_dir / "predictions"
    comparison_dir.mkdir(parents=True)
    (comparison_dir / "2026-09-06.html").write_text(
        '<section data-comparison-status="completed"></section>',
        encoding="utf-8",
    )
    assert prediction_date_status(
        "2026-09-06", predictions_dir, site_dir
    ) == (True, "completed")
    (comparison_dir / "2026-09-06.html").write_text(
        '<section data-comparison-status="partial"></section>',
        encoding="utf-8",
    )
    assert prediction_date_status(
        "2026-09-06", predictions_dir, site_dir
    ) == (True, "partial")
    (comparison_dir / "2026-09-06.html").write_text(
        '<section data-comparison-status="none"></section>',
        encoding="utf-8",
    )
    assert prediction_date_status(
        "2026-09-06", predictions_dir, site_dir
    ) == (True, None)
    assert latest_prediction_file("invalid", predictions_dir) is None


# 返還金を回収額へ含めても的中件数へ加えず、除外状態と返還をページに表示する。
def test_refunds_are_displayed_and_included_in_recovery_without_counting_as_hits(tmp_path):
    predictions = pd.DataFrame([{
        "race_id": "r1", "race_number": 4, "race_name": "新馬", "course_name": "阪神",
        "horse_number": 7, "horse_name": "除外馬", "jockey_name": "騎手",
        "prediction_rank": 1, "top3_probability": .5, "odds": 2., "expected_value_index": 1.,
    }])
    comparison = predictions.assign(finish_position=float('nan'), result_status="excluded",
                                    predicted_top3=True, actual_top3=False, top3_hit=False)
    bets = pd.DataFrame([{
        "race_id": "r1", "bet_type": "win", "selection": selection,
        "bet_type_label": "単勝", "estimated_probability": .5, "odds_used": 2.,
        "recovery_rate_percent": 100., "bet_type_reliability": 1.,
        "recommendation_score": 100., "expected_profit_per_100": 0.,
    } for selection in ["7", "1", "15"]])
    payouts = {"r1": {"win:1": 300}}
    refunds = {"r1": {"horse_numbers": [7], "same_frame_numbers": [4]}}
    module = import_module('src.60_publication.static_site')
    summary = module._bet_return_summary(bets, payouts, refunds)
    assert summary["settled_bets"] == 3
    assert summary["hit_bets"] == 1
    assert summary["payout"] == 400
    assert summary["purchase"] == 300
    page = build_prediction_site(predictions, "2026-09-21", "test", tmp_path / "docs",
        comparison=comparison, comparison_summary={"requested_races": 1, "compared_races": 1,
            "official_payouts": payouts, "official_refunds": refunds}, bet_recommendations=bets)
    html = page.read_text(encoding="utf-8")
    assert '<tr><td>返還</td><td>単勝</td>' in html
    assert '<td>100円</td>' in html
    assert '<td>除外</td>' in html
    assert '的中 1 点・払戻 400円' in html
    assert '回収率 133.3%' in html
