# 検証対象：公開履歴の日本時間表示、再実行単位の結果・件数対応、秘密情報の非公開を確認する。
# APIやartifactの取得失敗を空履歴・ゼロ件と誤解せず、不明として扱うことを検証する。
#
from importlib import import_module as _import_module
from datetime import datetime, timezone
from io import BytesIO
import json
from zipfile import ZipFile
from urllib.request import HTTPRedirectHandler

import pytest

build_status = _import_module('src.60_publication.job_status').build_status
fetch_runs = _import_module('src.60_publication.job_status').fetch_runs
render_status = _import_module('src.60_publication.job_status').render_status
result_label = _import_module('src.60_publication.job_status').result_label
module = _import_module('src.60_publication.job_status')


# 実行ID・試行回数・公開用属性は出力し、認証トークンはHTMLにもJSにも含めない。
def test_public_page_includes_script_and_run_attempt_without_token(tmp_path, monkeypatch):
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("DEFAULT_BRANCH", 'main"<branch>')
    monkeypatch.setenv("GH_TOKEN", "DO_NOT_PUBLISH_TOKEN")
    build_status(tmp_path, [{"id": 42, "run_attempt": 2, "status": "in_progress",
                            "run_started_at": "2026-09-30T18:00:00Z"}], datetime.now(timezone.utc))
    page = (tmp_path / "job-status.html").read_text(encoding="utf-8")
    script = (tmp_path / "job-status.js").read_text(encoding="utf-8")
    assert 'data-run-id="42" data-attempt="2"' in page
    assert 'data-repository="owner/repo"' in page
    assert 'data-branch="main&quot;&lt;branch&gt;"' in page
    assert 'src="job-status.js"' in page
    assert "DO_NOT_PUBLISH_TOKEN" not in page + script


# 予想ジョブの成功だけで配信を含む全体を成功と表示せず、配信中の状態を示す。
@pytest.mark.parametrize("result,label", [("success", "成功"), ("failure", "失敗"),
                                         ("skipped", "スキップ")])
def test_current_prediction_result_does_not_claim_final_success(result, label):
    runs = [{"id": 42, "run_attempt": 2, "status": "in_progress", "conclusion": None,
             "run_started_at": "2026-09-20T18:00:00Z"},
            {"id": 41, "run_attempt": 1, "status": "completed", "conclusion": "failure",
             "run_started_at": "2026-09-19T18:00:00Z"}]
    module.annotate_current_run(runs, "42", "2", result)
    page = render_status(runs, datetime.now(timezone.utc))
    assert f"<td>{label}</td><td>配信中（最終結果未確定）</td>" in page
    assert "<td>—</td><td>失敗</td>" in page
    assert "prediction_result" not in runs[1]


# run_idが同じでも試行回数が違う履歴には、今回の予想結果を上書きしない。
def test_current_result_does_not_overwrite_previous_attempt():
    runs = [{"id": 42, "run_attempt": 1, "status": "completed", "conclusion": "failure"}]
    module.annotate_current_run(runs, "42", "2", "success")
    assert "prediction_result" not in runs[0]
    with pytest.raises(ValueError):
        module.annotate_current_run(runs, "42", "1", "unknown")


# 実行中・完了・失敗などのAPI状態を、定義した日本語ラベルへ対応付ける。
@pytest.mark.parametrize("status,conclusion,label", [
    ("completed", "success", "成功"), ("completed", "failure", "失敗"),
    ("completed", "timed_out", "失敗"), ("completed", "cancelled", "中止"),
    ("in_progress", None, "実行中"), ("queued", None, "待機中"),
])
def test_result(status, conclusion, label):
    assert result_label({"status": status, "conclusion": conclusion}) == label


# 保存版の状況と更新日時を日本時間で示し、秘密情報・例外詳細や重複リンクを公開しない。
def test_snapshot_has_jst_and_no_error_details(tmp_path):
    now = datetime(2026, 9, 20, 18, tzinfo=timezone.utc)
    runs = [{"run_started_at": "2026-09-20T18:00:00Z", "event": "schedule",
             "status": "completed", "conclusion": "failure", "run_attempt": 2,
             "error": "SECRET ERROR", "display_title": "<script>unsafe</script>"}]
    (tmp_path / "index.html").write_text("<main>INDEX</main>", encoding="utf-8")
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    old = predictions / "2026-09-21.html"
    old.write_text("<main>OLD PREDICTION</main>", encoding="utf-8")
    for _ in range(2):
        build_status(tmp_path, runs, now)
    page = (tmp_path / "job-status.html").read_text(encoding="utf-8")
    assert "2026-09-21 03:00:00" in page
    assert "失敗" in page
    assert "更新日時：" not in page
    index = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert index.count('id="job-status-updated"') == 1
    assert "更新日時：2026-09-21 03:00:00（日本時間）" in index
    assert "実行方法" not in page and "試行回数" not in page
    assert "予想レース数" in page and "レース結果照合数" in page
    assert "SECRET" not in page and "<script>" not in page
    assert (tmp_path / "index.html").read_text(encoding="utf-8").count('href="job-status.html"') == 1
    assert 'href="../job-status.html"' in old.read_text(encoding="utf-8")
    assert "OLD PREDICTION" in old.read_text(encoding="utf-8")
    assert "実行記録はありません" in render_status([], now)


# API取得失敗を履歴ゼロ件として成功させず、失敗として呼出元へ伝える。
def test_api_failure_does_not_become_empty_history(monkeypatch):
    # 対象の失敗経路へ進ませるため、呼び出されたら意図的に例外を発生させる。
    def fail(*args, **kwargs):
        raise OSError("API unavailable")
    monkeypatch.setattr("src.60_publication.job_status.urlopen", fail)
    with pytest.raises(OSError):
        fetch_runs("owner/repo", "main", "token")


# 最新7件だけを表示し、未取得件数の記号と確認済みゼロ件を区別する。
def test_status_only_displays_seven_runs_and_preserves_unknown_counts():
    runs = [{"run_started_at": f"2026-09-{day:02d}T18:00:00Z", "status": "completed",
             "conclusion": "success", "predicted_races": 12, "compared_races": 10}
            for day in range(24, 14, -1)]
    runs[0]["predicted_races"] = None
    runs[0]["compared_races"] = 0
    page = render_status(runs, datetime.now(timezone.utc))
    assert page.count("<tr>") == 8  # header plus seven runs
    assert "<td>—</td><td>0</td>" in page
    assert "<td>12</td><td>10</td>" in page
    assert "2026-09-18 03:00:00" not in page
    assert "最新7件" in page


# 検出件数や出走馬数ではなく、実際に完了した予想・照合のレース件数を集計する。
def test_counts_use_completed_predictions_and_comparisons(tmp_path):
    (tmp_path / "prediction").mkdir()
    (tmp_path / "comparison").mkdir()
    (tmp_path / "prediction/date_report.json").write_text(json.dumps({
        "race_ids": ["r1", "r2", "r3"],
        "races": [{"prediction": "ok", "status": "ok"},
                  {"prediction": "ok", "status": "incomplete"},
                  {"prediction": "error", "status": "error"}],
    }), encoding="utf-8")
    (tmp_path / "comparison/report.json").write_text(json.dumps({
        "summary": {"requested_races": 12, "compared_races": 10, "failed_races": 2},
    }), encoding="utf-8")
    assert module.collect_counts(tmp_path) == {"predicted_races": 2, "compared_races": 10}


# 元レポートがない場合など、件数を判断できない状態をゼロとみなさない。
@pytest.mark.parametrize("report,expected", [
    (None, {"predicted_races": None, "compared_races": None}),
    ({"status": "ok", "tasks": {"prediction": {"status": "no_races"}}},
     {"predicted_races": 0, "compared_races": 0}),
    ({"status": "error", "tasks": {"prediction": {"status": "error"},
                                    "comparison": {"status": "no_races"}}},
     {"predicted_races": None, "compared_races": 0}),
    ({"status": "running", "tasks": {}}, {"predicted_races": None, "compared_races": None}),
])
def test_unavailable_counts_are_not_assumed_zero(tmp_path, report, expected):
    if report is not None:
        (tmp_path / "daily_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert module.collect_counts(tmp_path) == expected


# 今回の試行のartifactを選び、リダイレクト先へ認証ヘッダーを引き継がず件数だけ取り出す。
def test_artifact_counts_use_current_attempt_and_expose_only_counts(monkeypatch):
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr("race_counts.json", json.dumps({
            "predicted_races": 12, "compared_races": 10, "error": "SECRET",
        }))
    calls = []
    # 外部取得を代替し、テストで指定した公式結果または取得失敗を返す。
    def fetch(request, **kwargs):
        calls.append(request)
        if request.full_url.endswith("/50/zip"):
            return BytesIO(buffer.getvalue())
        assert "name=daily-racing-counts-42-2" in request.full_url
        return BytesIO(json.dumps({"artifacts": [{
            "name": "daily-racing-counts-42-2", "id": 50, "expired": False,
        }]}).encode())
    monkeypatch.setattr(module, "urlopen", fetch)
    assert module.fetch_counts("owner/repo", {"id": 42, "run_attempt": 2}, "token") == {
        "predicted_races": 12, "compared_races": 10,
    }
    request = calls[-1]
    assert request.get_header("Authorization") == "Bearer token"
    redirected = HTTPRedirectHandler().redirect_request(request, None, 302, "Found", {}, "https://storage.example/file")
    assert redirected.get_header("Authorization") is None


# 欠落・期限切れ・別試行のartifactから件数を流用せず、不明のまま返す。
@pytest.mark.parametrize("artifacts", [[], [
    {"name": "daily-racing-counts-42-1", "id": 50, "expired": False},
], [{"name": "daily-racing-counts-42-2", "id": 50, "expired": True}]])
def test_missing_expired_or_previous_attempt_counts_are_unknown(monkeypatch, artifacts):
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: BytesIO(json.dumps({"artifacts": artifacts}).encode()))
    assert module.fetch_counts("owner/repo", {"id": 42, "run_attempt": 2}, "token") == {}


# 対象の最新7実行だけで件数を取得し、一件のartifact不足で履歴全体を失わない。
def test_fetch_limits_counts_to_seven_eligible_runs_and_survives_missing_artifacts(monkeypatch):
    runs = [{"id": n, "event": "push" if n == 10 else "schedule"} for n in range(10, 0, -1)]
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: BytesIO(json.dumps({"workflow_runs": runs}).encode()))
    calls = []
    # artifactからの件数取得を代替し、不明と確認済み件数を切り替える。
    def counts(repo, run, token):
        calls.append(run["id"])
        if run["id"] == 9:
            raise OSError("unavailable")
        return {"predicted_races": 12, "compared_races": 0}
    monkeypatch.setattr(module, "fetch_counts", counts)
    result = fetch_runs("owner/repo", "main", "token")
    assert calls == [9, 8, 7, 6, 5, 4, 3]
    assert "predicted_races" not in result[0]
    assert result[1]["predicted_races"] == 12

@pytest.mark.parametrize("comparison,hidden", [
    ("already_published", True), ("no_races", True), ("ok", False), ("error", False),
])
def test_skip_only_when_no_new_work(tmp_path, comparison, hidden):
    report = {"status": "ok", "tasks": {"prediction": {"status": "already_published"},
                                        "comparison": {"status": comparison}}}
    (tmp_path / "daily_report.json").write_text(json.dumps(report), encoding="utf-8")
    assert module.collect_counts(tmp_path).get("already_published", False) is hidden


def test_skipped_runs_do_not_displace_history(monkeypatch):
    runs = [dict(id=n, event="schedule", run_attempt=2, status="completed", conclusion="success",
                 run_started_at="2026-12-29T00:00:00Z") for n in range(10, 0, -1)]
    runs[0].update(status="in_progress", conclusion=None)
    runs[2]["conclusion"] = "failure"
    monkeypatch.setenv("GITHUB_RUN_ID", "10")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("PREDICTION_RESULT", "success")
    monkeypatch.setattr(module, "urlopen", lambda *a, **kw: BytesIO(json.dumps({"workflow_runs": runs}).encode()))
    monkeypatch.setattr(module, "fetch_counts", lambda repo, run, token: {"already_published": run["id"] >= 8})
    page = render_status(fetch_runs("owner/repo", "main", "token"), datetime.now(timezone.utc), "owner/repo")
    assert 'data-omitted="10:2,9:2"' in page
    assert page.count("data-run-id=") == 7
    assert 'data-run-id="8"' in page and 'data-run-id="2"' in page
