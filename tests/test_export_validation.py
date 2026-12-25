from scripts.export_validation import market, collect
import pytest
import csv
import json


def sample():
    horses = [dict(race_id="202612010101", horse_number=str(n), horse_id=str(n),
                   race_date="2026-12-01", model_run_id="m", prediction_rank=n,
                   raw_top3_probability=".6", calibration_class_weight_probability=".3")
              for n in (1, 2)]
    trial = dict(odds_fetched_at="2026-12-01T01:00:00Z", decision_at="2026-12-01T01:01:00Z",
                 post_time="2026-12-01T11:00:00+09:00")
    odds = [(k, n, 3/n, 4, trial["odds_fetched_at"]) for n in (1,2) for k in ("win","place")]
    return horses, trial, odds


def test_market_keeps_all_quotes_and_ranks():
    horses, trial, odds = sample()
    rows = market(horses, trial, odds)
    assert [row[7] for row in rows] == [2,1]
    assert rows[1][4:7] == [1.5,1.5,4]
    for invalid in [odds[:-1],odds+odds[:1],odds[:-1]+[("place",2,1.,2.,None)],
                    odds[:-1]+[("place",2,1.,2.,"2026-12-01T01:00:10Z")]]:
        with pytest.raises(ValueError):
            market(horses,trial,invalid)
    with pytest.raises(ValueError):
        market(horses,dict(trial,decision_at=trial["post_time"]),odds)


def test_collect_full_settlement_and_missing_payout(tmp_path):
    day = "2026-12-01"
    root = tmp_path/"comparison"
    root.mkdir()
    pub = tmp_path/"predictions"
    pub.mkdir()
    (tmp_path/"daily_report.json").write_text(json.dumps(dict(tasks=dict(
        comparison=dict(status="ok",race_date=day),prediction=dict(status="already_published")))))
    (root/"comparison.csv").write_text("race_id,horse_number,finish_position,result_status\n1,1,1,finished\n1,2,,scratched\n")
    (root/"report.json").write_text(json.dumps(dict(summary=dict(
        official_payouts={"1":{"win:1":300}}, official_refunds={"1":{"horse_numbers":[2]}}))))
    (pub/f"{day}_bets_results.csv").write_text("race_id,selection\n")
    assert collect(tmp_path,tmp_path)["results"] == [
        ["1",1,1,"finished",300,None,False],["1",2,None,"scratched",100,100,True]]


def test_export_from_daily_database(tmp_path):
    import duckdb
    horses, trial, odds = sample()
    race = horses[0]["race_id"]
    root = tmp_path/"prediction"
    folder = root/"races"/race/"fetch"
    folder.mkdir(parents=True)
    (tmp_path/"daily_report.json").write_text(json.dumps(dict(tasks=dict(
        prediction=dict(status="ok",race_date=horses[0]["race_date"])))))
    for name, rows in [("predictions", horses), ("win_trial",[dict(trial,race_id=race,variant="top3")])]:
        with (root/(name+".csv")).open("w", newline="") as f:
            writer = csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    with duckdb.connect(str(folder/"smoke.duckdb")) as db:
        db.execute("create table race_odds (race_id varchar, bet_type varchar, selection_1 int, odds_min double, odds_max double, fetched_at varchar)")
        db.executemany("insert into race_odds values (?,?,?,?,?,?)",[(race,*row) for row in odds])
    assert collect(tmp_path,tmp_path)["market"] == market(horses,trial,odds)
