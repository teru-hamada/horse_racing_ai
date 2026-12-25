"""Export only validated, pre-post JRA snapshots. Never write plaintext to the transfer directory."""
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import gzip

import duckdb

PUBLIC_KEY = "357fbeaf1b05bcbb88b98f83096c7264170fc73993d35d7c035122db2113d075"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def stamp(text):
    dt = datetime.fromisoformat(text)
    if dt.utcoffset() is None:
        raise ValueError("missing timezone")
    return dt


def market(predictions, trial, odds):
    decision, post = stamp(trial["decision_at"]), stamp(trial["post_time"])
    fetched = stamp(trial["odds_fetched_at"])
    if not fetched <= decision < post:
        raise ValueError("not pre-post")
    prices = {}
    for kind, number, low, high, when in odds:
        if not when or stamp(when) != fetched or (kind, number) in prices:
            raise ValueError("missing, mixed or duplicated quote")
        high = low if kind == "win" else high
        if low is None or high is None or not 1 <= low <= high or not math.isfinite(high):
            raise ValueError("invalid odds")
        prices[kind, number] = (low, high)
    numbers = {int(p["horse_number"]) for p in predictions}
    if len(numbers) != len(predictions) or set(prices) != {(k,n) for k in ("win","place") for n in numbers}:
        raise ValueError("incomplete field")
    rows = []
    for p in predictions:
        n = int(p["horse_number"])
        win = prices["win", n][0]
        low, high = prices["place", n]
        rank = 1 + sum(prices["win", i][0] < win for i in numbers)
        raw = float(p["raw_top3_probability"])
        calibrated = float(p["calibration_class_weight_probability"])
        if not (0 <= raw <= 1 and 0 <= calibrated <= 1):
            raise ValueError("invalid probability")
        rows.append([p["race_id"], n, p["horse_id"], p["race_date"], win, low, high, rank,
                     len(numbers), fetched.isoformat(), decision.isoformat(), post.isoformat(),
                     p["model_run_id"], int(p["prediction_rank"]), raw, calibrated])
    return rows


def collect(output, site):
    payload = dict(version=1, market=[], results=[], bets=[], excluded={})
    tasks = json.loads((output/"daily_report.json").read_text(encoding="utf8"))["tasks"]
    for task, info in tasks.items():
        if info["status"] != "ok":
            continue
        day = info["race_date"]
        root = output/task
        if task == "prediction":
            trials = {r["race_id"]: r for r in read(root/"win_trial.csv") if r["variant"] == "top3"}
            fields = {}
            for row in read(root/"predictions.csv"):
                fields.setdefault(row["race_id"], []).append(row)
            for race, horses in fields.items():
                if not (race.isdigit() and len(race) == 12):
                    raise ValueError("invalid race")
                with duckdb.connect(str(root/"races"/race/"fetch/smoke.duckdb"), read_only=True) as db:
                    odds = db.execute("""select bet_type,selection_1,odds_min,odds_max,fetched_at
                        from race_odds where race_id=? and bet_type in ('win','place')""", [race]).fetchall()
                try:
                    payload["market"].extend(market(horses, trials[race], odds))
                except (KeyError, ValueError, TypeError) as exc:
                    payload["excluded"][race] = str(exc)[:80]
        else:
            summary = json.loads((root/"report.json").read_text(encoding="utf8"))["summary"]
            for row in read(root/"comparison.csv"):
                race, n = row["race_id"], int(row["horse_number"])
                payouts = summary["official_payouts"][race]
                refund = n in summary.get("official_refunds", {}).get(race, {}).get("horse_numbers", [])
                def payout(kind):
                    if refund:
                        return 100
                    if not any(k.startswith(kind+":") for k in payouts):
                        return None
                    return payouts.get(f"{kind}:{n}", 0)
                pos = row["finish_position"]
                payload["results"].append([race,n,int(float(pos)) if pos else None,row["result_status"],
                                           payout("win"),payout("place"),refund])
            for suffix in ("bets_results","win_trial_results"):
                path = site/"predictions"/f"{day}_{suffix}.csv"
                if not path.exists() and suffix == "win_trial_results":
                    continue
                for r in read(path):
                    if r.get("status","selected") != "selected":
                        continue
                    for key in [r.get("variant","main")] + [k for k in ("trial_a","trial_b") if r.get(k)=="True"]:
                        stake = int(float(r["stake_yen"]))
                        paid = int(float(r["payout_yen"]))
                        if key in ("trial_a","trial_b"):
                            paid,stake = paid*100//stake,100
                        payload["bets"].append([r["race_id"],key,r["bet_type"],r["selection"],stake,paid,r["bet_result"]])
    return payload


def seal(payload, key):
    from nacl.public import PublicKey, SealedBox
    body = json.dumps(payload, allow_nan=False, separators=(",",":")).encode()
    return SealedBox(PublicKey(bytes.fromhex(key))).encrypt(gzip.compress(body))


if __name__ == "__main__":
    data = collect(Path("data/daily_racing"), Path("docs"))
    print("Validation rows:", {k:len(v) for k,v in data.items() if k != "version"})
    if data["excluded"]:
        print("::warning::Some races lack valid pre-post market data")
    if any(data[k] for k in ("market","results","excluded")):
        Path(os.environ["RUNNER_TEMP"], "validation.box").write_bytes(seal(data, PUBLIC_KEY))
        with open(os.environ["GITHUB_OUTPUT"],"a") as stream:
            print("ready=true",file=stream)
