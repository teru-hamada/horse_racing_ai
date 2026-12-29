"""Freeze and settle the single-ticket win trial for each race and model."""

from datetime import datetime, timedelta, timezone
from importlib import import_module
from pathlib import Path
import re

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd

FILE = "win_trial.csv"
RESULT_FILE = "win_trial_results.csv"
THRESHOLD = 115.0
MID = "favorite_mid"
VARIANTS = {"top3": "B 現行方式・単勝", "ranker": "C 順位モデル・単勝", MID: "D AI本命・中穴単勝"}
MID_RULE = "AI予想1位の単勝が10.0倍以上20.0倍未満"
STATUS = {"selected": "単勝100円", "skipped": "見送り", "unavailable": "判定データ不足"}
JST = timezone(timedelta(hours=9))
KEYS = ["race_id", "horse_number"]
COLUMNS = [
    "race_id", "race_date", "variant", "status", "reason", "model_id", "odds_fetched_at",
    "decision_at", "post_time", "bet_type", "selection", "estimated_probability", "odds_used",
    "recovery_rate_percent", "stake_yen",
]
purchase = import_module("src.00_common.purchase_plan")


def capture(predictions, odds, history, entries, *, model_id, rank_path, rank_model_id,
            logger, card_path=None, card_root=None, feature_database=None):
    rank_predictions = None
    if rank_model_id and rank_path.is_file():
        try:
            predict = import_module("src.40_ai_modeling.tasks.top3.rank_experiment").predict_experiment
            rank_predictions = predict(rank_path, history, entries, feature_database=feature_database)
        except Exception:
            logger.exception("検証用順位モデルの予測に失敗")
    return decide(predictions, odds, model_id=model_id, rank_predictions=rank_predictions,
                  rank_model_id=rank_model_id, card_path=card_path, card_root=card_root)


def scheduled_post_time(sources, race_date):
    for source in sources:
        if not source or not Path(source).is_file():
            continue
        soup = BeautifulSoup(Path(source).read_bytes(), "html.parser", from_encoding="utf-8")
        text = " ".join(soup.stripped_strings)
        normalized = text.translate(str.maketrans("０１２３４５６７８９：", "0123456789:"))
        for pattern in (
            r"発走(?:時刻)?\s*[:：]?\s*(\d{1,2})\s*[:時]\s*(\d{2})",
            r"(\d{1,2}):(\d{2})\s*発走",
        ):
            times = set(re.findall(pattern, normalized))
            if len(times) == 1:
                hour, minute = map(int, times.pop())
                if hour < 24 and minute < 60:
                    return pd.Timestamp(race_date).date().isoformat() + f"T{hour:02d}:{minute:02d}:00+09:00"
    return None


def decide(predictions, odds, *, model_id, rank_predictions=None, rank_model_id=None,
           card_path=None, card_root=None, decision_at=None):
    now = pd.Timestamp(decision_at or datetime.now(JST)).tz_convert("UTC")
    win = odds.loc[odds.bet_type.eq("win")].copy()
    resolve_card = import_module("src.00_common.netkeiba_common").NetkeibaCommon._resolve_race_cache_path if card_root else None
    rows = []
    for race_id, race in predictions.groupby("race_id", sort=False):
        race_date = pd.Timestamp(race.race_date.iloc[0]).date().isoformat()
        race_odds = win.loc[win.race_id.astype(str).eq(str(race_id))]
        source_paths = list(race_odds.get("source_html", pd.Series(dtype=str)).dropna().unique())
        cached_card = resolve_card(card_root / race_date[:4] / "card" / f"{race_id}.html") if resolve_card else None
        post_time = scheduled_post_time([*source_paths, card_path, cached_card], race_date)
        fetched = pd.to_datetime(race_odds.get("fetched_at", pd.Series(dtype=str)), utc=True, errors="coerce")
        joined = race[KEYS + ["top3_probability"]].copy()
        joined["odds_used"] = joined.horse_number.map(
            race_odds.set_index("selection_1").odds_min if not race_odds.selection_1.duplicated().any()
            else pd.Series(dtype=float)
        )
        joined["odds_used"] = pd.to_numeric(joined.odds_used, errors="coerce")
        valid_snapshot = (len(fetched) == len(race_odds) > 0 and fetched.notna().all()
                          and fetched.nunique() == 1 and post_time is not None
                          and fetched.iloc[0] <= now < pd.Timestamp(post_time))
        ids = {"top3": str(model_id), "ranker": rank_model_id, MID: str(model_id)}
        for variant in VARIANTS:
            row = {
                "race_id": str(race_id), "race_date": race_date, "variant": variant,
                "model_id": ids[variant], "decision_at": now.isoformat(), "post_time": post_time,
                "odds_fetched_at": fetched.iloc[0].isoformat() if len(fetched) and fetched.notna().all() else None,
                "bet_type": "win", "stake_yen": 0, "status": "unavailable",
            }
            if not valid_snapshot or not (np.isfinite(joined.odds_used) & joined.odds_used.ge(1)).fillna(False).all():
                row["reason"] = "発走前の全頭分の単勝オッズを確認できません"
            elif variant == MID:
                first = joined.loc[race.prediction_rank.eq(1)] if "prediction_rank" in race else joined.iloc[:0]
                if len(first) != 1:
                    row["reason"] = "AI予想1位を特定できません"
                else:
                    horse = first.iloc[0]
                    row["odds_used"] = float(horse.odds_used)
                    if 10 <= horse.odds_used < 20:
                        row.update(status="selected", selection=str(int(horse.horse_number)), stake_yen=100)
                    else:
                        row.update(status="skipped", reason=f"AI予想1位の単勝{horse.odds_used:.1f}倍は対象外")
            else:
                if variant == "top3":
                    p = pd.to_numeric(joined.top3_probability, errors="coerce")
                    probability = p / p.sum()
                elif rank_predictions is not None and rank_model_id:
                    indexed = rank_predictions.set_index(KEYS).ranker_win_probability
                    probability = pd.Series(
                        indexed.reindex(pd.MultiIndex.from_frame(joined[KEYS])).to_numpy(), index=joined.index,
                    )
                else:
                    probability = pd.Series(np.nan, index=joined.index)
                if not probability.between(0, 1).fillna(False).all() or not np.isclose(probability.sum(), 1):
                    row["reason"] = "1着確率を確認できません"
                else:
                    scores = joined.assign(
                        estimated_probability=probability,
                        recovery_rate_percent=probability * joined.odds_used * 100,
                    )
                    best = scores.sort_values(
                        ["recovery_rate_percent", "estimated_probability", "horse_number"],
                        ascending=[False, False, True],
                    ).iloc[0]
                    row.update({column: float(best[column]) for column in (
                        "estimated_probability", "odds_used", "recovery_rate_percent",
                    )})
                    if round(row["recovery_rate_percent"], 10) >= THRESHOLD:
                        row.update(status="selected", selection=str(int(best.horse_number)), stake_yen=100)
                    else:
                        row.update(status="skipped", reason="推定回収率115%未満")
            rows.append(row)
    return pd.DataFrame(rows, columns=COLUMNS)


def before_post(bets, trial):
    """通常買い目にも発走前の時刻証跡を要求する。単勝の選定結果には依存しない。"""
    if trial is None:
        return bets.iloc[:0].copy()
    times = trial[["odds_fetched_at", "decision_at", "post_time"]].apply(
        lambda col: pd.to_datetime(col, utc=True, errors="coerce", format="mixed"))
    valid = (times.odds_fetched_at <= times.decision_at) & (times.decision_at < times.post_time)
    eligible = valid.groupby(trial.race_id.astype(str)).all()
    return bets.loc[bets.race_id.astype(str).isin(eligible[eligible].index)].copy()


def load(path, predictions):
    path = Path(path)
    if not path.is_file():
        return None
    frame = pd.read_csv(path, dtype={"race_id": str, "selection": str, "model_id": str})
    # D導入前に固定したファイルには新しい買い目を補わない。
    variants = set(VARIANTS)
    if "variant" in frame and not frame.variant.eq(MID).any():
        variants.remove(MID)
    expected = {(str(race_id), variant) for race_id in predictions.race_id.unique() for variant in variants}
    if (not set(COLUMNS) <= set(frame) or frame.duplicated(["race_id", "variant"]).any()
            or set(zip(frame.race_id, frame.variant)) != expected or not frame.status.isin(STATUS).all()):
        raise ValueError("単勝検証CSVの対象レース・方式・状態が不正です")
    if not frame.race_date.eq(pd.Timestamp(predictions.race_date.iloc[0]).date().isoformat()).all():
        raise ValueError("単勝検証CSVの開催日が不正です")
    selected = frame.loc[frame.status.eq("selected")]
    scored = selected.loc[selected.variant.ne(MID)]
    mid = selected.loc[selected.variant.eq(MID)]
    if not mid.empty:
        first = predictions.loc[predictions.prediction_rank.eq(1)]
        leaders = set(zip(first.race_id.astype(str), first.horse_number.astype(int).astype(str)))
        if (first.race_id.duplicated().any() or not set(zip(mid.race_id, mid.selection)) <= leaders
                or not mid.odds_used.between(10, 20, inclusive="left").all()):
            raise ValueError("中穴単勝の予想順位またはオッズが不正です")
    non_selected = frame.loc[~frame.status.eq("selected")]
    candidates = set(zip(predictions.race_id.astype(str), predictions.horse_number.astype(int).astype(str)))
    if (not frame.bet_type.eq("win").all() or not non_selected.stake_yen.eq(0).all()
            or not non_selected.selection.isna().all()
            or not set(zip(selected.race_id, selected.selection)) <= candidates
            or not selected.stake_yen.eq(100).all() or not scored.estimated_probability.between(0, 1).all()
            or not np.isfinite(selected.odds_used).all() or not selected.odds_used.ge(1).all()
            or not scored.recovery_rate_percent.round(10).ge(THRESHOLD).all()
            or not np.allclose(scored.recovery_rate_percent,
                               scored.estimated_probability * scored.odds_used * 100)
            or selected.model_id.isna().any()):
        raise ValueError("単勝検証CSVの買い目が不正です")
    for row in selected.itertuples():
        if not pd.Timestamp(row.odds_fetched_at) <= pd.Timestamp(row.decision_at) < pd.Timestamp(row.post_time):
            raise ValueError("単勝検証CSVの発走前オッズを確認できません")
    return frame


def exposure(frame):
    return frame.loc[frame.status.eq("selected"), ["race_id", "bet_type", "selection"]]


def settle(frame, official_summary):
    compare = import_module("src.50_result_comparison.prediction_comparison").compare_recommended_bets
    tickets = exposure(frame).index
    judged = compare(frame.loc[tickets, ["race_id", "bet_type", "selection"]], official_summary.get("official_payouts", {}),
                     official_summary.get("official_refunds", {}))
    result = frame.join(judged[["bet_result", "payout_yen", "profit_yen"]])
    summaries = {}
    for variant, group in result.groupby("variant", sort=False):
        bought = group.loc[group.status.eq("selected")]
        summary = purchase.return_summary(bought)
        summary["skipped"] = int(group.status.eq("skipped").sum())
        summary["unavailable"] = int(group.status.eq("unavailable").sum())
        summary["profit"] = (summary["payout"] - summary["purchase"]
                             if summary["settled_bets"] == summary["total_bets"] else None)
        summary["without_best_return"] = (
            (summary["payout"] - float(bought.payout_yen.max())) / (summary["purchase"] - 100) * 100
            if summary["recovery_rate"] is not None and len(bought) > 1 else None
        )
        summaries[variant] = summary
    return result, summaries
