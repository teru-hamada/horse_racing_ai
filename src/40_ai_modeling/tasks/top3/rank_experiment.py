"""Train and score the experimental race ranker alongside a matched Top3 MLP."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict
from pathlib import Path
from datetime import datetime
from importlib import import_module
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss
from torch.nn import functional as F

from ...common.preprocessing import (
    infer_feature_types,
    make_registered_feature_preprocessor,
    prepare_registered_feature_frame,
)
from ...common.artifacts import save_manifest
from ...common.types import TrainConfig
from ...estimators.mlp import MLP
from ...feature_engineering.generators.race_entry import ENTRY_COLUMNS
from ...feature_engineering.generators.race_pace import RacePaceGenerator
from ...feature_engineering.context import FeatureContext
from ...training_dataset import TrainingDatasetBuilder, TrainingDatasetConfig
from .feature_set import align_saved_top3_features, build_top3_prediction_features

PATHS = import_module("src.00_common.config").PATHS
storage = import_module("src.00_common.storage")
RANK_TASK = "race_rank"


def race_batches(frame, batch_size):
    groups = list(frame.groupby("race_id", sort=False).indices.values())
    for start in range(0, len(groups), batch_size):
        yield groups[start:start + batch_size]


def rank_loss(model, x, finish, groups):
    # 一つのレースを一つの学習例とし、1〜3着に 3・2・1 の重みを置く。
    indices = torch.from_numpy(np.concatenate(groups))
    lengths = [len(group) for group in groups]
    scores = model(x[indices]).split(lengths)
    relevance = (4 - finish[indices]).clamp(min=0).split(lengths)
    scores = torch.nn.utils.rnn.pad_sequence(scores, batch_first=True, padding_value=-1e9)
    relevance = torch.nn.utils.rnn.pad_sequence(relevance, batch_first=True)
    target = relevance / relevance.sum(dim=1, keepdim=True)
    return -(target * scores.log_softmax(dim=1)).sum(dim=1).mean()


def fit_model(x_train, train, x_val, val, config, *, ranker, log, progress):
    torch.manual_seed(config.random_seed)
    random = np.random.default_rng(config.random_seed)
    model = MLP(x_train.shape[1], config.hidden_dim, config.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    finish = torch.tensor(train.finish_position.to_numpy(dtype="float32"))
    val_finish = torch.tensor(val.finish_position.to_numpy(dtype="float32"))
    top3 = finish.le(3).float()
    weight = (len(top3) - top3.sum()).clamp(min=1) / top3.sum().clamp(min=1)
    train_groups = list(train.groupby("race_id", sort=False).indices.values())
    val_groups = list(race_batches(val, 128))
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, config.epochs + 1):
        model.train()
        order = random.permutation(len(train_groups) if ranker else len(train))
        batch_size = max(1, config.batch_size // 4) if ranker else config.batch_size
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            if ranker:
                loss = rank_loss(model, x_train, finish, [train_groups[i] for i in batch])
            elif len(batch) > 1:
                loss = F.binary_cross_entropy_with_logits(model(x_train[batch]), top3[batch], pos_weight=weight)
            else:
                continue
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.inference_mode():
            if ranker:
                loss = sum(
                    float(rank_loss(model, x_val, val_finish, groups)) * len(groups)
                    for groups in val_groups
                ) / sum(map(len, val_groups))
            else:
                loss = float(F.binary_cross_entropy_with_logits(
                    model(x_val), val_finish.le(3).float(), pos_weight=weight,
                ))
        log(f"{'ranker' if ranker else 'top3'} epoch={epoch} validation_loss={loss:.5f}")
        if progress:
            progress(epoch / config.epochs)
        if loss < best_loss - 1e-5:
            best_loss = loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        if epoch - best_epoch >= config.patience:
            break
    if best_state is None:
        raise ValueError("Training did not produce a finite validation loss")
    model.load_state_dict(best_state)
    return model, best_epoch


def race_probabilities(scores, race_ids, scale):
    logits = pd.Series(np.asarray(scores, dtype="float64") * scale)
    groups = np.asarray(race_ids)
    exponentials = np.exp(logits - logits.groupby(groups).transform("max"))
    return exponentials / exponentials.groupby(groups).transform("sum")


def winner_shares(frame):
    winners = frame.finish_position.eq(1).astype(float)
    return winners / winners.groupby(frame.race_id).transform("sum")


def fit_win_scale(scores, frame):
    winners = winner_shares(frame).to_numpy()

    def loss(log_scale):
        probabilities = race_probabilities(scores, frame.race_id, np.exp(log_scale))
        return -np.dot(winners, np.log(probabilities.clip(lower=1e-15))) / frame.race_id.nunique()

    return float(np.exp(minimize_scalar(loss, bounds=(-6, 6), method="bounded").x))


def model_scores(model, values):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(batch) for batch in values.split(4096)]).numpy()


def evaluate(frame, scores, scale):
    predictions = frame[["race_date", "race_id", "horse_id", "finish_position"]].reset_index(drop=True)
    predictions["score"] = scores
    predictions["win_probability"] = race_probabilities(scores, predictions.race_id, scale)
    predictions = predictions.sort_values(
        ["race_id", "score", "horse_id"], ascending=[True, False, True],
    )
    predictions["predicted_rank"] = predictions.groupby("race_id").cumcount() + 1
    first = predictions.loc[predictions.predicted_rank.eq(1)]
    top3 = predictions.loc[predictions.predicted_rank.le(3)]
    # 同着は指名馬の的中として数え、勝率スコアでは1着の確率質量を等分する。
    win_share = winner_shares(predictions)
    metrics = {
        "races": len(first),
        "runners": len(predictions),
        "top_pick_win_rate": float(first.finish_position.eq(1).mean()),
        "top3_precision": float(top3.finish_position.le(3).mean()),
        "win_brier_per_runner": float(np.mean((predictions.win_probability - win_share) ** 2)),
    }
    return predictions, metrics


def train_experiment(
    history, output, *, validation_start, test_start, test_end, config,
    with_pace=False, model_names=("top3", "ranker"), log=print, progress=None,
):
    if not validation_start < test_start <= test_end:
        raise ValueError("Expected validation_start < test_start <= test_end")
    base = history.loc[:, ["race_id", "horse_id", "race_date", "finish_position"]].copy()
    base["finish_position"] = pd.to_numeric(base.finish_position, errors="coerce")
    base = base.loc[base.finish_position.gt(0)].copy()
    grouped = base.groupby("race_id").finish_position
    base = base.loc[grouped.transform("min").eq(1) & grouped.transform("size").gt(1)]
    feature_sets = TrainingDatasetConfig().feature_sets
    if with_pace:
        feature_sets += (RacePaceGenerator.identifier,)
    dataset = TrainingDatasetBuilder().build(base, TrainingDatasetConfig(
        target_column="finish_position", end_date=test_end, feature_sets=feature_sets,
    ))
    if with_pace and dataset.reports[-1].missing_rows:
        raise ValueError("脚質・展開の特徴量が不足しています。前準備から再生成してください。")
    frame = dataset.frame
    dates = pd.to_datetime(frame.race_date).dt.date
    train = frame.loc[dates.lt(validation_start)]
    val = frame.loc[dates.ge(validation_start) & dates.lt(test_start)]
    test = frame.loc[dates.ge(test_start) & dates.le(test_end)]
    if any(split.race_id.nunique() < 2 for split in (train, val, test)):
        raise ValueError("Each chronological partition needs at least two races")
    features = list(dataset.feature_columns)
    numeric, categorical = infer_feature_types(train, features)
    preprocessor = make_registered_feature_preprocessor(numeric, categorical)
    x_train = torch.from_numpy(preprocessor.fit_transform(
        prepare_registered_feature_frame(train, numeric, categorical),
    ).astype("float32"))
    x_val, x_test = [
        torch.from_numpy(preprocessor.transform(
            prepare_registered_feature_frame(split, numeric, categorical),
        ).astype("float32"))
        for split in (val, test)
    ]
    log(f"Prepared {len(features)} features: train={len(train)}, val={len(val)}, test={len(test)}")
    output.mkdir(parents=True, exist_ok=False)
    metrics = {"feature_sets": list(feature_sets), "feature_count": len(features), "splits": {
        name: {
            "first_date": str(pd.Timestamp(split.race_date.min()).date()),
            "last_date": str(pd.Timestamp(split.race_date.max()).date()),
            "races": int(split.race_id.nunique()),
            "runners": len(split),
        }
        for name, split in (("train", train), ("validation", val), ("test", test))
    }}
    bundle = {
        "preprocessor": preprocessor, "features": features, "numeric": numeric,
        "categorical": categorical, "input_dim": x_train.shape[1], "config": asdict(config),
        "trained_through": metrics["splits"]["validation"]["last_date"], "models": {},
        "feature_sets": feature_sets,
    }
    for name in model_names:
        model, epoch = fit_model(
            x_train, train, x_val, val, config, ranker=name == "ranker", log=log, progress=progress,
        )
        scale = fit_win_scale(model_scores(model, x_val), val)
        predictions, result = evaluate(test, model_scores(model, x_test), scale)
        predictions.to_csv(output / f"{name}_predictions.csv", index=False)
        metrics[name] = {**result, "best_epoch": epoch, "win_score_scale": scale}
        bundle["models"][name] = {"weights": model.state_dict(), "scale": scale}
    joblib.dump(bundle, output / "models.joblib")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "dataset.json").write_text(json.dumps(dataset.manifest, indent=2, default=str), encoding="utf-8")
    return metrics


def train_registered_ranker(history, config, log, progress, *, with_pace, validation_start, test_start, test_end):
    created_at = datetime.now()
    run_id = f"rank_{created_at:%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    output = PATHS.models / RANK_TASK / run_id
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 2))
        metrics = train_experiment(
            history, output, config=config, validation_start=validation_start, test_start=test_start,
            test_end=test_end, with_pace=with_pace, model_names=("ranker",), log=log, progress=progress,
        )
    finally:
        torch.set_num_threads(threads)
    metrics["model_run_id"] = run_id
    metrics["training_config"] = asdict(config)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_manifest(output, {
        "model_run_id": run_id, "task_name": RANK_TASK, "estimator_name": "listwise_mlp",
        "model_version": "1.0.0", "feature_sets": metrics["feature_sets"], "created_at": created_at,
    })
    storage.save_model_run({
        "model_run_id": run_id, "created_at": created_at, "status": "completed",
        "target": RANK_TASK, "task_name": RANK_TASK, "estimator_name": "listwise_mlp",
        "model_version": "1.0.0", "feature_version": ", ".join(metrics["feature_sets"]),
        "train_rows": metrics["splits"]["train"]["runners"],
        "validation_rows": metrics["splits"]["validation"]["runners"],
        "test_rows": metrics["splits"]["test"]["runners"], "best_epoch": metrics["ranker"]["best_epoch"],
        "model_path": str(output), "metrics_json": json.dumps(metrics, ensure_ascii=False),
    })
    return metrics


def predict_experiment(bundle_path: Path, history, entries, *, feature_database=None):
    # ローカルの学習コマンドで生成した成果物を読み込む。
    bundle = joblib.load(bundle_path)
    missing = set(ENTRY_COLUMNS).difference(entries.columns)
    if missing:
        raise ValueError(f"Race entries are missing columns: {sorted(missing)}")
    dates = pd.to_datetime(entries.race_date).dt.normalize()
    if dates.isna().any() or dates.nunique() != 1 or dates.le(bundle["trained_through"]).any():
        raise ValueError("Provide one race day after training and calibration")
    prior_history = history.loc[pd.to_datetime(history.race_date).lt(dates.iloc[0])]
    featured = build_top3_prediction_features(prior_history, entries, feature_database=feature_database)
    generator = RacePaceGenerator()
    if generator.identifier in bundle.get("feature_sets", ()):
        pace = generator.transform(entries, prior_history, FeatureContext(generator.name, generator.version))
        featured = featured.merge(pace, on=["race_id", "horse_id"], validate="one_to_one")
    featured = align_saved_top3_features(featured, bundle["features"])
    values = torch.from_numpy(bundle["preprocessor"].transform(
        prepare_registered_feature_frame(featured, bundle["numeric"], bundle["categorical"]),
    ).astype("float32"))
    predictions = featured[["race_date", "race_id", "horse_id", "horse_number"]].reset_index(drop=True)
    for name, saved in bundle["models"].items():
        model = MLP(bundle["input_dim"], bundle["config"]["hidden_dim"], bundle["config"]["dropout"])
        model.load_state_dict(saved["weights"])
        scores = model_scores(model, values)
        predictions[f"{name}_score"] = scores
        predictions[f"{name}_win_probability"] = race_probabilities(scores, predictions.race_id, saved["scale"])
        ordered = predictions.sort_values(
            ["race_id", f"{name}_score", "horse_id"], ascending=[True, False, True],
        )
        predictions[f"{name}_rank"] = ordered.groupby("race_id").cumcount() + 1
    return predictions
