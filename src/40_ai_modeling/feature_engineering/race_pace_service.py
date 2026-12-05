"""Generate and register the versioned race pace feature set."""

from datetime import datetime
from importlib import import_module
from uuid import uuid4

from .freshness import source_data_state, source_state_token
from .generators.race_pace import RacePaceGenerator
from .pipeline import FeaturePipeline
from .registry import FeatureRegistry, FeatureSetDefinition
from .storage import replace_features, save_feature_run

storage = import_module("src.00_common.storage")
PATHS = import_module("src.00_common.config").PATHS
runtime_lock = import_module("src.00_common.runtime_lock").runtime_lock


def generate_race_pace_features():
    generator = RacePaceGenerator()
    now = datetime.now()
    run_id = f"features_{now:%Y%m%d_%H%M%S}_{uuid4().hex[:6]}"
    metadata = {
        "feature_run_id": run_id, "feature_set_name": generator.name,
        "feature_set_version": generator.version, "generated_at": now,
        "row_count": 0, "status": "running",
        "config": {"generators": {generator.name: generator.version}},
    }
    with runtime_lock(PATHS.root):
        save_feature_run(metadata)
        try:
            state = source_data_state()
            history = storage.load_records("historical")
            if history.empty:
                raise ValueError("脚質・展開の生成に使えるレース履歴がありません。")
            targets = history[["race_id", "horse_id", "race_date"]]
            definition = FeatureSetDefinition(generator.name, generator.version, (generator.name,))
            features = FeaturePipeline(FeatureRegistry([generator])).transform(targets, history, definition)
            features["race_date"] = targets.race_date.dt.date
            features["history_cutoff"] = targets.race_date.dt.normalize()
            features["feature_set_name"] = generator.name
            features["feature_set_version"] = generator.version
            features["feature_run_id"] = run_id
            features["generated_at"] = now
            if state != source_data_state():
                raise RuntimeError("生成中にレース履歴が更新されました。再生成してください。")
            replace_features(features)
            completed = {
                **metadata, "status": "completed", "row_count": len(features),
                "start_date": features.race_date.min(), "end_date": features.race_date.max(),
                "source_state": state, "source_state_token": source_state_token(state),
            }
            save_feature_run(completed)
            return completed
        except Exception as exc:
            save_feature_run({**metadata, "status": "failed", "message": str(exc)})
            raise
