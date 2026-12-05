"""Estimate running style and likely pace from earlier race results."""

import pandas as pd

from ..base import FeatureGenerator
from ..context import FeatureContext


class RacePaceGenerator(FeatureGenerator):
    name = "race_pace"
    version = "1.0.0"
    identifier = f"{name}:{version}"
    output_columns = (
        "pace_recent_early_position",
        "pace_recent_lead_rate",
        "pace_recent_observations",
        "pace_expected_leaders",
        "pace_style_coverage",
        "pace_lead_pressure",
    )

    def transform(self, targets: pd.DataFrame, history: pd.DataFrame, context: FeatureContext) -> pd.DataFrame:
        keys = ["race_id", "horse_id"]
        form = history[[*keys, "race_date", "finish_position", "passing_position_1"]].copy()
        form["race_date"] = pd.to_datetime(form.race_date).dt.normalize()
        form = form.loc[pd.to_numeric(form.finish_position, errors="coerce").gt(0)].copy()
        position = pd.to_numeric(form.passing_position_1, errors="coerce")
        field_size = form.groupby("race_id").horse_id.transform("size")
        valid = field_size.gt(1) & position.between(1, field_size)
        form["early_position"] = ((position - 1) / (field_size - 1)).where(valid)
        form["leads"] = position.eq(1).astype(float).where(valid)
        form = form.sort_values(["race_date", "race_id"])
        by_horse = form.groupby("horse_id", sort=False)
        position_columns, lead_columns = [], []
        # 直近5走のうち、過去365日以内に通過順位が記録された観測を使う。
        for lag in range(5):
            form[f"date_{lag}"] = by_horse.race_date.shift(lag)
            position_columns.append(f"position_{lag}")
            lead_columns.append(f"lead_{lag}")
            form[position_columns[-1]] = by_horse.early_position.shift(lag)
            form[lead_columns[-1]] = by_horse.leads.shift(lag)
        prior = form.drop(columns=["race_id", "finish_position", "passing_position_1", "early_position", "leads"])
        prior = prior.rename(columns={"race_date": "prior_date"})
        current = targets[[*keys, "race_date"]].copy().reset_index(drop=True)
        current["race_date"] = pd.to_datetime(current.race_date).dt.normalize()
        current["_row"] = current.index
        matched = pd.merge_asof(
            current.sort_values("race_date"), prior, by="horse_id",
            left_on="race_date", right_on="prior_date", allow_exact_matches=False,
        ).sort_values("_row")
        oldest = matched.race_date - pd.Timedelta(days=365)
        for lag, (position_column, lead_column) in enumerate(zip(position_columns, lead_columns)):
            matched.loc[matched[f"date_{lag}"].lt(oldest), [position_column, lead_column]] = float("nan")
        result = matched[keys].copy()
        result["pace_recent_early_position"] = matched[position_columns].mean(axis=1)
        result["pace_recent_lead_rate"] = matched[lead_columns].mean(axis=1)
        result["pace_recent_observations"] = matched[position_columns].count(axis=1)
        # 序盤の相対位置が上位25%以内だった馬を先行傾向とし、履歴不明は別に集計する。
        style = result.pace_recent_early_position
        front = style.le(0.25).astype(float).where(style.notna())
        other_front = front.groupby(result.race_id).transform("sum", min_count=1) - front.fillna(0)
        result["pace_expected_leaders"] = front.groupby(result.race_id).transform("sum", min_count=1)
        result["pace_style_coverage"] = style.notna().groupby(result.race_id).transform("mean")
        result["pace_lead_pressure"] = (1 - style) * other_front
        return result.reset_index(drop=True)
