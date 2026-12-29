"""日次予想で固定した買い目を方式別に集計する。過去の候補からの再選定は行わない。"""
from datetime import date

import pandas as pd

from .static_site import _page, initialize_prediction_site, trial_api

LABELS = {"main": "現行", "trial_a": "A・複勝6位以内", "trial_b": "B・Aのうち20倍未満",
          "top3": "単勝 Top3", "ranker": "単勝 Ranker", trial_api.MID: trial_api.VARIANTS[trial_api.MID]}
FLAGS = {"trial_a", "trial_b"}


def freeze(bets, predictions):
    """発走前に固定された通常プランに、検証A・Bの対象フラグを付ける。"""
    result = bets.copy()
    places = result.bet_type.eq("place")
    ranks = predictions.set_index(["race_id", "horse_number"]).prediction_rank
    keys = pd.MultiIndex.from_arrays([result.loc[places, "race_id"],
                                     result.loc[places, "selection"].astype(int)])
    rank = pd.to_numeric(ranks.reindex(keys))
    if not (rank.ge(1) & rank.mod(1).eq(0)).all():
        raise ValueError("複勝対象馬の予想順位が不正です。")
    result["trial_a"] = False
    result.loc[places, "trial_a"] = rank.le(6).to_numpy()
    result["trial_b"] = result.trial_a & result.odds_used.lt(20)
    return result


def daily(day, bets, wins):
    if not FLAGS.issubset(bets) or not bets[list(FLAGS)].isin([True, False]).all().all():
        raise ValueError("検証対象フラグが不正です。")
    if (bets.trial_b & ~bets.trial_a).any() or (bets.trial_a & bets.bet_type.ne("place")).any():
        raise ValueError("検証対象の券種または方式が不正です。")
    groups = {"main": bets}
    for key in FLAGS:
        groups[key] = bets.loc[bets[key].astype(bool)]
    for key in trial_api.VARIANTS:
        groups[key] = wins.loc[wins.variant.eq(key) & wins.status.eq("selected")]
    for key in LABELS:
        if key == trial_api.MID and not wins.variant.eq(key).any():
            continue
        group = groups[key]
        if (not group.bet_result.isin(["的中", "不的中", "返還"]).all()
                or group.payout_yen.isna().any() or not group.stake_yen.gt(0).all()):
            raise ValueError(f"{day} {key} の精算が未完了です。")
        cost = int(group.stake_yen.sum())
        paid = int(group.payout_yen.sum())
        if key in FLAGS:
            # 通常方式の金額が変わっても検証は1点100円とする。
            cost = len(group) * 100
            paid = int((group.payout_yen * 100 / group.stake_yen).sum())
        yield dict(day=day, method=key, races=group.race_id.nunique(), tickets=len(group),
                   hits=int(group.bet_result.eq("的中").sum()), refunds=int(group.bet_result.eq("返還").sum()),
                   cost=cost, payout=paid, profit=paid-cost, roi=paid*100/cost if cost else None)


def cumulative(rows):
    frame = pd.DataFrame(rows).sort_values("day", kind="stable")
    if frame.duplicated(["day", "method"]).any():
        raise ValueError("検証日の重複があります。")
    for key in ("races", "tickets", "hits", "refunds", "cost", "payout", "profit"):
        frame["total_" + key] = frame.groupby("method")[key].cumsum()
    frame["total_roi"] = frame.total_payout * 100 / frame.total_cost.where(frame.total_cost > 0)
    peak = frame.groupby("method").total_profit.cummax().clip(lower=0)
    frame["max_drawdown"] = (peak - frame.total_profit).groupby(frame.method).cummax()
    return frame


def update(site):
    root = site / "predictions"
    rows = []
    for path in sorted(root.glob("????-??-??_bets_results.csv")):
        day = date.fromisoformat(path.name[:10]).isoformat()
        with path.open(encoding="utf-8-sig") as stream:
            if not FLAGS.intersection(stream.readline().strip().split(",")):
                continue
        bets = pd.read_csv(path, dtype={"race_id": str})
        wins = pd.read_csv(root / f"{day}_win_trial_results.csv", dtype={"race_id": str})
        rows.extend(daily(day, bets, wins))
    if not rows:
        return
    frame = cumulative(rows)
    frame.to_csv(site / "trial_history.csv", index=False, encoding="utf-8-sig",
                 float_format="%.4f", lineterminator="\n")
    items = []
    for row in frame.drop_duplicates("method", keep="last").itertuples():
        roi = f"{row.total_roi:.1f}%" if row.total_cost else "—"
        items.append(f"<tr><td>{LABELS[row.method]}</td><td>{row.total_races}</td>"
                     f"<td>{row.total_tickets}</td><td>{row.total_hits}</td><td>{row.total_refunds}</td>"
                     f"<td>{row.total_cost:,}</td><td>{row.total_payout:,}</td>"
                     f"<td>{row.total_profit:+,}</td><td>{roi}</td><td>{row.max_drawdown:,}</td></tr>")
    mid_days = frame.loc[frame.method.eq(trial_api.MID), "day"]
    mid_note = (f"<p>D AI本命・中穴単勝（{mid_days.min()}開始）は{trial_api.MID_RULE}のときだけ、"
                "発走前に1点100円で固定します。</p>" if not mid_days.empty else "")
    body = f"""<a class="back" href="index.html">← 開催日一覧</a><header><h1>買い目の検証成績</h1>
<p>{frame.day.min()} ～ {frame.day.max()} ／ 照合済み {frame.day.nunique()}開催日・金額は円</p></header>
<div style="overflow-x:auto"><table><thead><tr><th>方式</th><th>購入レース</th><th>点数</th>
<th>的中</th><th>返還</th><th>購入</th><th>払戻</th><th>累計収支</th><th>回収率</th>
<th>最大ドローダウン</th></tr></thead><tbody>{''.join(items)}</tbody></table></div>
<p>Aは現行の推奨買い目からAI予想6位以内の複勝を選び、Bはさらに取得時の複勝下限オッズが20倍未満のものに限定します。
各100円で補充なし。各方式は独立した検証です。</p>{mid_note}
<p>検証開始後の精算済みデータを集計。返還は払戻に含め、的中には含めません。
最大ドローダウンは初期収支0円を含む開催日終了時点の累計収支の最高値からの最大下落額です。</p>
<a class="back" href="trial_history.csv">日別・累計成績をCSVでダウンロード</a>"""
    (site / "trial_results.html").write_text(_page("買い目の検証成績", body), encoding="utf-8")
    initialize_prediction_site(site)


def day_panel(site, day, bets, settled, wins=None):
    counts = " ／ ".join(f"検証{key[-1].upper()} {int(bets[key].sum())}点" for key in sorted(FLAGS))
    body = (f'<section class="bets"><h2>複勝の並行検証</h2><p>{counts}</p>'
            '<p>Aは推奨複勝のうちAI予想6位以内、Bはさらに20倍未満。各100円、対象外の補充なし。</p>')
    if wins is not None and wins.variant.eq(trial_api.MID).any():
        mid = wins.loc[wins.variant.eq(trial_api.MID)]
        body += (f'<h2>{LABELS[trial_api.MID]}</h2><p>{trial_api.MID_RULE}のときだけ単勝100円。'
                 f'対象 {mid.status.eq("selected").sum()}点 ／ 見送り {mid.status.eq("skipped").sum()}件 ／ '
                 f'データ不足 {mid.status.eq("unavailable").sum()}件</p>')
    history = site / "trial_history.csv"
    if not history.exists():
        return body + "<p>初回の結果照合後に累計成績を掲載します。</p></section>"
    frame = pd.read_csv(history)
    frame = frame.loc[frame.day.le(day) if settled else frame.day.lt(day)]
    if frame.empty:
        return body + "</section>"
    latest = frame.day.max()
    body += (f'<h3>検証成績（{latest}まで・円）</h3><div style="overflow-x:auto"><table><thead>'
             '<tr><th>方式</th><th>当日点数</th><th>当日的中</th><th>当日収支</th><th>当日回収率</th>'
             '<th>累計収支</th><th>累計回収率</th><th>最大ドローダウン</th></tr></thead><tbody>')
    for row in frame.loc[frame.day.eq(latest)].itertuples():
        roi = f"{row.total_roi:.1f}%" if row.total_cost else "—"
        today = [row.tickets, row.hits, f"{row.profit:+,}", f"{row.roi:.1f}%" if row.cost else "—"]
        if latest != day:
            today = ["—"] * 4
        cells = "".join(f"<td>{cell}</td>" for cell in today)
        body += (f"<tr><td>{LABELS[row.method]}</td>{cells}<td>{row.total_profit:+,}</td>"
                 f"<td>{roi}</td><td>{row.max_drawdown:,}</td></tr>")
    return body + ('</tbody></table></div><a class="back" href="../trial_results.html">'
                   '最新の累計成績と日別CSV →</a></section>')
