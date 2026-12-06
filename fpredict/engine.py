"""核心引擎：把三個模型 + 集成整合在一起，供回測與實際預測共用。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LEAGUES
from .markets import (devig, edge, expected_goals, kelly_fraction, outcome_probs, over_prob, top_score_index,
                      top_scores)
from .models.dixon_coles import DixonColes
from .models.elo import EloGoalModel
from .models.ml import XGBModel

MODEL_NAMES = ["elo", "dc", "xgb", "ensemble"]
MODEL_LABELS = {"elo": "Elo+Poisson", "dc": "Dixon-Coles", "xgb": "XGBoost", "ensemble": "集成 Ensemble",
                "market": "市場(去水賠率)"}
DC_WINDOW_DAYS = 4 * 365


# ---------------------------------------------------------------- 球季工具
def season_order(league_df: pd.DataFrame) -> list[str]:
    return league_df.groupby("season").date.min().sort_values().index.tolist()


def newcomers_for(league_df: pd.DataFrame, season: str) -> set:
    """本季新加入（上季不在）的球隊 = 升班馬。國際賽不適用。"""
    code = league_df.league.iloc[0]
    if LEAGUES[code].kind == "international":
        return set()
    order = season_order(league_df)
    if season not in order or order.index(season) == 0:
        return set()
    prev = order[order.index(season) - 1]
    cur_t = set(league_df.loc[league_df.season == season, ["home", "away"]].values.ravel())
    prev_t = set(league_df.loc[league_df.season == prev, ["home", "away"]].values.ravel())
    return cur_t - prev_t


def burn_in_mask(feats: pd.DataFrame) -> pd.Series:
    """每個賽事的第一個球季（Elo 冷啟動、滾動特徵不足）不拿來訓練。"""
    first = {c: season_order(g)[0] for c, g in feats.groupby("league")}
    return feats.season.eq(feats.league.map(first))


# ---------------------------------------------------------------- Dixon-Coles
def dc_walk_forward(league_hist: pd.DataFrame, target: pd.DataFrame, refit_days: int = 7,
                    ref_date: pd.Timestamp | None = None) -> tuple[np.ndarray, DixonColes]:
    """每 refit_days 天用「之前」的比賽重新擬合，預測該區間的比賽。

    ref_date 指定時（實際預測），只用 ref_date 之前資料擬合一次。
    """
    played = league_hist.dropna(subset=["hg", "ag"])
    dc = DixonColes()
    out = np.zeros((len(target), dc.max_goals + 1, dc.max_goals + 1))
    pos = pd.Series(np.arange(len(target)), index=target.index)
    if ref_date is not None:
        bins = pd.Series(0, index=target.index)
        starts = {0: ref_date}
    else:
        start = target.date.min().normalize()
        bins = (target.date - start).dt.days // refit_days
        starts = {b: start + pd.Timedelta(days=int(b) * refit_days) for b in bins.unique()}
    for b, idx in target.groupby(bins).groups.items():
        ref = starts[b]
        train = played[(played.date < ref) & (played.date >= ref - pd.Timedelta(days=DC_WINDOW_DAYS))]
        seasons = target.loc[idx, "season"].unique()
        newc = set().union(*[newcomers_for(league_hist, s) for s in seasons])
        dc.fit(train, ref, newc)
        out[pos[idx].to_numpy()] = dc.predict_matrices(target.loc[idx])
    return out, dc


# ---------------------------------------------------------------- 彙整
def ensemble(probs: dict, mats: dict) -> tuple[np.ndarray, np.ndarray]:
    keys = ["elo", "dc", "xgb"]
    return np.mean([probs[k] for k in keys], axis=0), np.mean([mats[k] for k in keys], axis=0)


def summarize(target: pd.DataFrame, probs: dict, mats: dict) -> pd.DataFrame:
    out = target.copy()
    for m in MODEL_NAMES:
        p, mm = probs[m], mats[m]
        out[f"{m}_pH"], out[f"{m}_pD"], out[f"{m}_pA"] = p[:, 0], p[:, 1], p[:, 2]
        out[f"{m}_pO25"] = over_prob(mm)
        xh, xa = expected_goals(mm)
        out[f"{m}_xgH"], out[f"{m}_xgA"] = xh, xa
        sh, sa = top_score_index(mm)
        out[f"{m}_scoreH"], out[f"{m}_scoreA"] = sh, sa
    return out


def predict_block(feats_train_pool: pd.DataFrame, league_hist: pd.DataFrame, target: pd.DataFrame,
                  refit_days: int = 7, ref_date: pd.Timestamp | None = None, keep_models: bool = False,
                  xgb_model: XGBModel | None = None):
    """對同一賽事的一批比賽，用三個模型 + 集成預測。"""
    train_lg = feats_train_pool[feats_train_pool.league == target.league.iloc[0]]
    probs, mats = {}, {}
    elo = EloGoalModel().fit(train_lg)
    mats["elo"] = elo.predict_matrices(target)
    probs["elo"] = outcome_probs(mats["elo"])

    mats["dc"], dc = dc_walk_forward(league_hist, target, refit_days, ref_date)
    probs["dc"] = outcome_probs(mats["dc"])

    xgb = xgb_model or XGBModel().fit(feats_train_pool)
    probs["xgb"], mats["xgb"] = xgb.predict(target)

    probs["ensemble"], mats["ensemble"] = ensemble(probs, mats)
    res = summarize(target, probs, mats)
    if keep_models:
        return res, {"elo": elo, "dc": dc, "xgb": xgb}, mats
    return res


# ---------------------------------------------------------------- 實際預測輸出
def add_market_and_value(pred: pd.DataFrame, model: str = "ensemble", edge_min: float = 0.05,
                         max_odds: float = 3.5, kelly_mult: float = 0.25,
                         market_weight: float = 0.0, consensus_min: int = 2) -> pd.DataFrame:
    """加入市場隱含機率、各盤口 edge、建議注碼（分數 Kelly），並以白話闡明最值得投注項目。

    - market_weight: 0.0 為純模型；0.0~1.0 代表將模型機率與市場去水機率混合（納入傷停/資金共識）。
    - max_odds: 預設 3.5，過濾高賠冷門以降低波動與虧損風險。
    - consensus_min: 至少幾個子模型（elo/dc/xgb）同時看好該盤口（edge > 0）才推薦。
    """
    pred = pred.copy()
    mk = devig(pred.mkt_h, pred.mkt_d, pred.mkt_a)
    pred["mkt_pH"], pred["mkt_pD"], pred["mkt_pA"] = mk[:, 0], mk[:, 1], mk[:, 2]
    ou = devig(pred.mkt_o25, pred.mkt_u25)
    pred["mkt_pO25"] = ou[:, 0]

    has_sub = all(f"{sub}_pH" in pred.columns for sub in ("elo", "dc", "xgb"))

    def _blend(p_mod: pd.Series, p_mkt: pd.Series | None) -> pd.Series:
        if market_weight <= 0 or p_mkt is None:
            return p_mod
        return np.where(p_mkt.notna(), (1.0 - market_weight) * p_mod + market_weight * p_mkt, p_mod)

    candidates = {
        "主勝": (pd.Series(_blend(pred[f"{model}_pH"], pred["mkt_pH"]), index=pred.index), pred.odds_h, pred["mkt_pH"],
               ("elo_pH", "dc_pH", "xgb_pH")),
        "和局": (pd.Series(_blend(pred[f"{model}_pD"], pred["mkt_pD"]), index=pred.index), pred.odds_d, pred["mkt_pD"],
               ("elo_pD", "dc_pD", "xgb_pD")),
        "客勝": (pd.Series(_blend(pred[f"{model}_pA"], pred["mkt_pA"]), index=pred.index), pred.odds_a, pred["mkt_pA"],
               ("elo_pA", "dc_pA", "xgb_pA")),
        "大2.5": (pd.Series(_blend(pred[f"{model}_pO25"], pred["mkt_pO25"]), index=pred.index), pred.odds_o25, pred["mkt_pO25"],
                ("elo_pO25", "dc_pO25", "xgb_pO25")),
        "小2.5": (pd.Series(_blend(1 - pred[f"{model}_pO25"], 1 - pred["mkt_pO25"]), index=pred.index), pred.odds_u25,
                1 - pred["mkt_pO25"], ("elo_pO25", "dc_pO25", "xgb_pO25")),
    }
    picks, edges, stakes, odds_used = [], [], [], []
    best_bets, best_reasons = [], []

    for i in range(len(pred)):
        row = pred.iloc[i]
        scored = []
        all_with_odds = []
        for name, (p, o, mp, sub_cols) in candidates.items():
            pi = float(p.iloc[i])
            oi = float(o.iloc[i]) if pd.notna(o.iloc[i]) else np.nan
            mpi = float(mp.iloc[i]) if mp is not None and pd.notna(mp.iloc[i]) else np.nan
            if np.isnan(oi) or oi > max_odds:
                continue
            e = float(edge(pi, oi))
            k = float(kelly_fraction(pi, oi)) * kelly_mult
            agree = 3
            if has_sub:
                sub_ps = [1.0 - float(row[c]) if name == "小2.5" else float(row[c]) for c in sub_cols]
                agree = sum(sp * oi > 1.0 for sp in sub_ps)
            all_with_odds.append((name, e, k, oi, pi, mpi, agree))
            if e >= edge_min and (not has_sub or agree >= consensus_min):
                scored.append((name, e, k, oi, pi, mpi, agree))

        if scored:
            scored.sort(key=lambda x: (x[2], x[1]), reverse=True)
            top = scored[0]
            picks.append(top[0]); edges.append(top[1]); stakes.append(top[2]); odds_used.append(top[3])
            best_bets.append(f"{top[0]} @{top[3]:.2f}")
            mkt_txt = f"（莊家市場估 {top[5]:.1%}）" if not np.isnan(top[5]) else ""
            cons_txt = f"｜3 個模型有 {top[6]} 個一致看好" if has_sub else ""
            best_reasons.append(
                f"模型預估機率 {top[4]:.1%}{mkt_txt}，賠率開得比公平價划算，長期預期報酬 {top[1]:+.1%}，"
                f"建議投入總資金 {top[2]:.1%}{cons_txt}"
            )
        else:
            picks.append(""); edges.append(np.nan); stakes.append(np.nan); odds_used.append(np.nan)
            dir_cands = [
                ("主勝", float(row[f"{model}_pH"])),
                ("和局", float(row[f"{model}_pD"])),
                ("客勝", float(row[f"{model}_pA"])),
                ("大2.5", float(row[f"{model}_pO25"])),
                ("小2.5", float(1.0 - row[f"{model}_pO25"])),
            ]
            top_dir, top_p = max(dir_cands, key=lambda x: x[1])
            min_good_odds = (1.0 + edge_min) / max(top_p, 1e-6)
            if all_with_odds:
                max_e_item = max(all_with_odds, key=lambda x: x[1])
                best_bets.append("建議觀望（無足夠價值）")
                best_reasons.append(
                    f"賠率 ≤ {max_odds:.1f} 且符合模型共識的盤口中，最高期望報酬僅 {max_e_item[1]:+.1%}（{max_e_item[0]} @{max_e_item[3]:.2f}），"
                    f"未達 {edge_min:.0%} 門檻；純論發生機率最看好【{top_dir}】（{top_p:.1%}，需賠率 ≥ {min_good_odds:.2f} 才划算）"
                )
            else:
                best_bets.append(f"方向首選：{top_dir}")
                best_reasons.append(
                    f"未提供符合條件的賠率；模型認為最可能出現【{top_dir}】（機率 {top_p:.1%}，公平賠率 {1/top_p:.2f}），"
                    f"若莊家開盤 ≥ {min_good_odds:.2f} 才具進場價值"
                )

    pred["value_pick"], pred["value_edge"], pred["value_stake"], pred["value_odds"] = picks, edges, stakes, odds_used
    pred["best_bet"], pred["best_bet_reason"] = best_bets, best_reasons
    return pred


def daily_top_confidence(pred: pd.DataFrame, model: str = "ensemble", top_n: int = 5) -> pd.DataFrame:
    """依比賽日找出模型最有信心的頭 top_n 場賽事，並標明該場最有信心的投注項目。"""
    if pred.empty:
        return pd.DataFrame()
    has_sub = all(f"{sub}_pH" in pred.columns for sub in ("elo", "dc", "xgb"))
    rows = []
    for _, r in pred.iterrows():
        cands = [
            ("主勝", float(r[f"{model}_pH"]), r.get("odds_h"), ("elo_pH", "dc_pH", "xgb_pH")),
            ("和局", float(r[f"{model}_pD"]), r.get("odds_d"), ("elo_pD", "dc_pD", "xgb_pD")),
            ("客勝", float(r[f"{model}_pA"]), r.get("odds_a"), ("elo_pA", "dc_pA", "xgb_pA")),
            ("大2.5", float(r[f"{model}_pO25"]), r.get("odds_o25"), ("elo_pO25", "dc_pO25", "xgb_pO25")),
            ("小2.5", float(1.0 - r[f"{model}_pO25"]), r.get("odds_u25"), ("elo_pO25", "dc_pO25", "xgb_pO25")),
        ]
        best_opt, best_p, best_o, sub_cols = max(cands, key=lambda x: x[1])
        agree = 3
        if has_sub:
            if best_opt in ("主勝", "和局", "客勝"):
                # 該子模型是否也把此選項列為最高機率
                agree = sum(
                    max(("主勝", float(r[f"{s}_pH"])), ("和局", float(r[f"{s}_pD"])), ("客勝", float(r[f"{s}_pA"])),
                        key=lambda z: z[1])[0] == best_opt
                    for s in ("elo", "dc", "xgb")
                )
            else:
                agree = sum(
                    ((1.0 - float(r[c]) > 0.5) if best_opt == "小2.5" else (float(r[c]) > 0.5))
                    for c in sub_cols
                )
        oi = float(best_o) if pd.notna(best_o) else np.nan
        rows.append({
            "date": r["date"],
            "league": r["league"],
            "home": r["home"],
            "away": r["away"],
            "conf_pick": best_opt,
            "conf_prob": best_p,
            "conf_agree": agree,
            "conf_odds": oi,
            "conf_edge": (best_p * oi - 1.0) if not np.isnan(oi) else np.nan,
        })
    out = pd.DataFrame(rows)
    out["_day"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out = out.sort_values(["_day", "conf_prob", "conf_agree"], ascending=[True, False, False])
    out = out.groupby("_day", sort=False).head(top_n).drop(columns="_day").reset_index(drop=True)
    return out


def format_top_scores(m: np.ndarray, k: int = 3) -> str:
    return "  ".join(f"{s} ({p:.0%})" for s, p in top_scores(m, k))
