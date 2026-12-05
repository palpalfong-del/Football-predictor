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
                         max_odds: float = 7.0, kelly_mult: float = 0.25) -> pd.DataFrame:
    """加入市場隱含機率、各盤口 edge、建議注碼（分數 Kelly）。"""
    pred = pred.copy()
    mk = devig(pred.mkt_h, pred.mkt_d, pred.mkt_a)
    pred["mkt_pH"], pred["mkt_pD"], pred["mkt_pA"] = mk[:, 0], mk[:, 1], mk[:, 2]
    ou = devig(pred.mkt_o25, pred.mkt_u25)
    pred["mkt_pO25"] = ou[:, 0]

    candidates = {
        "主勝": (pred[f"{model}_pH"], pred.odds_h),
        "和局": (pred[f"{model}_pD"], pred.odds_d),
        "客勝": (pred[f"{model}_pA"], pred.odds_a),
        "大2.5": (pred[f"{model}_pO25"], pred.odds_o25),
        "小2.5": (1 - pred[f"{model}_pO25"], pred.odds_u25),
    }
    picks, edges, stakes, odds_used = [], [], [], []
    for i in range(len(pred)):
        best = None
        for name, (p, o) in candidates.items():
            pi, oi = float(p.iloc[i]), float(o.iloc[i]) if pd.notna(o.iloc[i]) else np.nan
            if np.isnan(oi) or oi > max_odds:
                continue
            e = float(edge(pi, oi))
            if e >= edge_min and (best is None or e > best[1]):
                best = (name, e, float(kelly_fraction(pi, oi)) * kelly_mult, oi)
        if best:
            picks.append(best[0]); edges.append(best[1]); stakes.append(best[2]); odds_used.append(best[3])
        else:
            picks.append(""); edges.append(np.nan); stakes.append(np.nan); odds_used.append(np.nan)
    pred["value_pick"], pred["value_edge"], pred["value_stake"], pred["value_odds"] = picks, edges, stakes, odds_used
    return pred


def format_top_scores(m: np.ndarray, k: int = 3) -> str:
    return "  ".join(f"{s} ({p:.0%})" for s, p in top_scores(m, k))
