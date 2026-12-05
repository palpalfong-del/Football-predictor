"""Walk-forward 回測：逐季（模型）/ 逐週（Dixon-Coles）只用過去資料預測未來，並與市場賠率比較。"""
from __future__ import annotations

import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

from .config import LEAGUES, REPORT_DIR
from .data import load_history
from .engine import MODEL_LABELS, MODEL_NAMES, burn_in_mask, predict_block, season_order
from .features import build_features
from .markets import devig
from .models.ml import XGBModel, result_label

EPS = 1e-12


# ---------------------------------------------------------------- 指標
def _prob_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    onehot = np.eye(3)[y]
    p = np.clip(p, EPS, 1)
    p = p / p.sum(axis=1, keepdims=True)
    cum_p, cum_y = np.cumsum(p, axis=1)[:, :2], np.cumsum(onehot, axis=1)[:, :2]
    return {
        "logloss": float(-np.mean(np.log(p[np.arange(len(y)), y]))),
        "brier": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "rps": float(np.mean(np.sum((cum_p - cum_y) ** 2, axis=1) / 2)),
        "acc": float(np.mean(p.argmax(axis=1) == y)),
    }


def _binary_metrics(p: np.ndarray, y: np.ndarray) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"ou_logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "ou_acc": float(np.mean((p > 0.5) == y))}


def _bets(p_list, odds_list, win_list, edge_min, max_odds) -> dict:
    stake = profit = n_win = 0.0
    for p, o, w in zip(p_list, odds_list, win_list):
        ok = o.notna().to_numpy() & (o.to_numpy() <= max_odds) & (p * o.to_numpy() - 1 >= edge_min)
        stake += ok.sum()
        n_win += (ok & w).sum()
        profit += np.where(w[ok], o.to_numpy()[ok] - 1, -1).sum()
    return {"bets": int(stake), "hit": n_win / stake if stake else np.nan, "roi": profit / stake if stake else np.nan}


def evaluate(pred: pd.DataFrame, edge_min: float = 0.05, max_odds: float = 7.0) -> pd.DataFrame:
    y = result_label(pred)
    yo = ((pred.hg + pred.ag) > 2.5).to_numpy()
    has_mkt = pred[["mkt_h", "mkt_d", "mkt_a"]].notna().all(axis=1).to_numpy()
    has_ou = pred[["mkt_o25", "mkt_u25"]].notna().all(axis=1).to_numpy()
    use_mkt = has_mkt.any()
    use_ou = has_ou.any()
    s1 = has_mkt if use_mkt else np.ones(len(pred), bool)
    s2 = has_ou if use_ou else np.ones(len(pred), bool)

    rows = []
    names = MODEL_NAMES + (["market"] if use_mkt else [])
    for m in names:
        if m == "market":
            p = devig(pred.mkt_h, pred.mkt_d, pred.mkt_a)
            po = devig(pred.mkt_o25, pred.mkt_u25)[:, 0] if use_ou else None
        else:
            p = pred[[f"{m}_pH", f"{m}_pD", f"{m}_pA"]].to_numpy()
            po = pred[f"{m}_pO25"].to_numpy()
        r = {"model": MODEL_LABELS[m], "n": int(s1.sum()), **_prob_metrics(p[s1], y[s1])}
        if po is not None:
            r.update(_binary_metrics(po[s2], yo[s2]))
        if m != "market":
            r["score_hit"] = float(np.mean((pred[f"{m}_scoreH"] == pred.hg) & (pred[f"{m}_scoreA"] == pred.ag)))
            b1 = _bets([p[:, 0], p[:, 1], p[:, 2]], [pred.odds_h, pred.odds_d, pred.odds_a],
                       [y == 0, y == 1, y == 2], edge_min, max_odds)
            b2 = _bets([po, 1 - po], [pred.odds_o25, pred.odds_u25], [yo, ~yo], edge_min, max_odds)
            r.update({"1x2_bets": b1["bets"], "1x2_roi": b1["roi"], "ou_bets": b2["bets"], "ou_roi": b2["roi"]})
        rows.append(r)
    return pd.DataFrame(rows)


def calibration(pred: pd.DataFrame, model: str = "ensemble", bins: int = 10) -> pd.DataFrame:
    y = np.eye(3)[result_label(pred)].ravel()
    p = pred[[f"{model}_pH", f"{model}_pD", f"{model}_pA"]].to_numpy().ravel()
    edges = np.linspace(0, 1, bins + 1)
    b = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    df = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"),
                                                                        actual=("y", "mean"))
    df.index = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in df.index]
    return df


# ---------------------------------------------------------------- 主流程
def run_backtest(codes: list[str], test_seasons: int = 3, refit_days: int = 7, edge_min: float = 0.05,
                 max_odds: float = 7.0, refresh: bool = False) -> tuple[pd.DataFrame, str]:
    t0 = time.time()
    hist = load_history(codes, refresh)
    feats = build_features(hist)
    burn = burn_in_mask(feats)
    preds, last_xgb = [], None

    for code in codes:
        L = feats[feats.league == code]
        if L.empty:
            continue
        for s in season_order(L)[-test_seasons:]:
            tgt = L[L.season == s]
            start = tgt.date.min()
            pool = feats[(feats.date < start) & ~burn]
            if len(pool[pool.league == code]) < 200:
                print(f"[略過] {code} {s}: 訓練資料不足", file=sys.stderr)
                continue
            xgb = XGBModel().fit(pool)
            last_xgb = xgb
            res = predict_block(pool, hist[hist.league == code], tgt, refit_days, xgb_model=xgb)
            preds.append(res)
            print(f"[回測] {code} {s}: {len(tgt)} 場  ({time.time() - t0:.0f}s)", file=sys.stderr)

    pred = pd.concat(preds, ignore_index=True)
    report = build_report(pred, codes, test_seasons, edge_min, max_odds, last_xgb)
    return pred, report


def _fmt(df: pd.DataFrame) -> str:
    df = df.copy()
    for c in df.columns:
        if c in ("1x2_roi", "ou_roi", "acc", "ou_acc", "score_hit", "hit"):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:+.1%}" if "roi" in c else f"{v:.1%}")
        elif df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")
    return df.to_markdown(index=False)


def build_report(pred, codes, test_seasons, edge_min, max_odds, xgb: XGBModel | None) -> str:
    lines = [f"# 足球賽果預測系統 — 回測報告",
             f"產生時間：{datetime.now():%Y-%m-%d %H:%M}　｜　每個賽事最近 {test_seasons} 季（walk-forward，不偷看未來）",
             f"價值投注規則：edge = 模型機率 × 賠率 − 1 ≥ {edge_min:.0%}，賠率 ≤ {max_odds}，每注 1 單位，使用賽前市場平均賠率",
             "",
             "指標說明：logloss / brier / rps 越低越好；acc = 勝平負命中率；ou_* = 大小 2.5 球；"
             "score_hit = 最可能比分命中率；roi = 平注投資報酬率。「市場」= Pinnacle 收盤賠率去水後的隱含機率（極強基準）。",
             ""]
    lines += ["## 全部賽事合計", "", _fmt(evaluate(pred, edge_min, max_odds)), ""]
    for code in codes:
        sub = pred[pred.league == code]
        if sub.empty:
            continue
        seasons = ", ".join(sub.season.unique())
        lines += [f"## {LEAGUES[code].name}（{seasons}，{len(sub)} 場）", "", _fmt(evaluate(sub, edge_min, max_odds)), ""]
    lines += ["## 集成模型機率校準（預測機率 vs 實際發生頻率）", "", calibration(pred).round(3).to_markdown(), ""]
    if xgb is not None:
        lines += ["## XGBoost 最重要特徵（最後一次擬合）", "",
                  xgb.importance().round(4).to_frame("importance").to_markdown(), ""]
    return "\n".join(lines)


def save_backtest(pred: pd.DataFrame, report: str) -> tuple[str, str]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    md = REPORT_DIR / f"backtest_{stamp}.md"
    csv = REPORT_DIR / f"backtest_predictions_{stamp}.csv"
    md.write_text(report, encoding="utf-8")
    pred.to_csv(csv, index=False)
    return str(md), str(csv)
