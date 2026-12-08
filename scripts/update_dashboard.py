"""自動更新腳本：抓取最新賽果與未來賽程，重跑三模型並更新 docs/index.html。"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fpredict.config import LEAGUES
from fpredict.engine import add_market_and_value, burn_in_mask, dc_walk_forward
from fpredict.features import build_features
from fpredict.models.elo import EloGoalModel
from fpredict.predict import Predictor

DASHBOARD_HTML = ROOT / "docs" / "index.html"


def build_league_models(predictor: Predictor) -> dict:
    hist = predictor.hist
    feats = build_features(hist)
    pool = feats[~burn_in_mask(feats)]
    league_models = {}

    for code, lg in LEAGUES.items():
        h = hist[hist.league == code]
        if h.empty:
            continue
        _, dc = dc_walk_forward(h, h.tail(1), ref_date=h.date.max() + pd.Timedelta(days=1))
        elo_m = EloGoalModel().fit(pool[pool.league == code])

        latest_elo = {}
        for r in feats[feats.league == code].sort_values("date").itertuples():
            latest_elo[r.home] = float(r.elo_home)
            latest_elo[r.away] = float(r.elo_away)

        if lg.kind != "international":
            recent_h = h[h.season == h.season.iloc[-1]]
        else:
            recent_h = h[h.date >= h.date.max() - pd.Timedelta(days=3 * 365)]
        active_teams = sorted(set(recent_h.home) | set(recent_h.away))

        # 國際賽保留前 60 強＋常見亞洲隊伍以精簡網頁體積
        if code == "INT" and len(active_teams) > 65:
            must_keep = {"Taiwan", "Hong Kong", "China", "Japan", "South Korea", "Thailand", "Vietnam"}
            ranked = sorted(active_teams, key=lambda t: latest_elo.get(t, 1500.0), reverse=True)
            active_teams = sorted(set(ranked[:55]) | (set(active_teams) & must_keep))

        teams_data = {}
        for t in active_teams:
            att, dfn = dc.teams.get(t, dc.newcomer_prior)
            teams_data[t] = {
                "att": round(float(att), 4),
                "def": round(float(dfn), 4),
                "elo": round(float(latest_elo.get(t, 1500.0)), 1),
            }

        league_models[code] = {
            "name": lg.name,
            "kind": lg.kind,
            "dc": {
                "mu0": round(float(dc.mu0), 5),
                "home_adv": round(float(dc.home_adv), 5),
                "rho": round(float(dc.rho), 5),
            },
            "elo_reg": {
                "h_int": round(float(elo_m.home.intercept_), 5),
                "h_coef": [round(float(c), 5) for c in elo_m.home.coef_],
                "a_int": round(float(elo_m.away.intercept_), 5),
                "a_coef": [round(float(c), 5) for c in elo_m.away.coef_],
            },
            "teams": teams_data,
        }
    return league_models


def build_fixtures(predictor: Predictor, days: int = 7) -> list[dict]:
    fx = predictor.upcoming(days=days)
    if fx.empty:
        return []
    pred, _, _ = predictor.predict(fx)
    pred = add_market_and_value(pred)
    out = []
    for r in pred.itertuples():
        out.append({
            "date": str(r.date)[:10],
            "league": r.league,
            "home": r.home,
            "away": r.away,
            "pH": round(float(r.ensemble_pH), 4),
            "pD": round(float(r.ensemble_pD), 4),
            "pA": round(float(r.ensemble_pA), 4),
            "pO25": round(float(r.ensemble_pO25), 4),
            "xgH": round(float(r.ensemble_xgH), 2),
            "xgA": round(float(r.ensemble_xgA), 2),
            "score": f"{int(r.ensemble_scoreH)}-{int(r.ensemble_scoreA)}",
            "mktH": None if pd.isna(r.mkt_pH) else round(float(r.mkt_pH), 4),
            "mktD": None if pd.isna(r.mkt_pD) else round(float(r.mkt_pD), 4),
            "mktA": None if pd.isna(r.mkt_pA) else round(float(r.mkt_pA), 4),
            "oddsH": None if pd.isna(r.odds_h) else round(float(r.odds_h), 2),
            "oddsD": None if pd.isna(r.odds_d) else round(float(r.odds_d), 2),
            "oddsA": None if pd.isna(r.odds_a) else round(float(r.odds_a), 2),
            "oddsO25": None if pd.isna(r.odds_o25) else round(float(r.odds_o25), 2),
            "oddsU25": None if pd.isna(r.odds_u25) else round(float(r.odds_u25), 2),
            "pick": "" if pd.isna(r.value_pick) else str(r.value_pick),
            "pickOdds": None if pd.isna(r.value_odds) else round(float(r.value_odds), 2),
            "edge": None if pd.isna(r.value_edge) else round(float(r.value_edge), 4),
            "stake": None if pd.isna(r.value_stake) else round(float(r.value_stake), 4),
            "models": {
                "elo": [round(float(r.elo_pH), 3), round(float(r.elo_pD), 3), round(float(r.elo_pA), 3)],
                "dc": [round(float(r.dc_pH), 3), round(float(r.dc_pD), 3), round(float(r.dc_pA), 3)],
                "xgb": [round(float(r.xgb_pH), 3), round(float(r.xgb_pD), 3), round(float(r.xgb_pA), 3)],
            },
        })
    return out


def build_recent_results(predictor: Predictor, days: int = 3) -> list[dict]:
    hist = predictor.hist
    if hist.empty:
        return []
    club = hist[hist.league != "INT"]
    latest = club.date.max() if not club.empty else hist.date.max()
    cutoff = latest - pd.Timedelta(days=days)
    sub = hist[hist.date >= cutoff].sort_values(["date", "league", "home"], ascending=[False, True, True])
    out = []
    for r in sub.itertuples():
        mkt_h = None
        if pd.notna(r.mkt_h) and pd.notna(r.mkt_d) and pd.notna(r.mkt_a) and min(r.mkt_h, r.mkt_d, r.mkt_a) > 1.01:
            inv = [1.0 / r.mkt_h, 1.0 / r.mkt_d, 1.0 / r.mkt_a]
            mkt_h = round(inv[0] / sum(inv), 3)
        out.append({
            "date": str(r.date)[:10],
            "league": r.league,
            "home": r.home,
            "away": r.away,
            "hg": int(r.hg),
            "ag": int(r.ag),
            "mktH": mkt_h,
        })
    return out


def main() -> None:
    html = DASHBOARD_HTML.read_text(encoding="utf-8")
    m = re.search(r"const DATA = (\{.*?\});", html, flags=re.S)
    if not m:
        raise SystemExit("找不到 docs/index.html 中的 const DATA 區塊")
    old_data = json.loads(m.group(1))

    predictor = Predictor(list(LEAGUES), refresh=True)
    new_data = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "leagues": build_league_models(predictor),
        "fixtures": build_fixtures(predictor, days=7),
        "recent_results": build_recent_results(predictor, days=3),
        "backtest": old_data.get("backtest", {"overall": [], "calibration": []}),
    }

    payload = json.dumps(new_data, ensure_ascii=False)
    updated_html = html[:m.start(1)] + payload + html[m.end(1):]
    DASHBOARD_HTML.write_text(updated_html, encoding="utf-8")
    print(f"[完成] 已更新 {DASHBOARD_HTML}（未來賽程 {len(new_data['fixtures'])} 場）")


if __name__ == "__main__":
    main()
