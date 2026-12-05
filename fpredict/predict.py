"""實際預測：未來賽程 / 指定對戰。"""
from __future__ import annotations

import difflib
import sys
from datetime import date, datetime

import numpy as np
import pandas as pd

from .config import LEAGUES, REPORT_DIR
from .data import COLUMNS, load_fixtures, load_history
from .engine import add_market_and_value, burn_in_mask, format_top_scores, predict_block
from .features import build_features
from .models.ml import XGBModel

# 常見暱稱 / 中文名 → 資料源名稱（可自行擴充）
ALIASES = {
    "spurs": "Tottenham", "熱刺": "Tottenham", "man utd": "Man United", "manchester united": "Man United",
    "曼聯": "Man United", "manchester city": "Man City", "曼城": "Man City", "阿仙奴": "Arsenal", "兵工廠": "Arsenal",
    "利物浦": "Liverpool", "車路士": "Chelsea", "切爾西": "Chelsea", "newcastle united": "Newcastle",
    "皇馬": "Real Madrid", "皇家馬德里": "Real Madrid", "巴塞": "Barcelona", "巴薩": "Barcelona", "barca": "Barcelona",
    "atletico madrid": "Ath Madrid", "馬體會": "Ath Madrid", "馬競": "Ath Madrid", "拜仁": "Bayern Munich",
    "bayern": "Bayern Munich", "多蒙特": "Dortmund", "多特蒙德": "Dortmund", "國際米蘭": "Inter", "國米": "Inter",
    "ac milan": "Milan", "AC米蘭": "Milan", "ac米蘭": "Milan", "祖雲達斯": "Juventus", "尤文": "Juventus",
    "psg": "Paris SG", "巴黎聖日耳門": "Paris SG", "大巴黎": "Paris SG",
    "阿根廷": "Argentina", "法國": "France", "巴西": "Brazil", "德國": "Germany", "英格蘭": "England",
    "西班牙": "Spain", "日本": "Japan", "南韓": "South Korea", "韓國": "South Korea", "中國": "China PR",
    "台灣": "Taiwan", "中華台北": "Taiwan", "香港": "Hong Kong", "葡萄牙": "Portugal", "荷蘭": "Netherlands",
}


class Predictor:
    """用全部歷史資料擬合模型，對任意未開賽比賽輸出預測。"""

    def __init__(self, codes: list[str], refresh: bool = False):
        self.codes = codes
        self.hist = load_history(codes, refresh)

    def teams(self, code: str, recent_only: bool = True) -> list[str]:
        h = self.hist[self.hist.league == code]
        if recent_only and LEAGUES[code].kind != "international":
            h = h[h.season == h.season.iloc[-1]]
        elif recent_only:
            h = h[h.date >= h.date.max() - pd.Timedelta(days=4 * 365)]
        return sorted(set(h.home) | set(h.away))

    def resolve_team(self, code: str, name: str) -> str:
        known = self.teams(code, recent_only=False)
        name = ALIASES.get(name.strip().lower(), name.strip())
        if name in known:
            return name
        low = {t.lower(): t for t in known}
        if name.lower() in low:
            return low[name.lower()]
        sub = [t for t in known if name.lower() in t.lower()]
        if len(sub) == 1:
            return sub[0]
        guess = difflib.get_close_matches(name, known, n=5, cutoff=0.5)
        raise SystemExit(f"找不到球隊「{name}」（{code}）。你是不是指：{', '.join(sub or guess) or '（無相近名稱）'}？"
                         f"\n可用 `python -m fpredict teams --league {code}` 查看完整名單。")

    def predict(self, fixtures: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
        today = pd.Timestamp(date.today())
        allrows = pd.concat([self.hist.assign(_fx=False), fixtures.assign(_fx=True)], ignore_index=True)
        allrows = allrows.sort_values(["date", "league"], kind="stable").reset_index(drop=True)
        allrows["neutral"] = allrows["neutral"].astype(bool)
        feats = build_features(allrows.drop(columns="_fx"))
        feats["_fx"] = allrows["_fx"].to_numpy()
        played = feats[~feats._fx]
        pool = played[~burn_in_mask(played)]
        print(f"[模型] 以 {len(pool)} 場比賽擬合 XGBoost ...", file=sys.stderr)
        xgb = XGBModel().fit(pool)

        outs, models, mats = [], {}, {}
        for code, tgt in feats[feats._fx].groupby("league", sort=False):
            res, mdl, mm = predict_block(pool, allrows[allrows.league == code].drop(columns="_fx"), tgt,
                                         ref_date=max(today, played.date.max() + pd.Timedelta(days=1)),
                                         keep_models=True, xgb_model=xgb)
            outs.append(res)
            models[code] = mdl
            for k, idx in enumerate(tgt.index):
                mats[idx] = mm["ensemble"][k]
        pred = pd.concat(outs).sort_values(["date", "league"])
        return pred, models, mats

    def upcoming(self, days: int = 10) -> pd.DataFrame:
        return load_fixtures(self.codes, self.hist, days)

    def single(self, code: str, home: str, away: str, neutral: bool = False, when: str | None = None) -> pd.DataFrame:
        row = {c: np.nan for c in COLUMNS}
        h = self.hist[self.hist.league == code]
        row.update(league=code, season=h.season.iloc[-1], date=pd.Timestamp(when or date.today()),
                   home=self.resolve_team(code, home), away=self.resolve_team(code, away), neutral=neutral,
                   importance=1.0, importance_w=1.0)
        return pd.DataFrame([row])


# ---------------------------------------------------------------- 輸出
def _pct(v) -> str:
    return "" if pd.isna(v) else f"{v:.0%}"


def fixtures_table(pred: pd.DataFrame, mats: dict) -> pd.DataFrame:
    t = pd.DataFrame({
        "日期": pred.date.dt.strftime("%m-%d"),
        "賽事": pred.league,
        "對戰": pred.home + " vs " + pred.away,
        "主/和/客": [f"{_pct(a)} / {_pct(b)} / {_pct(c)}" for a, b, c in
                   zip(pred.ensemble_pH, pred.ensemble_pD, pred.ensemble_pA)],
        "市場 主/和/客": [("" if pd.isna(a) else f"{_pct(a)} / {_pct(b)} / {_pct(c)}") for a, b, c in
                      zip(pred.mkt_pH, pred.mkt_pD, pred.mkt_pA)],
        "預期進球": [f"{a:.2f}-{b:.2f}" for a, b in zip(pred.ensemble_xgH, pred.ensemble_xgA)],
        "大2.5": pred.ensemble_pO25.map(_pct),
        "最可能比分": [format_top_scores(mats[i], 3) for i in pred.index],
        "價值投注": [("" if not p else f"{p} @{o:.2f} edge {e:+.0%} 注碼 {s:.1%}") for p, o, e, s in
                 zip(pred.value_pick, pred.value_odds, pred.value_edge, pred.value_stake)],
    })
    return t


def model_breakdown(pred: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in pred.iterrows():
        for m, label in (("elo", "Elo"), ("dc", "Dixon-Coles"), ("xgb", "XGBoost"), ("ensemble", "集成")):
            rows.append({"對戰": f"{r.home} vs {r.away}", "模型": label, "主勝": _pct(r[f"{m}_pH"]),
                         "和局": _pct(r[f"{m}_pD"]), "客勝": _pct(r[f"{m}_pA"]), "大2.5": _pct(r[f"{m}_pO25"]),
                         "預期進球": f"{r[f'{m}_xgH']:.2f}-{r[f'{m}_xgA']:.2f}",
                         "公平賠率(主/和/客)": f"{1 / r[f'{m}_pH']:.2f} / {1 / r[f'{m}_pD']:.2f} / {1 / r[f'{m}_pA']:.2f}"})
    return pd.DataFrame(rows)


def save_fixtures(pred: pd.DataFrame, table: pd.DataFrame) -> tuple[str, str]:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    md, csv = REPORT_DIR / f"fixtures_{stamp}.md", REPORT_DIR / f"fixtures_{stamp}.csv"
    md.write_text("# 未來賽程預測\n\n" + table.to_markdown(index=False) +
                  "\n\n> 機率為 Elo / Dixon-Coles / XGBoost 三模型集成；價值投注為 1/4 Kelly 建議注碼（佔資金比例）。"
                  "僅供研究，請理性看待。\n", encoding="utf-8")
    pred.to_csv(csv, index=False)
    return str(md), str(csv)


__all__ = ["Predictor", "fixtures_table", "model_breakdown", "save_fixtures", "add_market_and_value"]
