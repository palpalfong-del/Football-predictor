"""賽前特徵工程（只使用比賽日之前的資訊，避免資料洩漏）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models.elo import compute_elo

ROLL_STATS = ["gf", "ga", "pts", "sotf", "sota"]


def _team_long(df: pd.DataFrame) -> pd.DataFrame:
    """每場比賽拆成兩列（主隊視角 / 客隊視角）。"""
    played = df.hg.notna()
    pts_h = np.where(df.hg > df.ag, 3, np.where(df.hg == df.ag, 1, 0)).astype(float)
    pts_a = np.where(df.hg < df.ag, 3, np.where(df.hg == df.ag, 1, 0)).astype(float)
    pts_h[~played], pts_a[~played] = np.nan, np.nan
    h = pd.DataFrame({"mid": df.index, "league": df.league, "date": df.date, "team": df.home, "is_home": 1,
                      "gf": df.hg, "ga": df.ag, "pts": pts_h, "sotf": df.hst, "sota": df.ast})
    a = pd.DataFrame({"mid": df.index, "league": df.league, "date": df.date, "team": df.away, "is_home": 0,
                      "gf": df.ag, "ga": df.hg, "pts": pts_a, "sotf": df.ast, "sota": df.hst})
    return pd.concat([h, a]).sort_values(["date", "mid", "is_home"], kind="stable").reset_index(drop=True)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """輸入統一格式資料（可包含未開賽的賽程列），回傳加上特徵欄位的 DataFrame。"""
    df = df.copy()
    df[["elo_home", "elo_away"]] = compute_elo(df)

    long = _team_long(df)
    g = long.groupby(["league", "team"], sort=False)
    feats = {}
    for n in (5, 10):
        for s in ROLL_STATS:
            feats[f"{s}_{n}"] = g[s].transform(lambda x, n=n: x.shift(1).rolling(n, min_periods=1).mean())
    for s in ("gf", "ga", "pts"):
        feats[f"{s}_ewm"] = g[s].transform(lambda x: x.shift(1).ewm(halflife=8, min_periods=1, ignore_na=True).mean())
    feats["n_played"] = g["gf"].transform(lambda x: x.shift(1).notna().cumsum())
    feats["rest_days"] = g["date"].transform(lambda x: x.diff().dt.days).clip(upper=30)
    gv = long.groupby(["league", "team", "is_home"], sort=False)
    for s in ("gf", "ga", "pts"):
        feats[f"{s}_venue5"] = gv[s].transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    f = pd.DataFrame(feats)
    f["mid"], f["is_home"] = long["mid"], long["is_home"]

    hf = f[f.is_home == 1].drop(columns="is_home").set_index("mid").add_prefix("h_")
    af = f[f.is_home == 0].drop(columns="is_home").set_index("mid").add_prefix("a_")
    df = df.join(hf).join(af)

    df["elo_diff"] = df.elo_home - df.elo_away
    for s in ("gf_10", "ga_10", "pts_10", "gf_ewm", "ga_ewm", "pts_ewm", "sotf_10"):
        df[f"d_{s}"] = df[f"h_{s}"] - df[f"a_{s}"]
    df["neutral_f"] = df.neutral.astype(float)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = ["elo_home", "elo_away", "elo_diff", "neutral_f", "importance"]
    cols += [c for c in df.columns if c.startswith(("h_", "a_", "d_"))]
    return cols
