"""Elo 評分系統 + 由 Elo 差映射到進球期望值（Poisson 迴歸）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

from ..config import LEAGUES
from ..markets import poisson_matrices


def _margin_mult(gd: int) -> float:
    gd = abs(gd)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11.0 + gd) / 8.0


def compute_elo(df: pd.DataFrame) -> pd.DataFrame:
    """依時間順序計算每場賽前 Elo（不使用未來資訊）。

    - 主場優勢、淨勝球乘數（World Football Elo 做法）
    - 新球季開始時向平均回歸；升班馬取「上季離開球隊」的平均評分
    - 國際賽依賽事重要性調整 K 值，中立場不給主場優勢
    回傳與 df 同 index 的 elo_home / elo_away 欄位。
    """
    out_h = np.full(len(df), np.nan)
    out_a = np.full(len(df), np.nan)
    pos = {ix: k for k, ix in enumerate(df.index)}

    for code, g in df.groupby("league", sort=False):
        lg = LEAGUES[code]
        g = g.sort_values("date", kind="stable")
        init = 1500.0
        ratings: dict[str, float] = {}
        season_teams: dict[str, set] = {s: set(x.home) | set(x.away) for s, x in g.groupby("season")}
        prev_season, prev_teams = None, set()

        for row in g.itertuples():
            if row.season != prev_season and lg.kind != "international":
                teams_now = season_teams[row.season]
                if ratings:
                    mean = np.mean(list(ratings.values()))
                    for t in ratings:
                        ratings[t] = mean + (1 - lg.elo_regress) * (ratings[t] - mean)
                    departed = [ratings[t] for t in prev_teams - teams_now if t in ratings]
                    newcomer = np.mean(departed) if departed else mean - 50
                    for t in teams_now - set(ratings):
                        ratings[t] = newcomer
                prev_season, prev_teams = row.season, teams_now

            default = init if lg.kind != "international" else init - 100
            rh = ratings.setdefault(row.home, default)
            ra = ratings.setdefault(row.away, default)
            k = pos[row.Index]
            out_h[k], out_a[k] = rh, ra

            if np.isnan(row.hg) or np.isnan(row.ag):
                continue  # 未開賽
            ha = 0.0 if row.neutral else lg.elo_home_adv
            exp_h = 1.0 / (1.0 + 10 ** (-(rh + ha - ra) / 400.0))
            res = 1.0 if row.hg > row.ag else (0.5 if row.hg == row.ag else 0.0)
            delta = lg.elo_k * row.importance * _margin_mult(int(row.hg - row.ag)) * (res - exp_h)
            ratings[row.home] = rh + delta
            ratings[row.away] = ra - delta

    return pd.DataFrame({"elo_home": out_h, "elo_away": out_a}, index=df.index)


class EloGoalModel:
    """log λ_home = a + b·Δelo + c·neutral；log λ_away 同理，產生比分矩陣。"""

    def _x(self, df: pd.DataFrame) -> np.ndarray:
        d = (df["elo_home"] - df["elo_away"]).to_numpy() / 100.0
        return np.column_stack([d, df["neutral"].astype(float).to_numpy()])

    def fit(self, train: pd.DataFrame) -> "EloGoalModel":
        x = self._x(train)
        self.home = PoissonRegressor(alpha=1e-6, max_iter=500).fit(x, train["hg"])
        self.away = PoissonRegressor(alpha=1e-6, max_iter=500).fit(x, train["ag"])
        return self

    def predict_matrices(self, df: pd.DataFrame) -> np.ndarray:
        x = self._x(df)
        lam = self.home.predict(x)
        mu = self.away.predict(x)
        return poisson_matrices(lam, mu)
