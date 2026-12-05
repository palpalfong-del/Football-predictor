"""Dixon-Coles (1997) 模型：球隊攻擊力 / 防守弱點 + 主場優勢 + 低比分修正 ρ + 時間衰減權重。

λ_home = exp(μ + h·(1-neutral) + att[home] + def[away])
λ_away = exp(μ + att[away] + def[home])
使用解析梯度 + L-BFGS，可以在回測中每週重新擬合。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from ..markets import MAX_GOALS


class DixonColes:
    def __init__(self, xi: float = 0.0019, l2: float = 2.0, newcomer_prior: tuple[float, float] = (-0.2, 0.15),
                 max_goals: int = MAX_GOALS):
        self.xi = xi                      # 每日時間衰減係數（半衰期 ≈ ln2/xi ≈ 365 天）
        self.l2 = l2                      # 球隊參數 L2 收縮
        self.newcomer_prior = newcomer_prior  # 升班馬 / 未見過球隊的先驗 (att, def)
        self.max_goals = max_goals
        self._warm: dict | None = None

    # ------------------------------------------------------------------ fit
    def fit(self, df: pd.DataFrame, ref_date: pd.Timestamp, newcomers: set | None = None) -> "DixonColes":
        df = df.dropna(subset=["hg", "ag"])
        teams = sorted(set(df.home) | set(df.away))
        idx = {t: i for i, t in enumerate(teams)}
        n = len(teams)
        hi = df.home.map(idx).to_numpy()
        ai = df.away.map(idx).to_numpy()
        x = df.hg.to_numpy(float)
        y = df.ag.to_numpy(float)
        hfac = 1.0 - df.neutral.astype(float).to_numpy()
        days = (ref_date - df.date).dt.days.to_numpy(float)
        w = np.exp(-self.xi * np.clip(days, 0, None)) * df.importance_w.to_numpy(float)

        newcomers = newcomers or set()
        c_att = np.array([self.newcomer_prior[0] if t in newcomers else 0.0 for t in teams])
        c_def = np.array([self.newcomer_prior[1] if t in newcomers else 0.0 for t in teams])

        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)
        l2 = self.l2

        def f(p):
            att, dfn = p[:n], p[n:2 * n]
            mu0, home, rho = p[2 * n], p[2 * n + 1], p[2 * n + 2]
            loglam = mu0 + home * hfac + att[hi] + dfn[ai]
            logmu = mu0 + att[ai] + dfn[hi]
            lam, mu = np.exp(loglam), np.exp(logmu)

            tau = np.ones_like(lam)
            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho
            tau = np.clip(tau, 1e-10, None)

            ll = w * (x * loglam - lam + y * logmu - mu + np.log(tau))
            pen = 0.5 * l2 * (np.sum((att - c_att) ** 2) + np.sum((dfn - c_def) ** 2))
            obj = -ll.sum() + pen

            dlam = np.zeros_like(lam)   # d tau / d log λ
            dmu = np.zeros_like(lam)    # d tau / d log μ
            drho = np.zeros_like(lam)   # d tau / d ρ
            dlam[m00] = -lam[m00] * mu[m00] * rho
            dmu[m00] = dlam[m00]
            drho[m00] = -lam[m00] * mu[m00]
            dlam[m01] = lam[m01] * rho
            drho[m01] = lam[m01]
            dmu[m10] = mu[m10] * rho
            drho[m10] = mu[m10]
            drho[m11] = -1.0

            g_l = w * (x - lam + dlam / tau)
            g_m = w * (y - mu + dmu / tau)
            g_att = np.bincount(hi, g_l, n) + np.bincount(ai, g_m, n)
            g_def = np.bincount(ai, g_l, n) + np.bincount(hi, g_m, n)
            grad = np.concatenate([
                -g_att + l2 * (att - c_att),
                -g_def + l2 * (dfn - c_def),
                [-(g_l.sum() + g_m.sum()), -(g_l * hfac).sum(), -(w * drho / tau).sum()],
            ])
            return obj, grad

        p0 = np.concatenate([c_att, c_def, [np.log(max(np.average(x + y, weights=w) / 2, 0.1)), 0.25, -0.05]])
        if self._warm:  # 熱啟動：沿用上次擬合的參數
            for t, k in idx.items():
                if t in self._warm["teams"]:
                    a, d = self._warm["teams"][t]
                    p0[k], p0[n + k] = a, d
            p0[2 * n:] = self._warm["globals"]
        bounds = [(None, None)] * (2 * n + 2) + [(-0.3, 0.3)]
        res = minimize(f, p0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 500})
        p = res.x
        self.teams = {t: (p[k], p[n + k]) for t, k in idx.items()}
        self.mu0, self.home_adv, self.rho = p[2 * n], p[2 * n + 1], p[2 * n + 2]
        self._warm = {"teams": self.teams, "globals": p[2 * n:].copy()}
        return self

    # -------------------------------------------------------------- predict
    def _team(self, t: str) -> tuple[float, float]:
        return self.teams.get(t, self.newcomer_prior)

    def expected_goals(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        ah, dh = self._team(home)
        aa, da = self._team(away)
        lam = np.exp(self.mu0 + self.home_adv * (0.0 if neutral else 1.0) + ah + da)
        mu = np.exp(self.mu0 + aa + dh)
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str, neutral: bool = False) -> np.ndarray:
        lam, mu = self.expected_goals(home, away, neutral)
        g = np.arange(self.max_goals + 1)
        m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
        r = self.rho
        m[0, 0] *= 1 - lam * mu * r
        m[0, 1] *= 1 + lam * r
        m[1, 0] *= 1 + mu * r
        m[1, 1] *= 1 - r
        m = np.clip(m, 0, None)
        return m / m.sum()

    def predict_matrices(self, df: pd.DataFrame) -> np.ndarray:
        return np.stack([self.score_matrix(r.home, r.away, bool(r.neutral)) for r in df.itertuples()])

    def ratings_table(self) -> pd.DataFrame:
        t = pd.DataFrame([(k, v[0], v[1]) for k, v in self.teams.items()], columns=["team", "attack", "defence_weakness"])
        t["strength"] = t.attack - t.defence_weakness
        return t.sort_values("strength", ascending=False).reset_index(drop=True)
