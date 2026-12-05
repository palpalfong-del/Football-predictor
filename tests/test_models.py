import numpy as np
import pandas as pd
from scipy.optimize import approx_fprime

from fpredict.markets import devig, kelly_fraction, outcome_probs, over_prob, poisson_matrix
from fpredict.models.dixon_coles import DixonColes


def _synthetic(n_rounds=6, seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    strength = {t: s for t, s in zip(teams, np.linspace(-0.4, 0.4, 8))}
    rows, d = [], pd.Timestamp("2024-01-01")
    for r in range(n_rounds):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lam = np.exp(0.2 + 0.25 + strength[h] - strength[a])
                mu = np.exp(0.2 + strength[a] - strength[h])
                rows.append((d, h, a, rng.poisson(lam), rng.poisson(mu)))
            d += pd.Timedelta(days=1)
    df = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"])
    df["neutral"], df["importance_w"] = False, 1.0
    return df, strength


def test_markets_basic():
    m = poisson_matrix(1.5, 1.0)
    p = outcome_probs(m)
    assert abs(p.sum() - 1) < 1e-9 and p[0] > p[2]
    assert 0 < over_prob(m) < 1
    q = devig(np.array([2.0]), np.array([3.5]), np.array([4.0]))
    assert np.allclose(q.sum(), 1)
    assert np.isclose(kelly_fraction(0.6, 2.0), 0.2) and kelly_fraction(0.4, 2.0) == 0.0


def test_dixon_coles_recovers_strength():
    df, strength = _synthetic()
    dc = DixonColes(xi=0.0, l2=0.1).fit(df, df.date.max() + pd.Timedelta(days=1))
    est = dc.ratings_table().set_index("team").strength
    true = pd.Series(strength)
    assert np.corrcoef(est[true.index], true)[0, 1] > 0.85
    assert 0.1 < dc.home_adv < 0.45
    m = dc.score_matrix("T7", "T0")
    assert abs(m.sum() - 1) < 1e-9 and outcome_probs(m)[0] > 0.6


def test_dixon_coles_gradient():
    """解析梯度與數值梯度一致。"""
    df, _ = _synthetic(n_rounds=2)
    dc = DixonColes()
    captured = {}
    import scipy.optimize as so
    orig = so.minimize

    def spy(f, x0, **kw):
        captured["f"], captured["x0"] = f, x0
        return orig(f, x0, **kw)

    import fpredict.models.dixon_coles as mod
    mod.minimize = spy
    try:
        dc.fit(df, df.date.max())
    finally:
        mod.minimize = orig
    f, x0 = captured["f"], captured["x0"] + 0.05
    x0[-1] = -0.1
    num = approx_fprime(x0, lambda p: f(p)[0], 1e-6)
    assert np.allclose(num, f(x0)[1], rtol=1e-3, atol=1e-3)


def test_best_bet_recommendation():
    from fpredict.engine import add_market_and_value

    df = pd.DataFrame([
        {
            "ensemble_pH": 0.60, "ensemble_pD": 0.22, "ensemble_pA": 0.18, "ensemble_pO25": 0.52,
            "odds_h": 2.00, "odds_d": 3.50, "odds_a": 4.00, "odds_o25": 1.85, "odds_u25": 1.95,
            "mkt_h": 1.95, "mkt_d": 3.50, "mkt_a": 4.00, "mkt_o25": 1.85, "mkt_u25": 1.95,
        },
        {
            "ensemble_pH": 0.40, "ensemble_pD": 0.30, "ensemble_pA": 0.30, "ensemble_pO25": 0.45,
            "odds_h": np.nan, "odds_d": np.nan, "odds_a": np.nan, "odds_o25": np.nan, "odds_u25": np.nan,
            "mkt_h": np.nan, "mkt_d": np.nan, "mkt_a": np.nan, "mkt_o25": np.nan, "mkt_u25": np.nan,
        },
    ])
    out = add_market_and_value(df, edge_min=0.05)
    assert out.loc[0, "value_pick"] == "主勝"
    assert "主勝 @2.00" in out.loc[0, "best_bet"]
    assert "Edge +20.0%" in out.loc[0, "best_bet_reason"]
    assert out.loc[1, "value_pick"] == ""
    assert "小2.5" in out.loc[1, "best_bet"]
    assert "公平賠率" in out.loc[1, "best_bet_reason"]
