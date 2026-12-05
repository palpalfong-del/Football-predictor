"""比分機率矩陣 → 各種盤口機率；賠率 → 隱含機率、價值與 Kelly 注碼。"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

MAX_GOALS = 10


def poisson_matrix(lam: float, mu: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    """獨立 Poisson 比分矩陣 M[i, j] = P(主隊 i 球, 客隊 j 球)。"""
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam), poisson.pmf(g, mu))
    return m / m.sum()


def poisson_matrices(lam: np.ndarray, mu: np.ndarray, max_goals: int = MAX_GOALS) -> np.ndarray:
    """向量化版本，回傳 shape (n, G, G)。"""
    g = np.arange(max_goals + 1)
    ph = poisson.pmf(g[None, :], np.asarray(lam)[:, None])
    pa = poisson.pmf(g[None, :], np.asarray(mu)[:, None])
    m = ph[:, :, None] * pa[:, None, :]
    return m / m.sum(axis=(1, 2), keepdims=True)


def outcome_probs(m: np.ndarray) -> np.ndarray:
    """回傳 [主勝, 和, 客勝]；支援 (G,G) 或 (n,G,G)。"""
    m = np.asarray(m)
    g = m.shape[-1]
    i, j = np.indices((g, g))
    home = (m * (i > j)).sum(axis=(-2, -1))
    draw = (m * (i == j)).sum(axis=(-2, -1))
    away = (m * (i < j)).sum(axis=(-2, -1))
    return np.stack([home, draw, away], axis=-1)


def over_prob(m: np.ndarray, line: float = 2.5) -> np.ndarray:
    m = np.asarray(m)
    g = m.shape[-1]
    i, j = np.indices((g, g))
    return (m * ((i + j) > line)).sum(axis=(-2, -1))


def expected_goals(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(m)
    g = np.arange(m.shape[-1])
    return (m.sum(axis=-1) * g).sum(axis=-1), (m.sum(axis=-2) * g).sum(axis=-1)


def top_scores(m: np.ndarray, k: int = 3) -> list[tuple[str, float]]:
    flat = np.argsort(m, axis=None)[::-1][:k]
    g = m.shape[-1]
    return [(f"{f // g}-{f % g}", float(m.flat[f])) for f in flat]


def top_score_index(ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(n,G,G) → 每場最可能比分 (主, 客)。"""
    n, g, _ = ms.shape
    flat = ms.reshape(n, -1).argmax(axis=1)
    return flat // g, flat % g


def devig(*odds: np.ndarray) -> np.ndarray:
    """以比例法移除莊家抽水，回傳隱含機率 (n, k)。"""
    inv = np.stack([1.0 / np.asarray(o, dtype=float) for o in odds], axis=-1)
    return inv / inv.sum(axis=-1, keepdims=True)


def edge(p: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """期望值：p * odds - 1。"""
    return np.asarray(p) * np.asarray(odds) - 1.0


def kelly_fraction(p: np.ndarray, odds: np.ndarray) -> np.ndarray:
    p, odds = np.asarray(p, float), np.asarray(odds, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = (p * odds - 1.0) / (odds - 1.0)
    return np.clip(np.nan_to_num(f), 0.0, 1.0)
