"""資料下載、快取與統一格式化。

統一欄位：
  league, season, date, home, away, hg, ag, neutral, importance, importance_w,
  odds_h/d/a      可下注賠率（賽前市場平均，缺則用收盤平均）
  mkt_h/d/a       基準賠率（Pinnacle 收盤優先，代表「市場共識」）
  odds_o25/u25    大小球 2.5 可下注賠率
  mkt_o25/u25     大小球 2.5 基準賠率
  hs/as_/hst/ast  射門 / 射正（有的話）
"""
from __future__ import annotations

import io
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (DATA_DIR, EXTRA_FIRST_YEAR, FD_BASE, INT_FIRST_YEAR, INT_RESULTS_URL, LEAGUES,
                     MAIN_FIRST_SEASON, current_season_start, season_code)

COLUMNS = ["league", "season", "date", "home", "away", "hg", "ag", "neutral", "importance", "importance_w",
           "odds_h", "odds_d", "odds_a", "mkt_h", "mkt_d", "mkt_a",
           "odds_o25", "odds_u25", "mkt_o25", "mkt_u25", "hs", "as_", "hst", "ast"]


def _log(msg: str) -> None:
    print(msg, file=sys.stderr)


def _fetch(url: str, path: Path, max_age_hours: float | None = None) -> Path | None:
    """下載並快取；max_age_hours=None 代表永久快取（已結束的球季）。"""
    if path.exists() and (max_age_hours is None or time.time() - path.stat().st_mtime < max_age_hours * 3600):
        return path
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fpredict)"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data.strip() or data.lstrip()[:1] == b"<":
            raise ValueError("非 CSV 內容")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path
    except (urllib.error.URLError, ValueError, TimeoutError) as e:
        if path.exists():
            _log(f"[警告] 下載失敗，使用快取 {path.name}: {e}")
            return path
        _log(f"[略過] {url}: {e}")
        return None


def _read_csv(path: Path) -> pd.DataFrame:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(io.StringIO(raw.decode(enc)), on_bad_lines="skip", low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [str(c).strip() for c in df.columns]
    return df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]


def _first(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    out = pd.Series(np.nan, index=df.index, dtype=float)
    for c in cols:
        if c in df.columns:
            out = out.fillna(pd.to_numeric(df[c], errors="coerce"))
    return out


def _parse_dates(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype(str).str.strip(), dayfirst=True, format="mixed", errors="coerce")


def _odds_block(df: pd.DataFrame) -> dict[str, pd.Series]:
    o = {}
    for side, s in (("h", "H"), ("d", "D"), ("a", "A")):
        o[f"odds_{side}"] = _first(df, [f"Avg{s}", f"BbAv{s}", f"B365{s}", f"AvgC{s}", f"B365C{s}", f"PSC{s}"])
        o[f"mkt_{side}"] = _first(df, [f"PSC{s}", f"AvgC{s}", f"PS{s}", f"Avg{s}", f"BbAv{s}", f"B365{s}", f"B365C{s}"])
    for side, s in (("o25", ">2.5"), ("u25", "<2.5")):
        o[f"odds_{side}"] = _first(df, [f"Avg{s}", f"BbAv{s}", f"B365{s}", f"AvgC{s}", f"B365C{s}"])
        o[f"mkt_{side}"] = _first(df, [f"PC{s}", f"AvgC{s}", f"P{s}", f"Avg{s}", f"BbAv{s}", f"B365{s}"])
    return {k: v.where(v > 1.01) for k, v in o.items()}  # 0 或異常賠率視為缺值


def _finish(out: pd.DataFrame) -> pd.DataFrame:
    for c in COLUMNS:
        if c not in out.columns:
            out[c] = np.nan
    out = out[COLUMNS].copy()
    out["home"] = out["home"].astype(str).str.strip()
    out["away"] = out["away"].astype(str).str.strip()
    out = out.dropna(subset=["date"])
    out = out[(out.home != "nan") & (out.away != "nan") & (out.home != "") & (out.away != "")]
    return out


# ------------------------------------------------------------------ 五大聯賽
def _normalize_main(df: pd.DataFrame, code: str, season: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "league": code, "season": season, "date": _parse_dates(df["Date"]),
        "home": df.get("HomeTeam"), "away": df.get("AwayTeam"),
        "hg": _first(df, ["FTHG"]), "ag": _first(df, ["FTAG"]),
        "neutral": False, "importance": 1.0, "importance_w": 1.0,
        "hs": _first(df, ["HS"]), "as_": _first(df, ["AS"]), "hst": _first(df, ["HST"]), "ast": _first(df, ["AST"]),
        **_odds_block(df),
    })
    return _finish(out)


def load_main(code: str, refresh: bool = False) -> pd.DataFrame:
    cur = current_season_start()
    frames = []
    for y in range(MAIN_FIRST_SEASON, cur + 1):
        sc = season_code(y)
        path = DATA_DIR / "raw" / code / f"{sc}.csv"
        max_age = (0 if refresh else 12) if y == cur else None
        p = _fetch(f"{FD_BASE}/mmz4281/{sc}/{code}.csv", path, max_age)
        if p is None:
            continue
        df = _read_csv(p)
        if "HomeTeam" not in df.columns:
            continue
        frames.append(_normalize_main(df, code, f"{y}/{y + 1}"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


# ------------------------------------------------------------------ 中超 / 日職
def _normalize_extra(df: pd.DataFrame, code: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "league": code, "season": df.get("Season", pd.Series("", index=df.index)).astype(str).str.strip(),
        "date": _parse_dates(df["Date"]), "home": df.get("Home"), "away": df.get("Away"),
        "hg": _first(df, ["HG"]), "ag": _first(df, ["AG"]),
        "neutral": False, "importance": 1.0, "importance_w": 1.0,
        **_odds_block(df),
    })
    return _finish(out)


def load_extra(code: str, refresh: bool = False) -> pd.DataFrame:
    p = _fetch(f"{FD_BASE}/new/{code}.csv", DATA_DIR / "raw" / f"{code}.csv", 0 if refresh else 12)
    if p is None:
        return pd.DataFrame(columns=COLUMNS)
    raw = _read_csv(p)
    lg = LEAGUES[code]
    if lg.fd_league and "League" in raw.columns:
        raw = raw[raw["League"].astype(str).str.strip() == lg.fd_league]
    out = _normalize_extra(raw, code)
    return out[out.date.dt.year >= EXTRA_FIRST_YEAR]


# ------------------------------------------------------------------ 國際賽
def _int_importance(t: str) -> tuple[float, float]:
    """回傳 (Elo K 乘數, Dixon-Coles 權重)。參考 eloratings.net 的 K 值分級。"""
    t = t.lower()
    if t == "fifa world cup":
        return 1.0, 1.0
    if t == "friendly":
        return 1 / 3, 0.6
    if "qualification" in t:
        return 2 / 3, 1.0
    if any(k in t for k in ("euro", "copa américa", "african cup of nations", "afc asian cup", "gold cup",
                            "nations league", "confederations cup")):
        return 5 / 6, 1.0
    return 0.5, 0.8


def load_international(refresh: bool = False) -> pd.DataFrame:
    p = _fetch(INT_RESULTS_URL, DATA_DIR / "raw" / "international_results.csv", 0 if refresh else 12)
    if p is None:
        return pd.DataFrame(columns=COLUMNS)
    df = _read_csv(p)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df.date.dt.year >= INT_FIRST_YEAR]
    imp = df["tournament"].astype(str).map(_int_importance)
    out = pd.DataFrame({
        "league": "INT", "season": df.date.dt.year.astype(str), "date": df.date,
        "home": df.home_team, "away": df.away_team,
        "hg": pd.to_numeric(df.home_score, errors="coerce"), "ag": pd.to_numeric(df.away_score, errors="coerce"),
        "neutral": df.neutral.astype(str).str.upper().eq("TRUE"),
        "importance": imp.map(lambda v: v[0]), "importance_w": imp.map(lambda v: v[1]),
    })
    return _finish(out)


# ------------------------------------------------------------------ 公開介面
def load_history(codes: list[str], refresh: bool = False, include_unplayed: bool = False) -> pd.DataFrame:
    frames = []
    for code in codes:
        kind = LEAGUES[code].kind
        if kind == "main":
            df = load_main(code, refresh)
        elif kind == "extra":
            df = load_extra(code, refresh)
        else:
            df = load_international(refresh)
        _log(f"[資料] {code}: {df.hg.notna().sum()} 場已完賽")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    if not include_unplayed:
        df = df.dropna(subset=["hg", "ag"])
    df = df.sort_values(["date", "league", "home"], kind="stable").reset_index(drop=True)
    df["neutral"] = df["neutral"].astype(bool)
    return df


def load_fixtures(codes: list[str], history: pd.DataFrame, days: int = 10) -> pd.DataFrame:
    """未來賽程（含當前賠率）。來源：football-data fixtures.csv / new_league_fixtures.csv。"""
    today = pd.Timestamp(date.today())
    frames = []
    main_codes = [c for c in codes if LEAGUES[c].kind == "main"]
    extra_codes = [c for c in codes if LEAGUES[c].kind == "extra"]
    if main_codes:
        p = _fetch(f"{FD_BASE}/fixtures.csv", DATA_DIR / "raw" / "fixtures.csv", 3)
        if p is not None:
            fx = _read_csv(p)
            for code in main_codes:
                sub = fx[fx["Div"].astype(str).str.strip() == code]
                if len(sub):
                    s = history.loc[history.league == code, "season"]
                    frames.append(_normalize_main(sub, code, s.iloc[-1] if len(s) else ""))
    if extra_codes:
        p = _fetch(f"{FD_BASE}/new_league_fixtures.csv", DATA_DIR / "raw" / "new_league_fixtures.csv", 3)
        if p is not None:
            fx = _read_csv(p)
            for code in extra_codes:
                lg = LEAGUES[code]
                sub = fx[(fx["Country"].astype(str).str.strip() == lg.country)
                         & (fx["League"].astype(str).str.strip() == lg.fd_league)]
                if len(sub):
                    s = history.loc[history.league == code, "season"]
                    sub = sub.assign(Season=s.iloc[-1] if len(s) else "")
                    frames.append(_normalize_extra(sub, code))
    if "INT" in codes:  # martj42 偶爾會先登錄未來賽事（比分為 NA）
        raw = load_international()
        frames.append(raw[raw.hg.isna() & (raw.date >= today)])
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    fx = pd.concat(frames, ignore_index=True)
    fx["hg"], fx["ag"] = np.nan, np.nan
    fx = fx[(fx.date >= today - pd.Timedelta(days=1)) & (fx.date <= today + pd.Timedelta(days=days))]
    fx["neutral"] = fx["neutral"].astype(bool)
    return fx.sort_values(["date", "league"]).reset_index(drop=True)
