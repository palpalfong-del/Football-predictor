"""賽事與全域設定。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("FPREDICT_DATA", PROJECT_DIR / "data"))
REPORT_DIR = Path(os.environ.get("FPREDICT_REPORTS", PROJECT_DIR / "reports"))

FD_BASE = "https://www.football-data.co.uk"
INT_RESULTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"


@dataclass(frozen=True)
class League:
    code: str
    name: str
    kind: str  # "main" | "extra" | "international"
    country: str = ""
    fd_league: str = ""  # football-data "new leagues" 的 League 欄位名稱
    elo_k: float = 20.0
    elo_home_adv: float = 65.0
    elo_regress: float = 0.2  # 每季開始時評分向平均回歸的比例
    tags: tuple = field(default_factory=tuple)


LEAGUES: dict[str, League] = {
    "E0": League("E0", "英超 Premier League", "main", tags=("europe",)),
    "E1": League("E1", "英冠 Championship", "main", tags=("europe",)),
    "E2": League("E2", "英甲 League One", "main", tags=("europe",)),
    "E3": League("E3", "英乙 League Two", "main", tags=("europe",)),
    "SC0": League("SC0", "蘇超 Scottish Prem", "main", tags=("europe",)),
    "SP1": League("SP1", "西甲 La Liga", "main", tags=("europe",)),
    "SP2": League("SP2", "西乙 La Liga 2", "main", tags=("europe",)),
    "D1": League("D1", "德甲 Bundesliga", "main", tags=("europe",)),
    "D2": League("D2", "德乙 2. Bundesliga", "main", tags=("europe",)),
    "I1": League("I1", "意甲 Serie A", "main", tags=("europe",)),
    "I2": League("I2", "意乙 Serie B", "main", tags=("europe",)),
    "F1": League("F1", "法甲 Ligue 1", "main", tags=("europe",)),
    "RUS": League("RUS", "俄超 Premier League", "extra", country="Russia",
                  fd_league="Premier League", tags=("europe",)),
    "SWZ": League("SWZ", "瑞士超 Super League", "extra", country="Switzerland",
                  fd_league="Super League", tags=("europe",)),
    "SWE": League("SWE", "瑞典超 Allsvenskan", "extra", country="Sweden",
                  fd_league="Allsvenskan", tags=("europe",)),
    "CHN": League("CHN", "中超 Chinese Super League", "extra", country="China",
                  fd_league="Super League", tags=("asia",)),
    "JPN": League("JPN", "日職 J1 League", "extra", country="Japan",
                  fd_league="J1 League", tags=("asia",)),
    "INT": League("INT", "國際賽 International", "international",
                  elo_k=60.0, elo_home_adv=100.0, elo_regress=0.0, tags=("international",)),
}

LEAGUE_GROUPS = {
    "all": list(LEAGUES),
    "europe": ["E0", "E1", "E2", "E3", "SC0", "SP1", "SP2", "D1", "D2", "I1", "I2", "F1", "RUS", "SWZ", "SWE"],
    "top5": ["E0", "SP1", "D1", "I1", "F1"],
    "asia": ["CHN", "JPN"],
    "international": ["INT"],
}

# 歷史資料起始年份
MAIN_FIRST_SEASON = 2014        # 2014/15 球季起
EXTRA_FIRST_YEAR = 2014
INT_FIRST_YEAR = 1998


def resolve_leagues(items: list[str] | None) -> list[str]:
    if not items:
        return list(LEAGUES)
    out: list[str] = []
    for it in items:
        key = it.strip()
        if key.lower() in LEAGUE_GROUPS:
            out += LEAGUE_GROUPS[key.lower()]
        elif key.upper() in LEAGUES:
            out.append(key.upper())
        else:
            raise SystemExit(f"未知賽事代碼: {it}（可用: {', '.join(list(LEAGUES) + list(LEAGUE_GROUPS))}）")
    return list(dict.fromkeys(out))


def current_season_start(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"
