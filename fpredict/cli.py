"""命令列介面：python -m fpredict <command>"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import LEAGUES, resolve_leagues

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)


def cmd_download(a):
    from .data import load_history
    df = load_history(resolve_leagues(a.leagues), refresh=a.refresh)
    print(df.groupby("league").agg(matches=("date", "size"), first=("date", "min"), last=("date", "max"),
                                   seasons=("season", "nunique")).to_string())


def cmd_backtest(a):
    from .backtest import run_backtest, save_backtest
    pred, report = run_backtest(resolve_leagues(a.leagues), a.seasons, a.refit_days, a.edge, a.max_odds, a.refresh)
    md, csv = save_backtest(pred, report)
    print(report)
    print(f"\n報告：{md}\n逐場預測：{csv}")


def cmd_fixtures(a):
    from .engine import add_market_and_value, daily_top_confidence
    from .predict import Predictor, fixtures_table, save_fixtures
    p = Predictor(resolve_leagues(a.leagues), a.refresh)
    fx = p.upcoming(a.days)
    if fx.empty:
        print(f"未來 {a.days} 天內沒有找到賽程（國際賽資料源通常不含未來賽程，可改用 predict 指令）。")
        return
    pred, _, mats = p.predict(fx)
    pred = add_market_and_value(pred, edge_min=a.edge, max_odds=a.max_odds, market_weight=a.market_weight)
    top5 = daily_top_confidence(pred, top_n=5)
    if not top5.empty:
        t5 = pd.DataFrame({
            "日期": pd.to_datetime(top5.date).dt.strftime("%m-%d"),
            "賽事": top5.league,
            "對戰": top5.home + " vs " + top5.away,
            "最有信心項目": top5.conf_pick,
            "模型信心": top5.conf_prob.map(lambda v: f"{v:.1%}"),
            "模型共識": top5.conf_agree.map(lambda v: f"{v}/3"),
            "賠率": top5.conf_odds.map(lambda v: "—" if pd.isna(v) else f"@{v:.2f}"),
        })
        print("\n🔥 每個賽日最有信心頭 5 場賽事：")
        print(t5.to_markdown(index=False))
        print()
    table = fixtures_table(pred, mats)
    if a.value_only:
        table = table[table["價值投注"] != ""]
    print(table.to_markdown(index=False))
    md, csv = save_fixtures(pred, table)
    print(f"\n已儲存：{md}\n        {csv}")


def cmd_predict(a):
    from .engine import add_market_and_value, format_top_scores
    from .predict import Predictor, model_breakdown
    code = resolve_leagues([a.league])[0]
    p = Predictor([code], a.refresh)
    row = p.single(code, a.home, a.away, a.neutral, a.date)
    if a.odds:
        row[["odds_h", "odds_d", "odds_a"]] = a.odds
        row[["mkt_h", "mkt_d", "mkt_a"]] = a.odds
    if a.ou_odds:
        row[["odds_o25", "odds_u25"]] = a.ou_odds
        row[["mkt_o25", "mkt_u25"]] = a.ou_odds
    pred, models, mats = p.predict(row)
    pred = add_market_and_value(pred, edge_min=a.edge, max_odds=a.max_odds, market_weight=a.market_weight)
    r = pred.iloc[0]
    print(f"\n{LEAGUES[code].name}：{r.home} vs {r.away}" + ("（中立場）" if a.neutral else ""))
    print(model_breakdown(pred).drop(columns="對戰").to_markdown(index=False))
    print(f"\n最可能比分（集成）：{format_top_scores(mats[pred.index[0]], 5)}")
    if a.odds:
        print(f"市場去水機率 主/和/客：{r.mkt_pH:.1%} / {r.mkt_pD:.1%} / {r.mkt_pA:.1%}")
    print(f"🎯 最值得投注：{r.best_bet}")
    print(f"   理由：{r.best_bet_reason}")


def cmd_teams(a):
    from .engine import dc_walk_forward
    from .predict import Predictor
    import numpy as np
    code = resolve_leagues([a.league])[0]
    p = Predictor([code], a.refresh)
    teams = p.teams(code)
    h = p.hist[p.hist.league == code]
    dummy = pd.DataFrame({"home": teams, "away": teams, "neutral": True, "season": h.season.iloc[-1],
                          "league": code, "date": h.date.max()})
    _, dc = dc_walk_forward(h, dummy, ref_date=h.date.max() + pd.Timedelta(days=1))
    tbl = dc.ratings_table()
    tbl = tbl[tbl.team.isin(teams)].reset_index(drop=True)
    tbl.index = np.arange(1, len(tbl) + 1)
    print(f"{LEAGUES[code].name} — Dixon-Coles 球隊實力（attack 越高越會進球，defence_weakness 越低防守越好）")
    print(tbl.head(a.top).round(3).to_markdown())


def cmd_results(a):
    from .data import load_history
    from .team_names import TEAM_ZH
    df = load_history(resolve_leagues(a.leagues), refresh=a.refresh)
    if df.empty:
        print("沒有找到賽果資料。")
        return
    cutoff = df.date.max() - pd.Timedelta(days=a.days)
    sub = df[df.date >= cutoff].sort_values(["date", "league", "home"], ascending=[False, True, True])
    if sub.empty:
        print(f"最近 {a.days} 天沒有已完賽紀錄。")
        return
    fmt_t = lambda t: f"{TEAM_ZH[t]} {t}" if t in TEAM_ZH else t
    tbl = pd.DataFrame({
        "日期": sub.date.dt.strftime("%m-%d"),
        "賽事": sub.league,
        "主隊": sub.home.map(fmt_t),
        "比分": sub.hg.astype(int).astype(str) + " - " + sub.ag.astype(int).astype(str),
        "客隊": sub.away.map(fmt_t),
        "賽果": [
            "主勝" if r.hg > r.ag else ("和局" if r.hg == r.ag else "客勝")
            for r in sub.itertuples()
        ],
        "大小2.5": ["大2.5" if (r.hg + r.ag) > 2.5 else "小2.5" for r in sub.itertuples()],
    })
    print(f"最近 {a.days} 日賽果（截至 {df.date.max():%Y-%m-%d}，共 {len(tbl)} 場）：")
    print(tbl.to_markdown(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fpredict", description="足球賽果預測系統")
    sub = ap.add_subparsers(dest="cmd", required=True)
    codes = ", ".join(LEAGUES) + "；群組：all, europe, asia, international"

    def common(p, leagues=True):
        if leagues:
            p.add_argument("-l", "--leagues", nargs="+", default=["all"], help=f"賽事代碼（{codes}）")
        p.add_argument("--refresh", action="store_true", help="強制重新下載最新資料")
        p.add_argument("--edge", type=float, default=0.05, help="價值投注最低 edge（預設 0.05）")
        p.add_argument("--max-odds", type=float, default=3.5, help="不考慮高於此賠率的冷門（預設 3.5）")
        p.add_argument("--market-weight", type=float, default=0.0, help="市場共識混合比例 0~0.9（預設 0）")

    p = sub.add_parser("download", help="下載 / 更新資料")
    p.add_argument("-l", "--leagues", nargs="+", default=["all"])
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("backtest", help="walk-forward 回測並與市場比較")
    common(p)
    p.add_argument("--seasons", type=int, default=3, help="每個賽事回測最近幾季（預設 3）")
    p.add_argument("--refit-days", type=int, default=7, help="Dixon-Coles 重新擬合間隔天數")
    p.set_defaults(fn=cmd_backtest)

    p = sub.add_parser("fixtures", help="預測未來賽程並找出價值投注")
    common(p)
    p.add_argument("--days", type=int, default=7, help="往後幾天（預設 7）")
    p.add_argument("--value-only", action="store_true", help="只顯示有價值投注的比賽")
    p.set_defaults(fn=cmd_fixtures)

    p = sub.add_parser("predict", help="預測指定對戰")
    common(p, leagues=False)
    p.add_argument("--league", required=True)
    p.add_argument("--home", required=True)
    p.add_argument("--away", required=True)
    p.add_argument("--neutral", action="store_true", help="中立場（國際賽常用）")
    p.add_argument("--date", help="比賽日期 YYYY-MM-DD（預設今天）")
    p.add_argument("--odds", type=float, nargs=3, metavar=("H", "D", "A"), help="勝平負賠率（用於找價值）")
    p.add_argument("--ou-odds", type=float, nargs=2, metavar=("OVER", "UNDER"), help="大小 2.5 球賠率")
    p.set_defaults(fn=cmd_predict)

    p = sub.add_parser("teams", help="列出球隊名稱與目前實力排名")
    p.add_argument("--league", required=True)
    p.add_argument("--top", type=int, default=40)
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(fn=cmd_teams)

    p = sub.add_parser("results", help="查看最近幾日已完賽賽果")
    p.add_argument("-l", "--leagues", nargs="+", default=["all"], help=f"賽事代碼（{codes}）")
    p.add_argument("--days", type=int, default=3, help="最近幾天（預設 3）")
    p.add_argument("--refresh", action="store_true")
    p.set_defaults(fn=cmd_results)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
