# ⚽ 足球賽果預測系統 (fpredict)

以免費公開資料，結合 **統計模型 + 機器學習**，預測：

- 勝 / 平 / 負 機率
- 比分（完整比分機率矩陣、最可能比分）
- 大小球（2.5 球）、預期進球
- 與博彩賠率比較，找出 **價值投注**（edge + 1/4 Kelly 建議注碼）

支援賽事：英超 `E0`、西甲 `SP1`、德甲 `D1`、意甲 `I1`、法甲 `F1`、中超 `CHN`、日職 `JPN`、國際賽 `INT`
（群組：`europe`、`asia`、`international`、`all`）

## 系統架構

```mermaid
flowchart LR
  A["football-data.co.uk<br/>賽果 + 賠率"] --> D[data.py 下載/快取/統一格式]
  B["martj42 國際賽結果"] --> D
  D --> F["features.py<br/>Elo / 近況 / 射正 / 休息天數"]
  F --> M1[Elo + Poisson]
  D --> M2["Dixon-Coles<br/>時間衰減 + 低比分修正"]
  F --> M3["XGBoost<br/>勝平負 + 進球迴歸"]
  M1 --> E[集成 Ensemble<br/>比分矩陣]
  M2 --> E
  M3 --> E
  E --> O1[勝平負 / 比分 / 大小球]
  E --> O2[對比市場賠率 → 價值投注]
  E --> O3[walk-forward 回測報告]
```

| 模組 | 說明 |
|---|---|
| `fpredict/data.py` | 下載並快取 CSV，統一欄位；區分「可下注賠率」(賽前市場平均) 與「基準賠率」(Pinnacle 收盤) |
| `fpredict/features.py` | 只用賽前資訊的特徵：Elo、近 5/10 場進失球與積分、EWM、主客場分開近況、射正、休息天數 |
| `fpredict/models/elo.py` | Elo（主場優勢、淨勝球乘數、季初回歸、升班馬繼承降級隊評分、國際賽依賽事重要性調 K） + Poisson 迴歸將 Elo 差轉成進球期望 |
| `fpredict/models/dixon_coles.py` | Dixon-Coles：攻防參數 + 主場 + ρ 低比分修正 + 時間衰減 + L2 收縮（升班馬先驗），解析梯度可每週重擬 |
| `fpredict/models/ml.py` | XGBoost 多分類（勝平負）+ 兩個 `count:poisson` 迴歸（主/客進球 → 大小球、比分） |
| `fpredict/engine.py` | 模型整合、集成、去水、edge 與 Kelly |
| `fpredict/backtest.py` | Walk-forward 回測：logloss / Brier / RPS / 命中率 / 大小球 / 比分命中 / 平注 ROI / 校準表 |
| `fpredict/predict.py` | 未來賽程與指定對戰預測 |

## 安裝

```bash
cd football-predictor
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
source .venv/bin/activate
```

## 使用

```bash
# 1) 下載 / 更新資料（自動快取在 data/，當季資料每 12 小時更新）
python -m fpredict download

# 2) 回測：每個賽事最近 3 季，逐季重訓 ML、每週重擬 Dixon-Coles，與市場比較
python -m fpredict backtest -l all --seasons 3

# 3) 預測未來 7 天賽程（含當前賠率與價值投注）
python -m fpredict fixtures -l europe asia --days 7
python -m fpredict fixtures -l E0 --value-only --edge 0.08

# 4) 指定對戰（可輸入賠率找價值）
python -m fpredict predict --league E0 --home Arsenal --away "Man City" --odds 2.6 3.4 2.7 --ou-odds 1.9 1.95
python -m fpredict predict --league INT --home Argentina --away France --neutral

# 5) 查球隊名稱與 Dixon-Coles 實力排名
python -m fpredict teams --league SP1
```

報告輸出在 `reports/`（Markdown + 逐場 CSV）。

## 方法重點

- **不偷看未來**：特徵只使用比賽日前的結果；ML 模型每季用「季前所有資料」重訓；Dixon-Coles 每 7 天只用之前的比賽重擬。
- **市場基準**：Pinnacle 收盤賠率去水後的機率是極強的基準。模型 logloss 接近市場已屬不易，穩定贏過市場非常困難。
- **價值投注**：edge = p × 賠率 − 1；回測使用「賽前市場平均賠率」而非最佳賠率，較保守。中超/日職只有收盤賠率，國際賽無賠率（只評估預測準度）。
- **集成**：三模型 1X2 機率平均；比分矩陣平均後推導大小球與比分。

## 已知限制 / 延伸方向

- K 聯賽等其他亞洲聯賽無免費且含賠率的穩定來源；可在 `data.py` 加入新的 loader（統一欄位即可）。
- 尚未納入：傷停/陣容、xG（可接 Understat/FBref）、天氣、轉會；盃賽與歐戰未納入俱樂部模型。
- 集成權重目前是等權，可依回測 logloss 做 stacking；亦可對 XGBoost 做機率校準（isotonic）。
- 價值投注結果有大量雜訊，建議至少數千注樣本再下結論。

> ⚠️ 本專案僅供研究與學習，不構成任何投注建議。
