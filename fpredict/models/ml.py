"""機器學習模型：XGBoost 分類器（勝/平/負）+ 兩個 Poisson 迴歸（主/客進球）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

from ..features import feature_columns
from ..markets import poisson_matrices


def result_label(df: pd.DataFrame) -> np.ndarray:
    return np.where(df.hg > df.ag, 0, np.where(df.hg == df.ag, 1, 2))


class XGBModel:
    def __init__(self, seed: int = 42):
        common = dict(n_estimators=350, max_depth=3, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7,
                      min_child_weight=10, reg_lambda=2.0, random_state=seed, n_jobs=4, tree_method="hist")
        self.clf = XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss", **common)
        self.reg_h = XGBRegressor(objective="count:poisson", **common)
        self.reg_a = XGBRegressor(objective="count:poisson", **common)

    def fit(self, train: pd.DataFrame) -> "XGBModel":
        self.cols = feature_columns(train)
        x = train[self.cols].to_numpy(float)
        self.clf.fit(x, result_label(train))
        self.reg_h.fit(x, train.hg.to_numpy(float))
        self.reg_a.fit(x, train.ag.to_numpy(float))
        return self

    def predict(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """回傳 (1X2 機率 (n,3), 比分矩陣 (n,G,G))。"""
        x = df[self.cols].to_numpy(float)
        probs = self.clf.predict_proba(x)
        mats = poisson_matrices(self.reg_h.predict(x), self.reg_a.predict(x))
        return probs, mats

    def importance(self, top: int = 15) -> pd.Series:
        return pd.Series(self.clf.feature_importances_, index=self.cols).sort_values(ascending=False).head(top)
