#!/usr/bin/env python3
"""
Random Forest demand forecasting --> single-phase BO (10 trials).
- Drops: id, processed, Product ID
- Categorical OHE: ["Store ID","category","region","Weather Condition","seasonality"]
- Engineered features: "Sold Percentage","Revenue","Is Discounted","Stock Change","Recency Weight"
- Winsorization at [0.01, 0.99] + StandardScaler for numeric
- Exponential time-decay weights: w_i = exp(-lambda * (r_i - 1)), r_i in [0,1]
- One Bayesian optimisation (MAX_EVALS=10 by default), 5-fold rolling-origin CV, MAE objective
- 1.5-year sliding window (~548 days) from max(date)
- Logs scaler means/stds used on train split (scaler_params_rf.json)
- Registers model to MLflow model registry with *_1 names
"""

import os
import json
import logging
import random
from datetime import datetime, timedelta
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression, f_regression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK # type: ignore

# Configuration
DB_URL = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
TABLE_NAME = os.getenv("TABLE_NAME", "RetailData")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "Demand_Forecasting_RF_Regression_1")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "Demand_Forecasting_RF_Model_1")

TEST_FRACTION = float(os.getenv("TEST_FRACTION", "0.2"))
CV_GAP        = int(os.getenv("CV_GAP", "1"))
MAX_EVALS     = int(os.getenv("MAX_EVALS", "10"))

# Sliding window (days): 1.5 years ≈ 548 days
SLIDING_WINDOW_DAYS = int(os.getenv("SLIDING_WINDOW_DAYS", "548"))

# Speed / tuning knobs
FAST_MODE          = int(os.getenv("FAST_MODE", "0"))
TUNE_SUBSET_FRAC   = float(os.getenv("TUNE_SUBSET_FRAC", "1.0"))
TUNE_N_SPLITS      = int(os.getenv("TUNE_N_SPLITS", "5"))
USE_EXTRATREES_FOR_TUNING = int(os.getenv("USE_EXTRATREES_FOR_TUNING", "0"))

# Ranges for tuning
N_EST_RANGE        = tuple(map(int,   os.getenv("N_EST_RANGE", "200,800").split(",")))
MAX_SAMPLES_RANGE  = tuple(map(float, os.getenv("MAX_SAMPLES_RANGE", "0.6,1.0").split(",")))

# Rare-category bucketing for OHE
OHE_MIN_FREQ_ENV = os.getenv("OHE_MIN_FREQ", "")
if OHE_MIN_FREQ_ENV.strip().lower() in {"", "none", "null"}:
    OHE_MIN_FREQ = None
else:
    OHE_MIN_FREQ = float(OHE_MIN_FREQ_ENV)

# MLflow chatter controls
DISABLE_SKLEARN_AUTOLOG = int(os.getenv("DISABLE_SKLEARN_AUTOLOG", "1"))
LOG_TRIALS_TO_MLFLOW    = int(os.getenv("LOG_TRIALS_TO_MLFLOW", "1"))

# Search space (tuning-time ranges)
MAX_FEATURES_OPTIONS = ["sqrt", "log2", 0.4, 0.6, 0.8]
SPACE = {
    "n_estimators": hp.quniform("n_estimators", N_EST_RANGE[0], N_EST_RANGE[1], 50),
    "max_depth": hp.choice("max_depth", [None, hp.quniform("max_depth_int", 8, 16, 1)]),
    "min_samples_split": hp.quniform("min_samples_split", 2, 8, 1),
    "min_samples_leaf":  hp.quniform("min_samples_leaf",  1, 5, 1),
    "max_features": hp.choice("max_features", list(range(len(MAX_FEATURES_OPTIONS)))),
    "max_samples": hp.quniform("max_samples", MAX_SAMPLES_RANGE[0], MAX_SAMPLES_RANGE[1], 0.05),
    "lambda_decay": hp.uniform("lambda_decay", 1.0, 3.0),
}

ENGINEERED_NUMERIC = [
    "date_ordinal", "dayofweek", "month", "week",
    "Recency Weight", "Sold Percentage", "Revenue", "Is Discounted", "Stock Change"
]

logging.getLogger("mlflow").setLevel(logging.WARNING)

# Utilities
def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0, 1e-8, denom)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))

# Builds leak-free, target-agnostic features using only X.
# Adds:
#   - date_ordinal, dayofweek, month, week
#   - "Recency Weight" in [0,1] : r_i = (t_i - t_min)/(t_max - t_min)
#   - "Sold Percentage", "Revenue", "Is Discounted", "Stock Change"
class FeatureBuilder(BaseEstimator, TransformerMixin):

    def __init__(self, date_col: str = "date"):
        self.date_col = date_col
        self._dmin_ = None
        self._dmax_ = None

    def fit(self, X: pd.DataFrame, y=None):
        if self.date_col in X:
            d = pd.to_datetime(X[self.date_col], errors="coerce")
            if d.notna().any():
                self._dmin_, self._dmax_ = d.min(), d.max()
        return self

    def transform(self, X: pd.DataFrame):
        X = X.copy()
        if self.date_col in X:
            d = pd.to_datetime(X[self.date_col], errors="coerce")
            X["date_ordinal"] = d.map(pd.Timestamp.toordinal)
            X["dayofweek"] = d.dt.dayofweek
            X["month"] = d.dt.month
            try:
                iso = d.dt.isocalendar()
                X["week"] = iso.week.astype("Int64").astype(float)
            except Exception:
                X["week"] = d.dt.week.astype(float)

            if self._dmin_ is not None and self._dmax_ is not None and self._dmax_ > self._dmin_:
                X["Recency Weight"] = (d - self._dmin_).dt.total_seconds() / (self._dmax_ - self._dmin_).total_seconds()
            else:
                X["Recency Weight"] = 0.0

        if {"Units Sold", "Units Ordered"} <= set(X.columns):
            denom = X["Units Ordered"].replace(0, np.nan)
            X["Sold Percentage"] = (X["Units Sold"] / denom).fillna(0.0) * 100.0

        if {"Units Sold", "price"} <= set(X.columns):
            X["Revenue"] = X["Units Sold"] * X["price"]

        if "discount" in X:
            X["Is Discounted"] = (X["discount"] > 0).astype(int)

        if {"Inventory Level", "Units Sold"} <= set(X.columns):
            X["Stock Change"] = X["Inventory Level"] - X["Units Sold"]

        return X

class QuantileClipper(BaseEstimator, TransformerMixin):
    """Fit per-column low/high quantiles on training data; clip on transform (Winsorization [0.01,0.99])."""
    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper
        self.q_low_ = None
        self.q_high_ = None

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.q_low_ = np.nanquantile(X, self.lower, axis=0)
        self.q_high_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.q_low_, self.q_high_)

class SafeSelectKBest(SelectKBest):
    def fit(self, X, y):
        k = self.k
        if isinstance(k, int) and k > X.shape[1]:
            self.k = "all"
        out = super().fit(X, y)
        self.k = k
        return out

def expanding_time_series_splits(n_samples: int, n_splits: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    fold_sizes = np.full(n_splits, max(1, n_samples // (n_splits + 1)))
    idx = np.arange(n_samples)
    splits = []
    for i in range(n_splits):
        train_end = fold_sizes[:i+1].sum()
        val_end = min(train_end + fold_sizes[i], n_samples)
        tr, va = idx[:train_end], idx[train_end:val_end]
        if len(va) == 0:
            break
        splits.append((tr, va))
    return splits

# Data
def load_data() -> pd.DataFrame:
    engine = create_engine(DB_URL)
    df = pd.read_sql(f'SELECT * FROM "{TABLE_NAME}"', engine)
    if df.empty:
        raise ValueError(f"No data loaded from {TABLE_NAME}.")
    df = df.drop(columns=[c for c in ["id", "processed", "Product ID"] if c in df.columns], errors="ignore")
    # Sliding window of ~1.5 years from max date (if date present)
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        if d.notna().any() and SLIDING_WINDOW_DAYS > 0:
            cutoff = d.max() - timedelta(days=SLIDING_WINDOW_DAYS)
            df = df.loc[d >= cutoff].reset_index(drop=True)
    return df

def prepare_features(df: pd.DataFrame):
    if "demand" not in df:
        raise ValueError("Column 'demand' missing.")
    y = df["demand"].astype(float)
    X_raw = df.drop(columns=["demand"])

    categorical_cols = [c for c in ["Store ID", "category", "region", "Weather Condition", "seasonality"] if c in X_raw]
    for c in categorical_cols:
        X_raw[c] = X_raw[c].astype("string")

    numeric_candidates = ["Inventory Level", "Units Sold", "Units Ordered", "price", "discount", "Competitor Pricing"]
    numeric_cols = [c for c in numeric_candidates if c in X_raw]

    tags = {}
    if "date" in X_raw:
        d = pd.to_datetime(X_raw["date"], errors="coerce")
        if d.notna().any():
            tags["data_min_date"] = str(d.min().date())
            tags["data_max_date"] = str(d.max().date())

    return X_raw, y, tags, numeric_cols, categorical_cols

# Modeling
def _make_ohe():
    if OHE_MIN_FREQ is None:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)
    mf = OHE_MIN_FREQ
    if isinstance(mf, float):
        mf = min(max(mf, 1e-6), 0.999999)
    elif isinstance(mf, (int, np.integer)):
        mf = max(int(mf), 1)
    try:
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=mf, sparse=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(numeric_cols: List[str], categorical_cols: List[str]) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper(0.01, 0.99)),
        ("scale", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", _make_ohe()),
    ])
    return ColumnTransformer(
        [
            ("num", num_pipe, numeric_cols + ENGINEERED_NUMERIC),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

def build_pipeline_rf(rf_params: Dict,
                      numeric_cols: List[str],
                      categorical_cols: List[str]) -> Pipeline:
    pre = build_preprocessor(numeric_cols, categorical_cols)
    to32 = FunctionTransformer(lambda X: X.astype(np.float32), accept_sparse=False)
    rf = RandomForestRegressor(
        n_estimators=rf_params["n_estimators"],
        max_depth=rf_params["max_depth"],
        min_samples_split=rf_params["min_samples_split"],
        min_samples_leaf=rf_params["min_samples_leaf"],
        max_features=rf_params["max_features"],
        bootstrap=True,
        oob_score=True,
        max_samples=rf_params.get("max_samples", None),
        n_jobs=-1,
    )
    return Pipeline([
        ("feat", FeatureBuilder(date_col="date")),
        ("pre", pre),
        ("to32", to32),
        ("rf", rf),
    ])


def build_pipeline_extratrees(et_params: Dict,
                              numeric_cols: List[str],
                              categorical_cols: List[str]) -> Pipeline:
    pre = build_preprocessor(numeric_cols, categorical_cols)
    to32 = FunctionTransformer(lambda X: X.astype(np.float32), accept_sparse=False)
    et = ExtraTreesRegressor(
        n_estimators=et_params["n_estimators"],
        max_depth=et_params["max_depth"],
        min_samples_split=et_params["min_samples_split"],
        min_samples_leaf=et_params["min_samples_leaf"],
        max_features=et_params["max_features"],
        bootstrap=False,
        n_jobs=-1,
    )

    return Pipeline([
        ("feat", FeatureBuilder(date_col="date")),
        ("pre", pre),
        ("to32", to32),
        ("rf", et),
    ])



def _params_from_best(best: Dict) -> Dict:
    max_depth = [None, int(best.get("max_depth_int", 0))][best["max_depth"]]
    return {
        "n_estimators": int(best["n_estimators"]),
        "max_depth": max_depth,
        "min_samples_split": int(best["min_samples_split"]),
        "min_samples_leaf": int(best["min_samples_leaf"]),
        "max_features": MAX_FEATURES_OPTIONS[int(best["max_features"])],
        "max_samples": float(best["max_samples"]),
        "lambda_decay": float(best.get("lambda_decay", 3.0)),
    }

def make_tuning_subset(X: pd.DataFrame, y: pd.Series, frac: float):
    if frac >= 0.999:
        return X, y
    n = len(X)
    m = max(300, int(n * frac))
    idx = np.linspace(0, n - 1, m, dtype=int)
    return X.iloc[idx].copy(), y.iloc[idx].copy()

def _cv_mae_with_lambda(model_params: Dict, X: pd.DataFrame, y: pd.Series,
                        numeric_cols: List[str], categorical_cols: List[str],
                        n_splits: int, gap: int, use_extratrees: bool,
                        lambda_decay: float) -> float:
    # Ensure Recency Weight exists!
    if "Recency Weight" not in X.columns and "date" in X.columns:
        fb = FeatureBuilder(date_col="date")
        fb.fit(X)
        X = fb.transform(X)

    r = np.clip(X.get("Recency Weight", 1.0).astype(float).values, 0.0, 1.0)
    sample_weights_full = np.exp(lambda_decay * (r - 1.0))

    maes = []
    splits = expanding_time_series_splits(len(X), n_splits=n_splits)
    for (tr, va) in splits:
        if gap > 0 and len(tr) > gap:
            tr = tr[:-gap]

        model = (
            build_pipeline_extratrees(model_params, numeric_cols, categorical_cols)
            if use_extratrees else
            build_pipeline_rf(model_params, numeric_cols, categorical_cols)
        )
        sw = sample_weights_full[tr]
        model.fit(X.iloc[tr], y.iloc[tr], rf__sample_weight=sw)
        preds = model.predict(X.iloc[va])
        maes.append(mean_absolute_error(y.iloc[va], preds))

    return float(np.mean(maes)) if maes else np.nan

def _objective(space, X, y, numeric_cols, categorical_cols, n_splits, use_extratrees):
    params = {
        "n_estimators": int(space["n_estimators"]),
        "max_depth": None if space["max_depth"] is None else int(space["max_depth"]),
        "min_samples_split": int(space["min_samples_split"]),
        "min_samples_leaf": int(space["min_samples_leaf"]),
        "max_features": MAX_FEATURES_OPTIONS[int(space["max_features"])],
        "max_samples": float(space["max_samples"]),
    }
    LAMBDA = float(space.get("lambda_decay", 3.0))

    if LOG_TRIALS_TO_MLFLOW:
        with mlflow.start_run(nested=True):
            mlflow.log_params({**params, "lambda_decay": LAMBDA})
            score = _cv_mae_with_lambda(
                params, X, y, numeric_cols, categorical_cols,
                n_splits=n_splits, gap=CV_GAP,
                use_extratrees=use_extratrees, lambda_decay=LAMBDA
            )
            mlflow.log_metric("cv_mae", score)
    else:
        score = _cv_mae_with_lambda(
            params, X, y, numeric_cols, categorical_cols,
            n_splits=n_splits, gap=CV_GAP,
            use_extratrees=use_extratrees, lambda_decay=LAMBDA
        )
    return {"loss": score, "status": STATUS_OK}


def optimize_hyperparams_once(X, y, numeric_cols, categorical_cols,
                              max_evals: int, n_splits: int,
                              use_extratrees: bool) -> Dict:
    trials = Trials()
    best = fmin(
        fn=lambda sp: _objective(sp, X, y, numeric_cols, categorical_cols, n_splits, use_extratrees),
        space=SPACE,
        algo=tpe.suggest,
        max_evals=max_evals,
        trials=trials,
    )
    return _params_from_best(best)


def evaluate_and_log(model: Pipeline,
                     X_train: pd.DataFrame, y_train: pd.Series,
                     X_test: pd.DataFrame, y_test: pd.Series,
                     segment_cols: List[str]) -> Dict[str, float]:
    yhat_tr = model.predict(X_train)
    yhat_te = model.predict(X_test)

    metrics = {
        "train_mae": mean_absolute_error(y_train, yhat_tr),
        "train_smape": smape(y_train.values, yhat_tr),
        "test_mae": mean_absolute_error(y_test, yhat_te),
        "test_smape": smape(y_test.values, yhat_te),
    }

    try:
        oob = model.named_steps["rf"].oob_score_
        if oob is not None:
            metrics["oob_score"] = float(oob)
    except Exception:
        pass

    mlflow.log_metrics(metrics)

    try:
        pre = model.named_steps["pre"]
        rf = model.named_steps["rf"]
        feat_names = list(map(str, pre.get_feature_names_out()))
        importances = rf.feature_importances_.tolist()
        if len(importances) == len(feat_names):
            imp = dict(sorted(zip(feat_names, importances), key=lambda kv: kv[1], reverse=True))
            mlflow.log_dict(imp, "feature_importances.json")
            mlflow.log_text("\n".join(feat_names), "final_features.txt")
        else:
            mlflow.log_text(
                f"Name/importance length mismatch: {len(feat_names)} vs {len(importances)}",
                "debug_feature_names.txt"
            )
    except Exception as e:
        mlflow.log_text(f"Failed to extract feature names: {repr(e)}", "debug_feature_names.txt")

    # Per segment evaluation
    try:
        seg_frames = []
        for col in segment_cols:
            if col in X_test.columns:
                df_seg = pd.DataFrame({
                    col: X_test[col].astype("string"),
                    "y_true": y_test.values,
                    "y_pred": yhat_te
                })
                g = df_seg.groupby(col, dropna=False)
                seg = g.apply(lambda s: pd.Series({
                    "mae": mean_absolute_error(s["y_true"], s["y_pred"]),
                    "smape": smape(s["y_true"].values, s["y_pred"].values),
                    "count": len(s)
                })).reset_index()
                seg["segment_col"] = col
                seg_frames.append(seg)
        if seg_frames:
            seg_all = pd.concat(seg_frames, axis=0, ignore_index=True)
            seg_all = seg_all[["segment_col", seg_all.columns[0], "count", "mae", "smape"]]
            seg_all = seg_all.rename(columns={seg_all.columns[1]: "segment_value"}).sort_values(["segment_col", "mae"])
            mlflow.log_text(seg_all.to_csv(index=False), "per_segment_metrics.csv")
    except Exception:
        pass

    return metrics

#  RF training with time-decay weights + single-phase BO:
# 1) Split by calendar: last 3 months = holdout; preceding ~1.5 years = train window.
# 2) Tune on TRAIN (rolling-origin CV), then refit on TRAIN to evaluate HOLDOUT → log test_mae.
# 3) FINAL REFIT on FULL WINDOW (TRAIN + HOLDOUT) for deployment.

def train_and_log(X_raw: pd.DataFrame, y: pd.Series,
                  numeric_cols: List[str], categorical_cols: List[str],
                  dataset_tags: Dict[str, str]):

    # Chronological setup 
    if "date" not in X_raw.columns:
        raise ValueError("Expected a 'date' column for calendar holdout split.")
    d_all = pd.to_datetime(X_raw["date"], errors="coerce")
    if not d_all.notna().any():
        raise ValueError("No valid dates found in 'date' column.")
    max_d = d_all.max()

    holdout_start = (max_d - pd.DateOffset(months=3)).normalize()
    win_start = (holdout_start - pd.Timedelta(days=SLIDING_WINDOW_DAYS)).normalize()

    # train window 
    train_mask = (d_all >= win_start) & (d_all < holdout_start) 
    # 3-month holdout
    hold_mask  = (d_all >= holdout_start)     
    # full window (train+holdout)
    full_mask  = (d_all >= win_start)

    # Guards
    if train_mask.sum() < 200:
        raise ValueError(f"Training window too small: {train_mask.sum()} rows "
                         f"(win_start={win_start.date()}, holdout_start={holdout_start.date()}, max={max_d.date()}).")
    if hold_mask.sum() < 50:
        raise ValueError(f"Holdout window too small: {hold_mask.sum()} rows "
                         f"(holdout_start={holdout_start.date()}, max={max_d.date()}).")

    # Slices
    X_train_base, y_train_base = X_raw.loc[train_mask].copy(), y.loc[train_mask].copy()
    X_hold_base,  y_hold_base  = X_raw.loc[hold_mask].copy(),  y.loc[hold_mask].copy()
    X_full,       y_full       = X_raw.loc[full_mask].copy(),  y.loc[full_mask].copy()

    # Log scaler stats on TRAIN 
    fb_stats = FeatureBuilder(date_col="date")
    fb_stats.fit(X_train_base)
    tmp_train = fb_stats.transform(X_train_base.copy())
    scaler_stats_features = [c for c in (numeric_cols + ENGINEERED_NUMERIC) if c in tmp_train.columns]
    scaler_params = {
        "features": scaler_stats_features,
        "mean": [float(tmp_train[c].mean()) for c in scaler_stats_features],
        "std":  [float(tmp_train[c].std(ddof=0) if tmp_train[c].std(ddof=0) > 0 else 1.0) for c in scaler_stats_features],
    }

    with mlflow.start_run(run_name="RandomForest_Regression"):
        mlflow.set_tags({
            "table": TABLE_NAME,
            "script": "train_rf_sales.py",
            "framework": "sklearn",
            "model_type": "RandomForestRegressor",
            "tuning_cv": f"rolling-origin:{TUNE_N_SPLITS}",
            "holdout_months": "3",
            "sliding_window_days": str(SLIDING_WINDOW_DAYS),
            "win_start": str(win_start.date()),
            "holdout_start": str(holdout_start.date()),
            **dataset_tags
        })

        if DISABLE_SKLEARN_AUTOLOG:
            try:
                mlflow.sklearn.autolog(disable=True)
            except Exception:
                pass

        # Tune on TRAIN ONLY (rolling-origin CV)
        X_tune, y_tune = make_tuning_subset(X_train_base, y_train_base, TUNE_SUBSET_FRAC)
        best_params = optimize_hyperparams_once(
            X_tune, y_tune, numeric_cols, categorical_cols,
            max_evals=MAX_EVALS, n_splits=TUNE_N_SPLITS,
            use_extratrees=bool(USE_EXTRATREES_FOR_TUNING)
        )
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})

        final_params = dict(best_params)
        if FAST_MODE:
            final_params["n_estimators"] = max(300, min(600, best_params["n_estimators"] * 2))
            final_params["max_samples"]  = min(1.0, max(0.5, best_params.get("max_samples", 0.7)))

        # (B) Refit on TRAIN to evaluate HOLDOUT
        # Recency weights on TRAIN 
        fb_train = FeatureBuilder(date_col="date")
        fb_train.fit(X_train_base)
        X_train_w = fb_train.transform(X_train_base.copy())
        r_train = X_train_w.get("Recency Weight", pd.Series(1.0, index=X_train_w.index)).astype(float).to_numpy()
        r_train = np.nan_to_num(r_train, nan=1.0, posinf=1.0, neginf=1.0)
        r_train = np.clip(r_train, 0.0, 1.0)
        LAMBDA = float(final_params.get("lambda_decay", 3.0))
        sample_weights_train = np.exp(LAMBDA * (r_train - 1.0)).astype(np.float64)
        mlflow.log_param("time_decay_lambda", float(LAMBDA))

        model_train_only = build_pipeline_rf(final_params, numeric_cols, categorical_cols)
        model_train_only.fit(X_train_base, y_train_base, rf__sample_weight=sample_weights_train)

        # Evaluate on HOLDOUT; log “test_mae/smape” from model
        yhat_tr = model_train_only.predict(X_train_base)
        yhat_te = model_train_only.predict(X_hold_base)

        metrics_holdout = {
            "train_mae":   mean_absolute_error(y_train_base, yhat_tr),
            "train_smape": smape(y_train_base.values, yhat_tr),
            "test_mae":    mean_absolute_error(y_hold_base,  yhat_te),
            "test_smape":  smape(y_hold_base.values,  yhat_te),
        }
        mlflow.log_metrics(metrics_holdout)

        try:
            seg_cols = [c for c in ["Store ID", "category", "region"] if c in X_hold_base.columns]
            if seg_cols:
                seg_frames = []
                for col in seg_cols:
                    df_seg = pd.DataFrame({
                        col: X_hold_base[col].astype("string"),
                        "y_true": y_hold_base.values,
                        "y_pred": yhat_te
                    })
                    g = df_seg.groupby(col, dropna=False)
                    seg = g.apply(lambda s: pd.Series({
                        "mae": mean_absolute_error(s["y_true"], s["y_pred"]),
                        "smape": smape(s["y_true"].values, s["y_pred"].values),
                        "count": len(s)
                    })).reset_index()
                    seg["segment_col"] = col
                    seg_frames.append(seg)
                seg_all = pd.concat(seg_frames, axis=0, ignore_index=True)
                seg_all = seg_all[["segment_col", seg_all.columns[0], "count", "mae", "smape"]]
                seg_all = seg_all.rename(columns={seg_all.columns[1]: "segment_value"}).sort_values(["segment_col", "mae"])
                mlflow.log_text(seg_all.to_csv(index=False), "holdout_per_segment_metrics.csv")
        except Exception:
            pass

        # (C) FINAL REFIT on FULL WINDOW
        # Recompute Recency Weight on the FULL window
        fb_full = FeatureBuilder(date_col="date")
        fb_full.fit(X_full)
        X_full_w = fb_full.transform(X_full.copy())
        r_full = X_full_w.get("Recency Weight", pd.Series(1.0, index=X_full_w.index)).astype(float).to_numpy()
        r_full = np.nan_to_num(r_full, nan=1.0, posinf=1.0, neginf=1.0)
        r_full = np.clip(r_full, 0.0, 1.0)
        sample_weights_full = np.exp(LAMBDA * (r_full - 1.0)).astype(np.float64)

        final_model_full = build_pipeline_rf(final_params, numeric_cols, categorical_cols)
        final_model_full.fit(X_full, y_full, rf__sample_weight=sample_weights_full)

        # Log scaler stats required by report
        mlflow.log_dict(scaler_params, "scaler_params_rf.json")
        mlflow.log_param("serving_fit", "full_window_train_plus_holdout")

        # Feature importances
        try:
            pre = final_model_full.named_steps["pre"]
            rf  = final_model_full.named_steps["rf"]
            feat_names = list(map(str, pre.get_feature_names_out()))
            importances = rf.feature_importances_.tolist()
            if len(importances) == len(feat_names):
                imp = dict(sorted(zip(feat_names, importances), key=lambda kv: kv[1], reverse=True))
                mlflow.log_dict(imp, "feature_importances.json")
                mlflow.log_text("\n".join(feat_names), "final_features.txt")
        except Exception as e:
            mlflow.log_text(f"Failed to extract feature names: {repr(e)}", "debug_feature_names.txt")

        # Signature & register the FULL-WINDOW model
        try:
            input_example = X_full.head(3)
            signature = infer_signature(input_example, final_model_full.predict(input_example))
        except Exception:
            input_example, signature = None, None

        mlflow.sklearn.log_model(
            sk_model=final_model_full,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
            input_example=input_example,
            signature=signature,
        )

        print(f"[{datetime.utcnow()}] RF pipeline logged & registered as '{REGISTERED_MODEL_NAME}'")
        print("[Holdout metrics used for model selection / report]")
        print(json.dumps(metrics_holdout, indent=2))

# Main
def main():
    # MLflow setup
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    if DISABLE_SKLEARN_AUTOLOG:
        try:
            mlflow.sklearn.autolog(disable=True)
        except Exception:
            pass

    # Data
    df = load_data()
    if "date" in df:
        df = df.sort_values("date").reset_index(drop=True)

    X_raw, y, tags, numeric_cols, categorical_cols = prepare_features(df)

    # Train & log
    train_and_log(X_raw, y, numeric_cols, categorical_cols, tags)

if __name__ == "__main__":
    main()
