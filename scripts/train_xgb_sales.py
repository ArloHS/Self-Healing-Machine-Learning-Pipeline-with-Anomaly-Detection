#!/usr/bin/env python3
"""
XGBoost demand forecasting
- Train loss = MAE
- Eval metric = MAE
- L2 regularization 
- One-hot encodin
- Expanding-window CV 
- MLflow logging
"""

import os
import json
import logging
import random
from datetime import datetime
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_regression, f_regression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor #type: ignore
import xgboost as xgb #type: ignore

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK #type: ignore

# Configuration
DB_URL = os.getenv("DB_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma")
TABLE_NAME = os.getenv("TABLE_NAME", "RetailData")

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001")
EXPERIMENT_NAME = os.getenv("EXPERIMENT_NAME", "Demand_Forecasting_XGB_Regression_1")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "Demand_Forecasting_XGB_Model_1")

TEST_FRACTION = float(os.getenv("TEST_FRACTION", "0.2"))
CV_GAP        = int(os.getenv("CV_GAP", "1"))

FAST_MODE          = int(os.getenv("FAST_MODE", "0"))
TUNE_SUBSET_FRAC   = float(os.getenv("TUNE_SUBSET_FRAC", "1.0"))
TUNE_N_SPLITS      = int(os.getenv("TUNE_N_SPLITS", "5"))
TUNE_MAX_EVALS     = int(os.getenv("TUNE_MAX_EVALS", "10"))
USE_EXTRATREES_FOR_TUNING = int(os.getenv("USE_EXTRATREES_FOR_TUNING", "0"))

N_EST_RANGE        = tuple(map(int,   os.getenv("N_EST_RANGE", "200,800").split(",")))
SUBSAMPLE_RANGE    = tuple(map(float, os.getenv("SUBSAMPLE_RANGE", "0.6,1.0").split(",")))
LEARNING_RATE_RANGE = tuple(map(float, os.getenv("LEARNING_RATE_RANGE", "0.01,0.3").split(",")))

REG_LAMBDA_DEFAULT = float(os.getenv("REG_LAMBDA", "1.0"))

OHE_MIN_FREQ_ENV = os.getenv("OHE_MIN_FREQ", "")
if OHE_MIN_FREQ_ENV.strip().lower() in {"", "none", "null"}:
    OHE_MIN_FREQ = None
else:
    OHE_MIN_FREQ = float(OHE_MIN_FREQ_ENV)

DISABLE_SKLEARN_AUTOLOG = int(os.getenv("DISABLE_SKLEARN_AUTOLOG", "1"))
LOG_TRIALS_TO_MLFLOW    = int(os.getenv("LOG_TRIALS_TO_MLFLOW", "1"))

SLIDING_WINDOW_DAYS = int(os.getenv("SLIDING_WINDOW_DAYS", "548"))
HOLDOUT_DAYS        = int(os.getenv("HOLDOUT_DAYS", "90")) 

COLSAMPLE_BYTREE_OPTIONS = [0.4, 0.6, 0.8, 1.0]
SPACE = {
    "n_estimators":     hp.quniform("n_estimators", N_EST_RANGE[0], N_EST_RANGE[1], 50),
    "max_depth":        hp.quniform("max_depth", 3, 10, 1),
    "learning_rate":    hp.loguniform("learning_rate",
                                      np.log(LEARNING_RATE_RANGE[0]),
                                      np.log(LEARNING_RATE_RANGE[1])),
    "min_child_weight": hp.quniform("min_child_weight", 1, 6, 1),
    "subsample":        hp.uniform("subsample", SUBSAMPLE_RANGE[0], SUBSAMPLE_RANGE[1]),
    "colsample_bytree": hp.choice("colsample_bytree", COLSAMPLE_BYTREE_OPTIONS),
    "lambda_decay":     hp.uniform("lambda_decay", 1.0, 3.0),
    "reg_lambda":       hp.loguniform("reg_lambda", np.log(0.001), np.log(1.0)),
}



logging.getLogger("mlflow").setLevel(logging.WARNING)


# Utilities
def smape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0, 1e-8, denom)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))

class FeatureBuilder(BaseEstimator, TransformerMixin):
    def __init__(self, date_col: str = "date"):
        self.date_col = date_col
        self._dmin_ = None
        self._dmax_ = None

    def fit(self, X, y=None):
        if self.date_col in X:
            d = pd.to_datetime(X[self.date_col], errors="coerce")
            if d.notna().any():
                self._dmin_, self._dmax_ = d.min(), d.max()
        return self

    def transform(self, X):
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
                X["recency_weight"] = (d - self._dmin_).dt.total_seconds() / (self._dmax_ - self._dmin_).total_seconds()
            else:
                X["recency_weight"] = 0.0

        if {"Units Sold", "Units Ordered"} <= set(X.columns):
            denom = X["Units Ordered"].replace(0, np.nan)
            X["sold_pct"] = (X["Units Sold"] / denom).fillna(0.0) * 100.0

        if {"Units Sold", "price"} <= set(X.columns):
            X["revenue"] = X["Units Sold"] * X["price"]

        if "discount" in X:
            X["is_discounted"] = (X["discount"] > 0).astype(int)

        if {"Inventory Level", "Units Sold"} <= set(X.columns):
            X["stock_change"] = X["Inventory Level"] - X["Units Sold"]

        if "recency_weight" in X:  X["Recency Weight"]  = X["recency_weight"]
        if "sold_pct" in X:        X["Sold Percentage"] = X["sold_pct"]
        if "revenue" in X:         X["Revenue"]         = X["revenue"]
        if "is_discounted" in X:   X["Is Discounted"]   = X["is_discounted"]
        if "stock_change" in X:    X["Stock Change"]    = X["stock_change"]

        return X

def persist_schema_artifacts(model,
                             numeric_cols,
                             categorical_cols):
    """
    Logs:
      - feature_names_xgb.txt
      - ohe_categories.json
    """
    pre = model.named_steps.get("pre")
    if pre is None:
        mlflow.log_text("Missing pre step", "debug_pre_missing.txt")
        return

    try:
        feat_names = list(map(str, pre.get_feature_names_out()))
        mlflow.log_text("\n".join(feat_names), "feature_names_xgb.txt")
        mlflow.set_tags({"feature_count": str(len(feat_names))})
    except Exception as e:
        mlflow.log_text(f"Could not get feature_names_out: {repr(e)}", "debug_feature_names.txt")

    try:
        ohe = pre.named_transformers_["cat"].named_steps["ohe"]
        cat_map = {col: [str(v) for v in cats]
                   for col, cats in zip(categorical_cols, ohe.categories_)}
        mlflow.log_dict(cat_map, "ohe_categories.json")
    except Exception as e:
        mlflow.log_text(f"OHE categories unavailable: {repr(e)}", "debug_ohe.txt")

    try:
        mlflow.set_tags({
            "schema.source_numeric": ",".join(numeric_cols),
            "schema.source_categorical": ",".join(categorical_cols),
        })
    except Exception as e:
        mlflow.log_text(f"Could not set schema tags: {repr(e)}", "debug_schema_tags.txt")


class QuantileClipper(BaseEstimator, TransformerMixin):
    """
    Fit per-column low/high quantiles on training data;
    clip on transform.
    """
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

def expanding_time_series_splits(n_samples, n_splits):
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
def load_data():
    engine = create_engine(DB_URL)
    df = pd.read_sql(f'SELECT * FROM "{TABLE_NAME}"', engine)
    if df.empty:
        raise ValueError(f"No data loaded")
    df = df.drop(columns=[c for c in ["id", "processed", "Product ID"] if c in df.columns], errors="ignore")

    # ensure chronological order and apply sliding window
    if "date" in df.columns:
        d = pd.to_datetime(df["date"], errors="coerce")
        df = df.loc[d.notna()].copy()
        df = df.sort_values("date").reset_index(drop=True)
        if SLIDING_WINDOW_DAYS > 0:
            cutoff = d.max() - pd.Timedelta(days=SLIDING_WINDOW_DAYS)
            df = df.loc[d >= cutoff].reset_index(drop=True)

    return df


def prepare_features(df):
    if "demand" not in df:
        raise ValueError("Column 'demand' missing.")
    y = df["demand"].astype(float)
    X_raw = df.drop(columns=["demand"])

    categorical_candidates = ["Store ID", "category", "region", "Weather Condition", "seasonality"]
    categorical_cols = [c for c in categorical_candidates if c in X_raw]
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

def _make_ohe():
    if OHE_MIN_FREQ is None:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    mf = OHE_MIN_FREQ
    if isinstance(mf, float):
        mf = min(max(mf, 1e-6), 0.999999)
    elif isinstance(mf, (int, np.integer)):
        mf = max(int(mf), 1)

    try:
        return OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=mf,
            sparse_output=False,
        )
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


# PIPELINES
def build_pipeline_xgb(xgb_params,
                       numeric_cols,
                       categorical_cols):
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper(0.01, 0.99)),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", _make_ohe()),
    ])
    pre = ColumnTransformer(
        [
            ("num", num_pipe, numeric_cols + [
                "date_ordinal", "dayofweek", "month", "week", "recency_weight",
                "sold_pct", "revenue", "is_discounted", "stock_change"
            ]),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    to32 = FunctionTransformer(lambda X: X.astype(np.float32), accept_sparse=False)
    xgb_est = XGBRegressor(
        n_estimators=xgb_params["n_estimators"],
        max_depth=xgb_params["max_depth"],
        learning_rate=xgb_params["learning_rate"],
        min_child_weight=xgb_params["min_child_weight"],
        subsample=xgb_params["subsample"],
        colsample_bytree=xgb_params["colsample_bytree"],
        reg_lambda=xgb_params.get("reg_lambda", REG_LAMBDA_DEFAULT),
        n_jobs=-1,
        objective="reg:absoluteerror",
        eval_metric="mae",
    )
    return Pipeline([
        ("feat", FeatureBuilder(date_col="date")),
        ("pre", pre),
        ("to32", to32),
        ("xgb", xgb_est),
    ])

def split_train_holdout_by_date(X_raw, y):
    if "date" in X_raw.columns:
        d = pd.to_datetime(X_raw["date"], errors="coerce")
        mask = d.notna()
        X_raw, y, d = X_raw.loc[mask].copy(), y.loc[mask].copy(), d.loc[mask]
        cutoff = d.max() - pd.Timedelta(days=HOLDOUT_DAYS)
        tr_mask = d < cutoff
        te_mask = d >= cutoff
        if te_mask.sum() == 0 or tr_mask.sum() == 0:
            split = max(1, int((1.0 - TEST_FRACTION) * len(X_raw)))
            return (X_raw.iloc[:split].copy(), y.iloc[:split].copy(),
                    X_raw.iloc[split:].copy(), y.iloc[split:].copy(),
                    None, None)
        return (X_raw.loc[tr_mask].copy(), y.loc[tr_mask].copy(),
                X_raw.loc[te_mask].copy(), y.loc[te_mask].copy(),
                cutoff.normalize().date(), d.max().normalize().date())
    else:
        n = len(X_raw)
        split = max(1, int((1.0 - TEST_FRACTION) * n))
        return (X_raw.iloc[:split].copy(), y.iloc[:split].copy(),
                X_raw.iloc[split:].copy(), y.iloc[split:].copy(),
                None, None)


def build_pipeline_extratrees(et_params,
                              numeric_cols,
                              categorical_cols):
    num_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper(0.01, 0.99)),
    ])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", _make_ohe()),
    ])
    pre = ColumnTransformer(
        [
            ("num", num_pipe, numeric_cols + [
                "date_ordinal", "dayofweek", "month", "week", "recency_weight",
                "sold_pct", "revenue", "is_discounted", "stock_change"
            ]),
            ("cat", cat_pipe, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    to32 = FunctionTransformer(lambda X: X.astype(np.float32), accept_sparse=False)
    et = ExtraTreesRegressor(
        n_estimators=et_params["n_estimators"],
        max_depth=et_params["max_depth"],
        min_samples_split=int(et_params["min_samples_split"]),
        min_samples_leaf=1,
        max_features=et_params["max_features"],
        bootstrap=False,
        n_jobs=-1,
    )
    return Pipeline([
        ("feat", FeatureBuilder(date_col="date")),
        ("pre", pre),
        ("to32", to32),
        ("et", et),
    ])

def cv_mae(model_params, X, y,
           numeric_cols, categorical_cols,
           n_splits, gap, use_extratrees,
           lambda_decay):
    maes = []
    splits = expanding_time_series_splits(len(X), n_splits=n_splits)

    if "recency_weight" not in X.columns and "date" in X.columns:
        fb = FeatureBuilder(date_col="date")
        fb.fit(X)
        X = fb.transform(X)

    rec = np.clip(X.get("recency_weight", 1.0).astype(float).values, 0.0, 1.0)
    sample_weights_full = np.exp(lambda_decay * (rec - 1.0))

    for (tr, va) in splits:
        if gap > 0 and len(tr) > gap:
            tr = tr[:-gap]

        if use_extratrees:
            et_params = {
                "n_estimators": model_params["n_estimators"],
                "max_depth": model_params["max_depth"],
                "min_samples_split": int(model_params["min_child_weight"] * 2),
                "max_features": model_params["colsample_bytree"],
            }
            model = build_pipeline_extratrees(et_params, numeric_cols, categorical_cols)
            model.fit(X.iloc[tr], y.iloc[tr], et__sample_weight=sample_weights_full[tr])
        else:
            model = build_pipeline_xgb(model_params, numeric_cols, categorical_cols)
            model.fit(X.iloc[tr], y.iloc[tr], xgb__sample_weight=sample_weights_full[tr])

        preds = model.predict(X.iloc[va])
        maes.append(mean_absolute_error(y.iloc[va], preds))

    return float(np.mean(maes)) if maes else np.nan



def make_tuning_subset(X, y, frac):
    if frac >= 0.999:
        return X, y
    n = len(X)
    m = max(300, int(n * frac))
    idx = np.linspace(0, n - 1, m, dtype=int)
    return X.iloc[idx].copy(), y.iloc[idx].copy()

# HYPEROPT objective
def objective(space, X, y, numeric_cols, categorical_cols, n_splits, use_extratrees):
    params = {
        "n_estimators": int(space["n_estimators"]),
        "max_depth": int(space["max_depth"]),
        "learning_rate": float(space["learning_rate"]),
        "min_child_weight": int(space["min_child_weight"]),
        "subsample": space["subsample"],
        "colsample_bytree": space["colsample_bytree"],
        "reg_lambda": float(space.get("reg_lambda", REG_LAMBDA_DEFAULT)),
    }
    LAMBDA = float(space.get("lambda_decay", 3.0))

    if LOG_TRIALS_TO_MLFLOW:
        with mlflow.start_run(nested=True):
            mlflow.log_params({**params, "lambda_decay": LAMBDA})
            score = cv_mae(
                params, X, y, numeric_cols, categorical_cols,
                n_splits=n_splits, gap=CV_GAP,
                use_extratrees=use_extratrees, lambda_decay=LAMBDA
            )
            mlflow.log_metric("cv_mae", score)
    else:
        score = cv_mae(
            params, X, y, numeric_cols, categorical_cols,
            n_splits=n_splits, gap=CV_GAP,
            use_extratrees=use_extratrees, lambda_decay=LAMBDA
        )

    return {"loss": score, "status": STATUS_OK}


def optimize_hyperparams(X, y, numeric_cols, categorical_cols,
                         max_evals, n_splits,
                         use_extratrees):
    trials = Trials()
    best = fmin(
        fn=lambda sp: objective(sp, X, y, numeric_cols, categorical_cols, n_splits, use_extratrees),
        space=SPACE, algo=tpe.suggest, max_evals=max_evals, trials=trials
    )
    return {
        "n_estimators": int(best["n_estimators"]),
        "max_depth": int(best["max_depth"]),
        "learning_rate": best["learning_rate"],
        "min_child_weight": int(best["min_child_weight"]),
        "subsample": best["subsample"],
        "colsample_bytree": COLSAMPLE_BYTREE_OPTIONS[best["colsample_bytree"]],
        "lambda_decay": float(best.get("lambda_decay", 3.0)),
        "reg_lambda": float(best.get("reg_lambda", REG_LAMBDA_DEFAULT)),
    }

def evaluate_and_log(model,
                     X_train, y_train,
                     X_test, y_test,
                     segment_cols):
    yhat_tr = model.predict(X_train)
    yhat_te = model.predict(X_test)

    metrics = {
        "train_mae": mean_absolute_error(y_train, yhat_tr),
        "test_mae": mean_absolute_error(y_test, yhat_te),
        "train_smape": smape(y_train.values, yhat_tr),
        "test_smape": smape(y_test.values, yhat_te),
    }
    mlflow.log_metrics(metrics)

    try:
        pre = model.named_steps["pre"]
        xgb_step = model.named_steps.get("xgb")
        all_feat_names = list(map(str, pre.get_feature_names_out()))
        if hasattr(xgb_step, "feature_importances_") and len(all_feat_names) == len(xgb_step.feature_importances_):
            importances = dict(sorted(
                zip(all_feat_names, xgb_step.feature_importances_.tolist()),
                key=lambda kv: kv[1], reverse=True
            ))
            mlflow.log_dict(importances, "feature_importances.json")
            mlflow.log_text("\n".join(all_feat_names), "final_features.txt")
        else:
            mlflow.log_text("Could not set feature names to importances.", "debug_feature_names.txt")
    except Exception as e:
        mlflow.log_text(f"Failed to extract feature names: {repr(e)}", "debug_feature_names.txt")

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

    return metrics


def train_and_log(X_raw, y,
                  numeric_cols, categorical_cols,
                  dataset_tags):

    (X_train, y_train, X_hold, y_hold, hold_start, hold_end) = split_train_holdout_by_date(X_raw, y)

    with mlflow.start_run(run_name="XGBoost_MAE_Regression"):
        mlflow.set_tags({
            "table": TABLE_NAME,
            "script": "train_xgb_sales.py",
            "framework": "xgboost",
            "model_type": "XGBRegressor",
            "loss": "MAE (reg:absoluteerror)",
            "eval_metric": "mae",
            "regularization": "L2 (reg_lambda)",
            "fast_mode": str(FAST_MODE),
            "tune_extratrees": str(USE_EXTRATREES_FOR_TUNING),
            **dataset_tags
        })
        if hold_start and hold_end:
            mlflow.set_tags({
                "holdout_start_date": str(hold_start),
                "holdout_end_date": str(hold_end),
                "sliding_window_days": str(SLIDING_WINDOW_DAYS),
                "holdout_days": str(HOLDOUT_DAYS),
            })

        if not DISABLE_SKLEARN_AUTOLOG:
            mlflow.sklearn.autolog(log_models=False)
        else:
            try: mlflow.sklearn.autolog(disable=True)
            except Exception: pass

        # Hyperparameter tuning on the training window only
        X_tune, y_tune = make_tuning_subset(X_train, y_train, TUNE_SUBSET_FRAC)
        best_params = optimize_hyperparams(
            X_tune, y_tune, numeric_cols, categorical_cols,
            max_evals=TUNE_MAX_EVALS, n_splits=TUNE_N_SPLITS,
            use_extratrees=bool(USE_EXTRATREES_FOR_TUNING)
        )
        mlflow.log_params({f"best_{k}": v for k, v in best_params.items()})

        final_params = dict(best_params)
        if FAST_MODE:
            final_params["n_estimators"] = max(300, min(600, best_params["n_estimators"] * 2))
            final_params["subsample"] = min(1.0, max(0.5, best_params.get("subsample", 0.7)))

        LAMBDA = final_params.get("lambda_decay", 3.0)
        mlflow.log_param("time_decay_lambda", LAMBDA)

        if "recency_weight" not in X_train.columns and "date" in X_train.columns:
            fb_train = FeatureBuilder(date_col="date"); fb_train.fit(X_train); X_train = fb_train.transform(X_train)
        rec_train = np.clip(X_train.get("recency_weight", 1.0).astype(float).values, 0.0, 1.0)
        sw_train = np.exp(LAMBDA * (rec_train - 1.0))
        sw_train = np.nan_to_num(sw_train, nan=1.0, posinf=1.0, neginf=1.0)

        sel_model = build_pipeline_xgb(final_params, numeric_cols, categorical_cols)
        sel_model.fit(X_train, y_train, xgb__sample_weight=sw_train)

        if X_hold.shape[0] == 0 or y_hold.shape[0] == 0:
            raise ValueError("Empty holdout split.")

        metrics = evaluate_and_log(
            sel_model, X_train, y_train, X_hold, y_hold,
            segment_cols=[c for c in ["Store ID", "category", "region"] if c in X_raw.columns]
        )

        # FINAL REFIT ON FULL ~1.5-YEAR WINDOW
        X_full, y_full = X_raw.copy(), y.copy()

        if "recency_weight" not in X_full.columns and "date" in X_full.columns:
            fb_full = FeatureBuilder(date_col="date"); fb_full.fit(X_full); X_full = fb_full.transform(X_full)
        rec_full = np.clip(X_full.get("recency_weight", 1.0).astype(float).values, 0.0, 1.0)
        sw_full = np.exp(LAMBDA * (rec_full - 1.0))
        sw_full = np.nan_to_num(sw_full, nan=1.0, posinf=1.0, neginf=1.0)

        final_model_full = build_pipeline_xgb(final_params, numeric_cols, categorical_cols)
        final_model_full.fit(X_full, y_full, xgb__sample_weight=sw_full)

        persist_schema_artifacts(final_model_full, numeric_cols, categorical_cols)

        mlflow.log_params({
            "refit_on_full_window": True,
            "refit_rows": len(X_full),
            "train_rows_for_selection": len(X_train),
            "holdout_rows_for_selection": len(X_hold),
        })

        # LOG THE REFIT MODEL
        try:
            xgb_estimator = final_model_full.named_steps.get("xgb")
            input_example = X_full.head(3)
            signature = infer_signature(input_example, final_model_full.predict(input_example))

            if isinstance(xgb_estimator, xgb.XGBModel):
                booster = xgb_estimator.get_booster()
                mlflow.xgboost.log_model(
                    xgb_model=booster,
                    artifact_path="model",
                    registered_model_name=REGISTERED_MODEL_NAME,
                    input_example=input_example,
                    signature=signature,
                )
            else:
                mlflow.sklearn.log_model(
                    sk_model=final_model_full,
                    artifact_path="model",
                    registered_model_name=REGISTERED_MODEL_NAME,
                    input_example=input_example,
                    signature=signature,
                )
        except Exception:
            mlflow.sklearn.log_model(
                sk_model=final_model_full,
                artifact_path="model",
                registered_model_name=REGISTERED_MODEL_NAME,
            )

        print(f"XGB (MAE) on train/holdout, "
              f"refit on FULL window, logged & registered as '{REGISTERED_MODEL_NAME}'")
        print(f"Selection metrics (holdout): {json.dumps(metrics, indent=2)}")

# Main
def main():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    if DISABLE_SKLEARN_AUTOLOG:
        try:
            mlflow.sklearn.autolog(disable=True)
        except Exception:
            pass

    df = load_data()
    if "date" in df:
        df = df.sort_values("date").reset_index(drop=True)

    X_raw, y, tags, numeric_cols, categorical_cols = prepare_features(df)

    train_and_log(X_raw, y, numeric_cols, categorical_cols, tags)

if __name__ == "__main__":
    main()
