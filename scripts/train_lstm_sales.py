#!/usr/bin/env python3
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["TF_CPP_MIN_VLOG_LEVEL"] = "0"

import json
import time
import logging
import warnings
import numpy as np
import pandas as pd
from datetime import timedelta
from sqlalchemy import create_engine

import tensorflow as tf # type: ignore
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from scipy.stats import mstats
import joblib
from hyperopt import space_eval # type: ignore

import mlflow
import mlflow.tensorflow
from hyperopt import fmin, tpe, hp, Trials, STATUS_OK # type: ignore
import absl.logging # type: ignore

# LSTM-namespaced env vars
LSTM_MLFLOW_TRACKING_URI = os.getenv("LSTM_MLFLOW_TRACKING_URI", os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5001"))
LSTM_MLFLOW_EXPERIMENT   = os.getenv("LSTM_MLFLOW_EXPERIMENT",  "Demand_Forcasting_LSTM_Regression")
LSTM_MLFLOW_MODEL_NAME   = os.getenv("LSTM_MLFLOW_MODEL_NAME",  "Demand_Forcasting_LSTM_Model")
LSTM_DATABASE_URL        = os.getenv("LSTM_DATABASE_URL",        os.getenv("DATABASE_URL", "postgresql://prisma:prisma@prisma-postgres:5432/prisma"))
LSTM_TABLE_NAME          = os.getenv("LSTM_TABLE_NAME",          "RetailData")

# Data window & sequences
LSTM_SLIDING_WINDOW_DAYS = int(os.getenv("LSTM_SLIDING_WINDOW_DAYS", str(int(1.5 * 365))))
LSTM_SEQUENCE_LENGTH     = int(os.getenv("LSTM_SEQUENCE_LENGTH", "10"))
LSTM_SCALER_DIR          = os.getenv("LSTM_SCALER_DIR", os.getenv("SCALER_DIR", "/opt/airflow/data"))
HOLDOUT_DAYS = int(os.getenv("HOLDOUT_DAYS", "90"))

# Regularisation defaults 
LSTM_L2_DEFAULT          = float(os.getenv("LSTM_L2", "1e-4"))
LSTM_DROPOUT_DEFAULT     = float(os.getenv("LSTM_DROPOUT", "0.2"))

# Bayesian optimisation: 5 explore + 5 exploit 
LSTM_BO_EXPLORE_EVALS    = int(os.getenv("LSTM_BO_EXPLORE_EVALS", "5"))
LSTM_BO_EXPLOIT_EVALS    = int(os.getenv("LSTM_BO_EXPLOIT_EVALS", "5"))
LSTM_SEED                = int(os.getenv("LSTM_SEED", "42"))

# Discrete option lists
LSTM_BATCH_CHOICES = [64, 96, 128, 160, 192, 224, 256]
LSTM_EPOCH_CHOICES = [5, 10]
LSTM_UNIT_CHOICES  = [32, 64, 96, 128]

# Logging setup
def setup_logging():
    absl.logging.set_verbosity(absl.logging.ERROR)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    for noisy in ["airflow", "airflow.task", "airflow.utils", "sqlalchemy.engine", "urllib3.connectionpool", "mlflow", "tensorflow"]:
        logging.getLogger(noisy).setLevel(logging.ERROR)
    logging.basicConfig(level=logging.WARNING)
    logger = logging.getLogger("lstm_train")
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
    logger.handlers = [handler]
    logger.propagate = False
    return logger

logger = setup_logging()
logging.getLogger('tensorflow').setLevel(logging.ERROR)

# Model builder
def create_lstm_model(
    input_shape,
    base_units: int = 64,
    l2_reg: float = LSTM_L2_DEFAULT,
    dropout: float = LSTM_DROPOUT_DEFAULT
):
    # hard safety
    if not isinstance(base_units, int) or base_units < 8:
        logger.warning(f"[Model] base_units={base_units} invalid; using 32.")
        base_units = 32
    L2 = tf.keras.regularizers.l2(l2_reg)
    return tf.keras.Sequential([
        tf.keras.layers.LSTM(
            base_units, input_shape=input_shape, return_sequences=True,
            activation="tanh", dropout=dropout, kernel_regularizer=L2, recurrent_regularizer=L2
        ),
        tf.keras.layers.LSTM(
            max(8, base_units // 2), return_sequences=False,
            activation="tanh", dropout=dropout, kernel_regularizer=L2, recurrent_regularizer=L2
        ),
        tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=L2),
        tf.keras.layers.Dense(1, activation='linear')
    ])

# Data preparation
def load_and_preprocess():
    logger.info("Loading data from Prisma…")
    engine = create_engine(LSTM_DATABASE_URL)
    df = pd.read_sql(f'SELECT * FROM "{LSTM_TABLE_NAME}"', engine)
    if df.empty:
        raise ValueError(f"No data loaded from {LSTM_TABLE_NAME} table.")

    # Sliding window of 1.5 years by date
    d_ts = None
    if "date" in df.columns and LSTM_SLIDING_WINDOW_DAYS > 0:
        d_all = pd.to_datetime(df["date"], errors="coerce")
        cutoff = d_all.max() - pd.Timedelta(days=LSTM_SLIDING_WINDOW_DAYS)
        keep = d_all >= cutoff
        df = df.loc[keep].copy()
        d_ts = d_all.loc[keep].reset_index(drop=True)

    df = df.drop(['id', 'processed', 'Product ID'], axis=1, errors='ignore').reset_index(drop=True)

    # Parse/sort + keep clean datetime copy for splitting
    if "date" in df.columns:
        if d_ts is None:
            d_ts = pd.to_datetime(df["date"], errors="coerce")
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        order = np.argsort(df["date"].values)
        df = df.iloc[order].reset_index(drop=True)
        d_ts = d_ts.iloc[order].reset_index(drop=True)
        df["date"] = df["date"].map(pd.Timestamp.toordinal).astype("int64")
    else:
        d_ts = pd.Series(pd.NaT, index=df.index)

    # One-Hot Encode categoricals by expanding dummy columns
    categorical_features = ['Store ID', 'category', 'region', 'Weather Condition', 'seasonality']
    for c in categorical_features:
        if c in df.columns:
            df[c] = df[c].astype('category')
    df = pd.get_dummies(df, dtype=int)

    # Feature engineering
    if {"Units Sold", "Units Ordered"} <= set(df.columns):
        df["Sold Percentage"] = np.round(
            np.where(df["Units Ordered"] != 0, (df["Units Sold"] / (df["Units Ordered"] + 1e-8)) * 100, 0.0), 4
        )
    else:
        df["Sold Percentage"] = 0.0

    if {"Units Sold", "price"} <= set(df.columns):
        df["Revenue"] = df["Units Sold"] * df["price"]
    else:
        df["Revenue"] = 0.0

    df["Is Discounted"] = np.where(df.get("discount", 0) > 0, 1, 0)

    if {"Inventory Level", "Units Sold"} <= set(df.columns):
        df["Stock Change"] = df["Inventory Level"] - df["Units Sold"]
    else:
        df["Stock Change"] = 0.0

    # Recency weight r_i ∈ [0,1]
    if "date" in df.columns and df["date"].max() > df["date"].min():
        df["Recency Weight"] = (df["date"] - df["date"].min()) / (df["date"].max() - df["date"].min())
    else:
        df["Recency Weight"] = 0.0

    # Winsorize numerics limits
    wins_cols = [c for c in [
        'Inventory Level', 'Units Sold', 'Units Ordered', 'price', 'discount', 'Competitor Pricing',
        'Sold Percentage', 'Revenue', 'Stock Change', 'demand'
    ] if c in df.columns]
    for c in wins_cols:
        df[c] = mstats.winsorize(df[c], limits=[0.01, 0.01])

    # Scale numerics 
    num_cols = [c for c in [
        'date', 'Inventory Level', 'Units Sold', 'Units Ordered', 'price', 'discount',
        'Competitor Pricing', 'Sold Percentage', 'Revenue', 'Stock Change', 'Recency Weight'
    ] if c in df.columns]
    if not num_cols:
        raise ValueError("No numerical features available for scaling.")
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    # Persist scaler
    os.makedirs(LSTM_SCALER_DIR, exist_ok=True)
    scaler_path = os.path.join(LSTM_SCALER_DIR, "scaler.save")
    joblib.dump(scaler, scaler_path)
    scaler_params = {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(), 'features': num_cols}

    if 'demand' not in df.columns:
        raise ValueError("Target column 'demand' is missing after preprocessing.")

    # Use ALL features except target
    X = df.drop('demand', axis=1)
    y = df['demand']

    # Ensure Recency Weight is LAST so sample weights lookup is easy
    if 'Recency Weight' in X.columns:
        X = X[[c for c in X.columns if c != 'Recency Weight'] + ['Recency Weight']]

    features = list(X.columns)
    logger.info(f"Prepared data: X={X.shape}, y={y.shape}, features={len(features)}")
    return X, y, d_ts, scaler_path, features, scaler_params


#    Build sequences on the full window, then split by time:
#      - train = sequences whose TARGET timestamp < holdout_start
#      - holdout = sequences whose TARGET timestamp >= holdout_start 
#    If dates missing/insufficient: fallback to 80/20 chronological split.
#    Returns: X_tr, y_tr, X_ho, y_ho, hold_start_date, hold_end_date, X_full, y_full
def split_sequences_by_holdout(X_tab, y_tab, dates, seq_len):
    Xs_full, ys_full = make_sequences(X_tab, y_tab, seq_len)

    if dates.notna().any():
        tgt_dates = dates.iloc[seq_len:].reset_index(drop=True)
        hold_start = tgt_dates.max() - pd.Timedelta(days=HOLDOUT_DAYS)
        mask_hold = tgt_dates >= hold_start
        mask_train = ~mask_hold

        # Guard rails if edge cases
        if mask_hold.sum() == 0 or mask_train.sum() == 0:
            split = int(0.8 * len(ys_full))
            return (Xs_full[:split], ys_full[:split],
                    Xs_full[split:], ys_full[split:],
                    None, None, Xs_full, ys_full)

        return (Xs_full[mask_train.values], ys_full[mask_train.values],
                Xs_full[mask_hold.values], ys_full[mask_hold.values],
                hold_start.normalize().date(), tgt_dates.max().normalize().date(),
                Xs_full, ys_full)
    else:
        # Fallback: 80/20 chronological
        split = int(0.8 * len(ys_full))
        return (Xs_full[:split], ys_full[:split],
                Xs_full[split:], ys_full[split:],
                None, None, Xs_full, ys_full)


def make_sequences(X , y, seq_len):
    Xv, yv = X.values, y.values
    Xs, ys = [], []
    for i in range(seq_len, len(Xv)):
        Xs.append(Xv[i-seq_len:i, :])
        ys.append(yv[i])
    return np.stack(Xs), np.array(ys)

# Utilities
def smape(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    denom = np.abs(y_true) + np.abs(y_pred)
    denom = np.where(denom == 0, 1e-8, denom)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / denom))

class ProgressLogger(tf.keras.callbacks.Callback):
    def __init__(self, logger, every=1):
        super().__init__()
        self.logger, self.every = logger, every
        self.t0, self.tlast = None, None
    def on_train_begin(self, logs=None):
        self.t0 = self.tlast = time.time()
        self.logger.info("Training started.")
    def on_epoch_end(self, epoch, logs=None):
        if (epoch+1) % self.every: return
        logs = logs or {}
        now = time.time()
        msg = f"Epoch {epoch+1}: loss={logs.get('loss',np.nan):.5f}"
        if logs.get('mae') is not None:     msg += f", mae={logs['mae']:.5f}"
        if logs.get('val_loss') is not None: msg += f", val_loss={logs['val_loss']:.5f}"
        if logs.get('val_mae') is not None:  msg += f", val_mae={logs['val_mae']:.5f}"
        try:
            lr = float(tf.keras.backend.get_value(getattr(self.model.optimizer,"learning_rate")))
            msg += f", lr={lr:.2e}"
        except Exception:
            pass
        msg += f" | +{now-self.tlast:.1f}s (total {now-self.t0:.1f}s)"
        self.tlast = now
        self.logger.info(msg)

# Hyperopt 
def build_space(is_ft: bool):
    lr_space    = hp.loguniform('learning_rate', np.log(1e-3), np.log(1e-1))
    batch_space = hp.choice('batch_size', LSTM_BATCH_CHOICES)
    epoch_space = hp.choice('epochs', LSTM_EPOCH_CHOICES) 
    lam_space   = hp.uniform('lambda_decay', 1.0, 3.0)
    if is_ft:
        return {
            'learning_rate': lr_space,
            'batch_size': batch_space,
            'epochs': epoch_space,
            'lambda_decay': lam_space,
            'freeze_lstm': hp.choice('freeze_lstm', [True, False]),
        }
    else:
        return {
            'learning_rate': lr_space,
            'batch_size': batch_space,
            'epochs': epoch_space,
            'lambda_decay': lam_space,
            'units': hp.choice('units', LSTM_UNIT_CHOICES),
            'dropout': hp.uniform('dropout', 0.05, 0.5),
            'l2': hp.loguniform('l2', np.log(1e-6), np.log(1e-1)),
        }

def objective(params, base_model, X_tr, y_tr, is_ft, input_shape, seq_len):
    # rolling-origin 5-fold 
    with mlflow.start_run(nested=True):
        tscv = TimeSeriesSplit(n_splits=5, gap=seq_len)
        val_maes = []

        LAMBDA = float(params.get("lambda_decay", 2.5))
        mlflow.log_param("lambda_decay", LAMBDA)

        if not is_ft:
            mlflow.log_param("units",   int(params['units']))
            mlflow.log_param("dropout", float(params['dropout']))
            mlflow.log_param("l2",      float(params['l2']))
        else:
            mlflow.log_param("freeze_lstm", bool(params['freeze_lstm']))

        for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_tr)):
            X_tr_f, y_tr_f = X_tr[tr_idx], y_tr[tr_idx]
            X_va_f, y_va_f = X_tr[va_idx], y_tr[va_idx]

            if is_ft:
                model = tf.keras.models.clone_model(base_model)
                model.set_weights(base_model.get_weights())
                try:
                    model.layers[0].trainable = not params['freeze_lstm']
                except Exception:
                    pass
            else:
                model = create_lstm_model(
                    input_shape,
                    base_units=int(params['units']),
                    l2_reg=float(params['l2']),
                    dropout=float(params['dropout'])
                )

            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=float(params['learning_rate'])),
                loss=tf.keras.losses.MeanAbsoluteError(),
                metrics=['mae','mse']
            )

            # Recency weights w_i = exp(λ (r_i - 1))
            try:
                r_train = X_tr_f[:, -1, -1]
            except Exception:
                r_train = np.ones(len(y_tr_f))
            r_train = np.clip(r_train, 0.0, 1.0)
            sample_w = np.exp(LAMBDA * (r_train - 1.0))

            model.fit(
                X_tr_f, y_tr_f,
                sample_weight=sample_w,
                epochs=int(params['epochs']),
                batch_size=int(params['batch_size']),
                validation_data=(X_va_f, y_va_f),
                verbose=0
            )
            mae = float(model.evaluate(X_va_f, y_va_f, verbose=0)[1])
            mlflow.log_metric(f"fold_{fold}_val_mae", mae)
            val_maes.append(mae)

        return {'loss': float(np.mean(val_maes)), 'status': STATUS_OK}

def optimize(base_model, X_tr, y_tr, is_ft, input_shape, seq_len):
    logger.info("Starting Bayesian optimisation… (5-fold CV)")
    trials = Trials()
    space = build_space(is_ft)
    max_evals = LSTM_BO_EXPLORE_EVALS + LSTM_BO_EXPLOIT_EVALS

    best = fmin(
        fn=lambda p: objective(p, base_model, X_tr, y_tr, is_ft, input_shape, seq_len),
        space=space, algo=tpe.suggest, max_evals=max_evals, trials=trials
    )

    # Decode hp.choice indices - real values in one shot
    best_vals = space_eval(space, best)

    # Build typed output with safety guards
    out = {
        'learning_rate': float(best_vals['learning_rate']),
        'batch_size': int(best_vals['batch_size']),
        'epochs': int(best_vals['epochs']),
        'lambda_decay': float(best_vals.get('lambda_decay', 2.5)),
    }

    if is_ft:
        out['freeze_lstm'] = bool(best_vals.get('freeze_lstm', False))
    else:
        units_val = int(best_vals.get('units', LSTM_UNIT_CHOICES[0]))
        if units_val < 8:
            logger.warning(f"[Tuning] units={units_val}; correcting to 32.")
            units_val = 32
        out['units']   = units_val
        out['dropout'] = float(best_vals['dropout'])
        out['l2']      = float(best_vals['l2'])

    logger.info(f"Best params: {out}")
    return out

# Final training
def train_final(best, X_tr, X_te, y_tr, y_te, is_ft, base_model, input_shape):
    if is_ft:
        model = tf.keras.models.clone_model(base_model)
        model.set_weights(base_model.get_weights())
        try:
            model.layers[0].trainable = not best.get('freeze_lstm', False)
            logger.info(f"Fine-tune: freeze_lstm={best.get('freeze_lstm', False)}")
        except Exception:
            pass
    else:
        model = create_lstm_model(
            input_shape,
            base_units=best.get('units', 64),
            l2_reg=best.get('l2', LSTM_L2_DEFAULT),
            dropout=best.get('dropout', LSTM_DROPOUT_DEFAULT)
        )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=best['learning_rate']),
        loss=tf.keras.losses.MeanAbsoluteError(), 
        metrics=['mae','mse']
    )

    # Recency weights: w_i = exp(λ * (r_i - 1))
    try:
        r_train = X_tr[:, -1, -1]
    except Exception:
        r_train = np.ones(len(y_tr))
    r_train = np.clip(r_train, 0.0, 1.0)
    lam = best.get('lambda_decay', 2.5)
    sample_w = np.exp(lam * (r_train - 1.0))
    sample_w = np.nan_to_num(sample_w, nan=1.0, posinf=1.0, neginf=1.0)

    es = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
    rl = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.7, patience=1)
    prog = ProgressLogger(logger, every=1)

    train_ds = tf.data.Dataset.from_tensor_slices((X_tr, y_tr, sample_w)).batch(best['batch_size']).prefetch(1)
    val_ds   = tf.data.Dataset.from_tensor_slices((X_te, y_te)).batch(best['batch_size']).prefetch(1)

    model.fit(train_ds, epochs=best['epochs'], validation_data=val_ds, callbacks=[es, rl, prog], verbose=0)
    return model

def finetune_on_full_window(selection_model, best, X_full, y_full):
    try:
        r_full = X_full[:, -1, -1]
    except Exception:
        r_full = np.ones(len(y_full))
    r_full = np.clip(r_full, 0.0, 1.0)
    lam = best.get('lambda_decay', 2.5)
    sw_full = np.exp(lam * (r_full - 1.0))
    sw_full = np.nan_to_num(sw_full, nan=1.0, posinf=1.0, neginf=1.0)

    selection_model.fit(
        x=X_full,
        y=y_full,
        sample_weight=sw_full,
        epochs=int(best['epochs']),
        batch_size=int(best['batch_size']),
        verbose=0
    )
    return selection_model

# Main
def main():
    mlflow.set_tracking_uri(LSTM_MLFLOW_TRACKING_URI)
    mlflow.set_experiment(LSTM_MLFLOW_EXPERIMENT)
    client = mlflow.tracking.MlflowClient()

    is_ft = False
    base_model = None
    try:
        reg = client.get_registered_model(LSTM_MLFLOW_MODEL_NAME)
        latest = reg.latest_versions[0]
        run_id = latest.run_id
        base_model = mlflow.keras.load_model(f"runs:/{run_id}/model")
        is_ft = True
        logger.info(f"Previous model found (run_id={run_id}); will attempt fine-tune.")
    except Exception:
        logger.info("No previous registered model; training from scratch.")

    # Prep
    X, y, d_ts, scaler_path, features, scaler_params = load_and_preprocess()

    # Build sequences & chronological split
    seq_len = LSTM_SEQUENCE_LENGTH
    X_tr, y_tr, X_ho, y_ho, hold_start, hold_end, X_full, y_full = split_sequences_by_holdout(
        X, y, dates=d_ts, seq_len=seq_len
    )
    if len(X_tr) < 2 or len(X_ho) < 2:
        raise ValueError("Not enough sequence data in train/holdout after preprocessing.")
    input_shape = (seq_len, X_tr.shape[2])
    logger.info(f"Sequenced splits — train: {X_tr.shape}, holdout: {X_ho.shape}, full: {X_full.shape}")

    # Validate finetune shape
    if is_ft:
        try:
            if base_model.input_shape[1:] != input_shape:
                logger.info(f"Input shape changed {base_model.input_shape[1:]} → {input_shape}; training from scratch.")
                is_ft = False
                base_model = create_lstm_model(input_shape)
        except Exception:
            is_ft = False
            base_model = create_lstm_model(input_shape)
    else:
        base_model = create_lstm_model(input_shape)

    with mlflow.start_run(run_name="LSTM_Regression"):
        # Autolog
        mlflow.tensorflow.autolog()

        # Persist scaler, features, sequence/window details
        mlflow.log_param("sequence_length", seq_len)
        mlflow.log_param("sliding_window_days", LSTM_SLIDING_WINDOW_DAYS)
        if hold_start and hold_end:
            mlflow.set_tags({
                "holdout_start_date": str(hold_start),
                "holdout_end_date": str(hold_end),
            })
        mlflow.log_artifact(scaler_path)
        mlflow.log_dict({"features_used": features}, "features_used.json")
        mlflow.log_dict(scaler_params, "scaler_params.json")
        mlflow.log_param("selected_features", json.dumps(features))

        # Tune on TRAIN sequences
        best = optimize(base_model, X_tr, y_tr, is_ft, input_shape, seq_len)

        # Log tuned regularisation only when not fine-tuning
        if not is_ft:
            mlflow.log_param("units",   best.get("units"))
            mlflow.log_param("dropout", best.get("dropout"))
            mlflow.log_param("lambda_reg_l2", best.get("l2"))
        else:
            mlflow.log_param("freeze_lstm", best.get("freeze_lstm"))
        mlflow.log_param("time_decay_lambda", best.get("lambda_decay", 2.5))
        mlflow.log_params({k: v for k, v in best.items() if k not in ("units","dropout","l2","freeze_lstm")})

        # Selection fit on TRAIN, evaluate on HOLDOUT
        selection_model = train_final(best, X_tr, X_ho, y_tr, y_ho, is_ft, base_model, input_shape)

        # Selection metrics
        yhat_tr = selection_model.predict(X_tr, verbose=0).reshape(-1)
        yhat_ho = selection_model.predict(X_ho, verbose=0).reshape(-1)
        train_mae   = float(np.mean(np.abs(y_tr - yhat_tr)))
        test_mae    = float(np.mean(np.abs(y_ho - yhat_ho)))
        train_smape = smape(y_tr, yhat_tr)
        test_smape  = smape(y_ho, yhat_ho)
        mlflow.log_metrics({
            "train_mae": train_mae, "test_mae": test_mae,
            "train_smape": train_smape, "test_smape": test_smape,
        })
        logger.info(f"[Selection] MAE/SMAPE — train: {train_mae:.4f}/{train_smape:.4f} | holdout: {test_mae:.4f}/{test_smape:.4f}")

        # Finetune on FULL window
        final_model_full = finetune_on_full_window(selection_model, best, X_full, y_full)

        # Audit counters
        mlflow.log_params({
            "refit_on_full_window": True,
            "refit_rows": int(len(X_full)),
            "train_rows_for_selection": int(len(X_tr)),
            "holdout_rows_for_selection": int(len(X_ho)),
        })

        # Log & register
        try:
            mlflow.keras.log_model(final_model_full, "model")
            mlflow.register_model(f"runs:/{mlflow.active_run().info.run_id}/model", LSTM_MLFLOW_MODEL_NAME)
            logger.info("Full-window LSTM logged & registered.")
        except Exception as e:
            logger.error(f"MLflow logging/registration failed: {e}")

if __name__ == "__main__":
    main()
