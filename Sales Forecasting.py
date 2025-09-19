import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from math import sqrt
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = "sales.csv"
DATE_COL = "date"
STORE_COL = "shop_id"
ITEM_COL = "item_id"
SALES_COL = "item_cnt_day"
PROMO_COL = "promo"
HOLIDAY_COL = "is_holiday"

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    df[DATE_COL] = pd.to_datetime(df[DATE_COL], dayfirst=True)
    df = df.sort_values([STORE_COL, ITEM_COL, DATE_COL]).reset_index(drop=True)
    return df

def aggregate_monthly(df, store=None, item=None):
    if store is not None:
        df = df[df[STORE_COL] == store]
    if item is not None:
        df = df[df[ITEM_COL] == item]
    agg = df.groupby(DATE_COL).agg({
        SALES_COL: 'sum'
    }).rename(columns={SALES_COL: 'y'}).reset_index()
    return agg

def create_lag_features(df, lags=[7,14,28], windows=[7,30]):
    out = df.copy()
    out = out.rename(columns={DATE_COL: 'ds'}) if DATE_COL in out.columns else out
    if 'ds' not in out.columns:
        out['ds'] = pd.to_datetime(out['ds'])
    out = out.sort_values('ds').reset_index(drop=True)
    for lag in lags:
        out[f'lag_{lag}'] = out['y'].shift(lag)
    for w in windows:
        out[f'roll_mean_{w}'] = out['y'].shift(1).rolling(window=w).mean()
        out[f'roll_std_{w}'] = out['y'].shift(1).rolling(window=w).std()
    out['dayofweek'] = out['ds'].dt.dayofweek
    out['month'] = out['ds'].dt.month
    out['day'] = out['ds'].dt.day
    out['weekofyear'] = out['ds'].dt.isocalendar().week.astype(int)
    out['is_weekend'] = out['dayofweek'].isin([5,6]).astype(int)
    out = out.dropna().reset_index(drop=True)
    return out

def time_train_test_split(df, test_size=0.2):
    n = len(df)
    split = int(n*(1-test_size))
    train = df.iloc[:split].copy()
    test = df.iloc[split:].copy()
    return train, test

def evaluate(true, pred):
    mae = mean_absolute_error(true, pred)
    rmse = sqrt(mean_squared_error(true, pred))
    return {'MAE': mae, 'RMSE': rmse}

def train_xgboost(train_df, test_df, features, target='y'):
    dtrain = xgb.DMatrix(train_df[features], label=train_df[target])
    dtest = xgb.DMatrix(test_df[features], label=test_df[target])
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "eta": 0.1,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    }
    watchlist = [(dtrain, 'train'), (dtest, 'eval')]
    bst = xgb.train(params, dtrain, num_boost_round=500, evals=watchlist, early_stopping_rounds=20, verbose_eval=False)
    pred = bst.predict(dtest)
    return bst, pred

def create_sequences(values, seq_len=30):
    X, y = [], []
    for i in range(seq_len, len(values)):
        X.append(values[i-seq_len:i])
        y.append(values[i])
    return np.array(X), np.array(y)

def train_lstm(train_df, test_df, feature_col='y', seq_len=30, epochs=50, batch_size=32):
    scaler = MinMaxScaler()
    train_vals = scaler.fit_transform(train_df[[feature_col]])
    full_vals = scaler.transform(pd.concat([train_df[[feature_col]], test_df[[feature_col]]]).reset_index(drop=True))
    X_train, y_train = create_sequences(train_vals.flatten(), seq_len=seq_len)
    combined = np.concatenate([train_vals.flatten(), test_df[[feature_col]].values.flatten()])
    X_test, y_test = create_sequences(combined, seq_len=seq_len)
    train_seq_count = len(train_vals) - seq_len
    X_test = X_test[train_seq_count:]
    y_test = y_test[train_seq_count:]
    X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
    X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], 1))
    model = Sequential()
    model.add(LSTM(64, input_shape=(seq_len,1), return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=epochs, batch_size=batch_size, callbacks=[es], verbose=1)
    pred_scaled = model.predict(X_test).flatten()
    pred = scaler.inverse_transform(pred_scaled.reshape(-1,1)).flatten()
    y_true = scaler.inverse_transform(y_test.reshape(-1,1)).flatten()
    return model, y_true, pred

def run_pipeline_single_series(csv_path=DATA_PATH, store=None, item=None, model_type='xgb'):
    df = load_data(csv_path)
    ts = aggregate_monthly(df, store=store, item=item)
    ts = ts.rename(columns={DATE_COL: 'ds', 'y': 'y'}) if DATE_COL in ts.columns else ts
    ts['ds'] = pd.to_datetime(ts['ds'])
    feat = create_lag_features(ts.rename(columns={'ds': 'ds', 'y': 'y'}).rename(columns={'ds': 'ds'}))
    train, test = time_train_test_split(feat, test_size=0.2)
    exclude = ['ds','y']
    features = [c for c in train.columns if c not in exclude]
    if model_type == 'xgb':
        model, pred = train_xgboost(train, test, features, target='y')
        evals = evaluate(test['y'].values, pred)
        print("XGBoost evaluation:", evals)
        plt.figure(figsize=(10,5))
        plt.plot(train['ds'], train['y'], label='train')
        plt.plot(test['ds'], test['y'], label='test')
        plt.plot(test['ds'], pred, label='pred')
        plt.legend()
        plt.title('XGBoost Forecast')
        plt.show()
        return {'model': model, 'pred': pred, 'test': test}
    elif model_type == 'lstm':
        model, y_true, pred = train_lstm(train[['y']], test[['y']], seq_len=30, epochs=50)
        evals = evaluate(y_true, pred)
        print("LSTM evaluation:", evals)
        plt.figure(figsize=(10,5))
        plt.plot(range(len(y_true)), y_true, label='true')
        plt.plot(range(len(pred)), pred, label='pred')
        plt.legend()
        plt.title('LSTM Forecast (test set)')
        plt.show()
        return {'model': model, 'pred': pred, 'y_true': y_true}
    else:
        raise ValueError("model_type must be 'xgb' or 'lstm'")

STREAMLIT_CODE = """
import streamlit as st
import pandas as pd
from sales_forecast import run_pipeline_single_series, load_data

st.title('Retail Sales Forecasting Demo')

uploaded = st.file_uploader("Upload CSV (date, store, item, sales columns)", type=['csv'])
if uploaded:
    st.write("Running pipeline for aggregated total...")
    data_path = uploaded
    df = pd.read_csv(uploaded)
    df.to_csv('__temp_sales.csv', index=False)
    res = run_pipeline_single_series(csv_path='__temp_sales.csv', model_type='xgb')
    st.write("Done. See plot above in logs.")
"""

if __name__ == "__main__":
    print("Loading data and running XGBoost on aggregated series...")
    res = run_pipeline_single_series(csv_path=DATA_PATH, store=None, item=None, model_type='xgb')
