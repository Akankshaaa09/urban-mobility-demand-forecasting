"""
baseline_comparison.py
Walk-forward comparison of Seasonal-Naive, Prophet, and XGBoost
for the Urban Mobility Demand Forecasting project.

Run from project root:  python src/baseline_comparison.py
Expected runtime: ~2-4 minutes (Prophet fits 10 zones x 3 folds = 30 small models)
"""
import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / 'data' / 'processed' / 'demand_features.parquet'
OUT_PATH = BASE_DIR / 'data' / 'processed' / 'baseline_comparison.pkl'

FEATURE_COLS = ['hour', 'dayofweek', 'is_weekend', 'is_rush_hour', 'PULocationID', 'lag_7d', 'rolling_24h']

# Three walk-forward folds, each training on everything before the cutoff
# and testing on the following ~5 days — matches the plan from earlier tonight.
FOLDS = [
    {'name': 'Fold 1', 'cutoff': pd.Timestamp('2025-01-15'), 'test_end': pd.Timestamp('2025-01-20')},
    {'name': 'Fold 2', 'cutoff': pd.Timestamp('2025-01-21'), 'test_end': pd.Timestamp('2025-01-25')},
    {'name': 'Fold 3', 'cutoff': pd.Timestamp('2025-01-26'), 'test_end': pd.Timestamp('2025-01-31')},
]


def wape(y_true, y_pred):
    """Weighted Absolute Percentage Error — behaves better than MAPE when counts hit near-zero at 3am."""
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))


def run_seasonal_naive(test_df):
    """'Same hour, same day, last week' — this is exactly what the lag_7d feature already is."""
    return np.maximum(test_df['lag_7d'].values, 0)


def run_prophet(train_df, test_df, zone):
    from prophet import Prophet
    zone_train = train_df[train_df['PULocationID'] == zone][['ds', 'ride_count']].rename(columns={'ride_count': 'y'})
    zone_test_dates = test_df[test_df['PULocationID'] == zone][['ds']]
    if len(zone_train) < 48 or len(zone_test_dates) == 0:
        return np.full(len(zone_test_dates), zone_train['y'].mean() if len(zone_train) else 0.0)
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=False)
    m.fit(zone_train)
    fcst = m.predict(zone_test_dates)
    return np.maximum(fcst['yhat'].values, 0)


def run_xgboost(train_df, test_df):
    model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    model.fit(train_df[FEATURE_COLS], train_df['ride_count'])
    preds = np.maximum(model.predict(test_df[FEATURE_COLS]), 0)
    return preds, model


def main():
    print("Loading data...")
    df = pd.read_parquet(DATA_PATH)
    zones = sorted(df['PULocationID'].unique())

    fold_results = []
    oof_records = []
    last_model = None

    for fold in FOLDS:
        cutoff, test_end = fold['cutoff'], fold['test_end']
        train = df[df['ds'] < cutoff].copy()
        test = df[(df['ds'] >= cutoff) & (df['ds'] < test_end)].copy()
        if test.empty:
            continue

        print(f"\n{fold['name']}: train through {train['ds'].max().date()}, "
              f"test {test['ds'].min().date()}–{test['ds'].max().date()} ({len(test)} rows)")

        sn_preds = run_seasonal_naive(test)

        prophet_preds = np.zeros(len(test))
        for zone in zones:
            mask = (test['PULocationID'] == zone).values
            if mask.sum() == 0:
                continue
            prophet_preds[mask] = run_prophet(train, test, zone)

        # XGBoost is refit fresh at each cutoff — this is the actual walk-forward part,
        # not just re-evaluating the one already-trained model on a held-out slice.
        xgb_preds, fold_model = run_xgboost(train, test)
        last_model = fold_model

        y_true = test['ride_count'].values
        for model_name, preds in [('Seasonal-Naive', sn_preds), ('Prophet', prophet_preds), ('XGBoost', xgb_preds)]:
            mae = mean_absolute_error(y_true, preds)
            rmse = np.sqrt(mean_squared_error(y_true, preds))
            w = wape(y_true, preds)
            fold_results.append({'fold': fold['name'], 'model': model_name, 'mae': mae, 'rmse': rmse, 'wape': w})
            print(f"  {model_name:16s}  MAE {mae:6.1f}   RMSE {rmse:6.1f}   WAPE {w:.1%}")

        fold_oof = test[['ds', 'hour', 'PULocationID', 'ride_count']].copy()
        fold_oof['predicted'] = xgb_preds
        fold_oof['fold'] = fold['name']
        oof_records.append(fold_oof)

    results_df = pd.DataFrame(fold_results)
    oof_df = pd.concat(oof_records, ignore_index=True)
    oof_df['residual'] = oof_df['ride_count'] - oof_df['predicted']
    oof_df['abs_error'] = oof_df['residual'].abs()

    print("\n" + "=" * 60)
    print("AVERAGE ACROSS FOLDS")
    print("=" * 60)
    summary = results_df.groupby('model')[['mae', 'rmse', 'wape']].mean().round(3)
    print(summary)

    print("\n" + "=" * 60)
    print("ERROR BY HOUR — XGBoost, out-of-fold (is it worse at certain hours?)")
    print("=" * 60)
    by_hour = oof_df.groupby('hour')['abs_error'].mean().round(1)
    print(by_hour)

    print("\n" + "=" * 60)
    print("ERROR BY ZONE — XGBoost, out-of-fold (is it worse in certain zones?)")
    print("=" * 60)
    by_zone = oof_df.groupby('PULocationID')['abs_error'].mean().round(1).sort_values(ascending=False)
    print(by_zone)

    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE — XGBoost (last fold's model)")
    print("=" * 60)
    importance = pd.Series(last_model.feature_importances_, index=FEATURE_COLS, name='importance').sort_values(ascending=False)
    print(importance.round(3))

    output = {
        'fold_results': results_df,
        'summary': summary.reset_index(),
        'error_by_hour': by_hour.reset_index(),
        'error_by_zone': by_zone.reset_index(),
        'feature_importance': importance.reset_index().rename(columns={'index': 'feature'}),
        'oof_predictions': oof_df,
    }
    with open(OUT_PATH, 'wb') as f:
        pickle.dump(output, f)
    print(f"\nSaved all results to {OUT_PATH}")
    print("This feeds the Model Comparison page we'll build in Phase 4.")


if __name__ == '__main__':
    main()