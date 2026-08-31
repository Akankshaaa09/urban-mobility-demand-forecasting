**NYC Urban Mobility — Demand Intelligence**

Forecasting hourly ride demand across NYC's highest-volume zones, validated against real baselines, feeding a rebalancing simulation that measurably reduces unmet demand.

Live demo → https://urban-mobility-demand-forecasting-aekjpg6spebrflhts3rtmn.streamlit.app/

**The problem**

Fleet operators over- and under-supply zones because demand isn't forecast at the hour/zone level. This project predicts it — then simulates a rebalancing policy on top of that forecast, so prediction serves a decision, not just a number.

**Results**

Three baselines compared via 3-fold walk-forward cross-validation (not a single train/test split):

Model	MAE (rides/hr)	WAPE
Seasonal-Naive	60.1	35.9%
Prophet	47.8	28.7%
XGBoost	31.3	18.7%

XGBoost wins all 3/3 folds, cutting error by ~34% vs. Prophet and ~48% vs. Seasonal-Naive — a consistent, not marginal, edge. Prophet's fold-to-fold variance was notably wider (needs more training history to stabilize weekly seasonality), while XGBoost stayed stable even with limited data.

Rebalancing simulation: 53.4% average shortfall reduction, ~104K rides/day recovered.

Feature importance: hour dominates (0.495), followed by lag_7d (0.191) and PULocationID (0.110). is_weekend contributes ~0 — redundant once hour and dayofweek are already in the model.

**Architecture**

NYC TLC data → feature engineering → walk-forward CV
                                      (Seasonal-Naive / Prophet / XGBoost)
                                            ↓
                                    XGBoost deployed model
                                            ↓
                              rebalancing simulation → Streamlit app
**Tech stack**

Python · pandas · XGBoost · Prophet · scikit-learn · Plotly · Streamlit

**Running locally**

bash
git clone https://github.com/Akankshaaa09/urban-mobility-demand-forecasting.git

cd urban-mobility-demand-forecasting

pip install -r requirements.txt

python src/download_data.py          # fetches raw NYC TLC data

python src/baseline_comparison.py    # walk-forward comparison, ~2-4 min

streamlit run app/app.py

**Methodology notes**

Zone selection: the 10 zones analyzed represent the highest-volume pickup locations in the January 2025 dataset, selected by total trip count. This scoping decision kept walk-forward CV and per-zone Prophet fitting computationally tractable within a single month of data, rather than expanding to all ~260 TLC zones, most of which have sparse, noisy demand patterns unsuitable for reliable hourly forecasting.

Why WAPE over MAPE: hourly ride counts approach zero in several zones overnight, where MAPE blows up or becomes undefined. WAPE stays stable under sparse-count conditions.

Statistical significance: a paired comparison between XGBoost and Prophet across the 3 folds is directionally unambiguous (XGBoost wins every fold) but n=3 is too small for a meaningful significance test — this is stated plainly rather than dressed up with a misleading p-value.

**Known limitations**
Single month of data (January 2025) and 10 pre-filtered zones — a scoping decision for tractability, not an oversight
Error is highest at 17:00–22:00 and in zone 132 (JFK) — flight-schedule-driven spikes don't follow the smooth hourly patterns commuter zones do
Rebalancing simulation uses a heuristic allocation, not a formally optimized linear program
