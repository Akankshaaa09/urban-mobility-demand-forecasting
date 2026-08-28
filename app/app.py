import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
import xgboost as xgb
import pickle
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
import warnings
warnings.filterwarnings('ignore')
# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NYC Urban Mobility Intelligence",
    page_icon="🗽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

  .stApp { background: #0a0a0f; color: #e8e6e0; }

  section[data-testid="stSidebar"] {
    background: #0f0f18;
    border-right: 1px solid #1e1e2e;
  }
  section[data-testid="stSidebar"] * { color: #e8e6e0 !important; }

  .metric-card {
    background: #111120;
    border: 1px solid #1e1e2e;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    position: relative;
    overflow: hidden;
  }
  .metric-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #f6c90e, #ff6b35);
  }
  .metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #6b6b8a;
    margin-bottom: 0.5rem;
  }
  .metric-value {
    font-family: 'Syne', sans-serif;
    font-size: 2rem;
    font-weight: 800;
    color: #f6c90e;
    line-height: 1;
  }
  .metric-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #6b6b8a;
    margin-top: 0.4rem;
  }

  .section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: #f6c90e;
    text-transform: uppercase;
    border-bottom: 1px solid #1e1e2e;
    padding-bottom: 0.5rem;
    margin-bottom: 1.2rem;
  }

  .hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    line-height: 1.05;
    color: #e8e6e0;
  }
  .hero-accent { color: #f6c90e; }
  .hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
    color: #6b6b8a;
    letter-spacing: 0.08em;
    margin-top: 0.8rem;
  }

  .insight-box {
    background: #111120;
    border-left: 3px solid #f6c90e;
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: #b0aec8;
    margin: 0.6rem 0;
  }

  div[data-testid="stSelectbox"] label,
  div[data-testid="stSlider"] label { color: #b0aec8 !important; font-size: 0.82rem; }

  .stSelectbox select, div[data-baseweb="select"] {
    background: #111120 !important;
    border-color: #1e1e2e !important;
    color: #e8e6e0 !important;
  }

  div[data-testid="stMetric"] { display: none; }

  hr { border-color: #1e1e2e; }
</style>
""", unsafe_allow_html=True)

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    demand = pd.read_parquet(BASE_DIR / 'data' / 'processed' / 'demand_features.parquet')
    rebalance = pd.read_parquet(BASE_DIR / 'data' / 'processed' / 'rebalancing_results.parquet')
    with open(BASE_DIR / 'models' / 'app_stats.pkl', 'rb') as f:
        stats = pickle.load(f)
    model = xgb.XGBRegressor()
    model.load_model(str(BASE_DIR / 'models' / 'xgb_model.json'))
    return demand, rebalance, stats, model

demand_top, rebalance_df, stats, model = load_data()

ZONE_NAMES = {
    237: "Upper East Side S", 161: "Midtown Center",
    236: "Upper East Side N", 132: "JFK Airport",
    186: "Penn Station/Madison Sq W", 230: "Times Sq/Theatre District",
    162: "Midtown East", 142: "Lincoln Square E",
    138: "LaGuardia Airport", 163: "Midtown North"
}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding: 1rem 0 1.5rem;'>
      <div style='font-family: Syne; font-size: 1.1rem; font-weight: 800;
                  color: #f6c90e; letter-spacing: 0.04em;'>NYC MOBILITY</div>
      <div style='font-family: DM Mono; font-size: 0.65rem; color: #6b6b8a;
                  letter-spacing: 0.1em; margin-top: 2px;'>INTELLIGENCE PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigate",
        ["Overview", "Demand Explorer", "Demand Forecast", "Rebalancing Simulation"],
        label_visibility="collapsed"
    )

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family: DM Mono; font-size: 0.68rem; color: #3a3a5c; line-height: 1.7;'>
      Dataset · NYC TLC Jan 2025<br>
      Model · XGBoost Regressor<br>
      Built by · Akanksha Nayak
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.markdown("""
    <div style='padding: 2rem 0 2.5rem;'>
      <div class='hero-title'>Urban Mobility<br><span class='hero-accent'>Demand Intelligence</span></div>
      <div class='hero-sub'>NYC YELLOW TAXI · JANUARY 2025 · 10 HIGH-DEMAND ZONES</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    cards = [
        (c1, "Total Trips Analyzed", "2.82M", "January 2025, NYC"),
        (c2, "Model Accuracy", "83.1%", "XGBoost · MAE 28 rides/hr"),
        (c3, "Shortfall Reduced", "53.4%", "via rebalancing simulation"),
        (c4, "Rides Recovered", "104K", "per day, across 10 zones"),
    ]
    for col, label, value, sub in cards:
        with col:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='metric-label'>{label}</div>
              <div class='metric-value'>{value}</div>
              <div class='metric-sub'>{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown("<div class='section-title'>Demand Heatmap — Full Month</div>", unsafe_allow_html=True)
        day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
        pivot = demand_top.groupby(['day_name','hour'])['ride_count'].mean().unstack()
        pivot = pivot.reindex(day_order)
        fig, ax = plt.subplots(figsize=(12, 3.5))
        fig.patch.set_facecolor('#111120')
        ax.set_facecolor('#111120')
        sns.heatmap(pivot, cmap='YlOrRd', ax=ax, linewidths=0.2, linecolor='#0a0a0f',
                    cbar_kws={'label': 'Avg Rides/Hour'})
        ax.set_title('', pad=0)
        ax.set_xlabel('Hour of Day', color='#6b6b8a', fontsize=9)
        ax.set_ylabel('', color='#6b6b8a')
        ax.tick_params(colors='#6b6b8a', labelsize=8)
        ax.collections[0].colorbar.ax.tick_params(colors='#6b6b8a', labelsize=8)
        ax.collections[0].colorbar.set_label('Avg Rides/Hour', color='#6b6b8a', fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_r:
        st.markdown("<div class='section-title'>Key Findings</div>", unsafe_allow_html=True)
        insights = [
            "🕕  Peak demand: Wed–Thu at 17:00–18:00",
            "🌙  Dead zone: 3–5am across all zones",
            "🏙️  Zone 237 (UES) is highest volume zone",
            "✈️  JFK (Zone 132) spikes on Friday evenings",
            "⚡  Rush hour drives 2.1× baseline demand",
            "📉  Weekend demand drops ~30% vs weekdays",
        ]
        for i in insights:
            st.markdown(f"<div class='insight-box'>{i}</div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DEMAND EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Demand Explorer":
    st.markdown("<div class='hero-title' style='font-size:2rem; padding: 1.5rem 0 2rem;'>Demand <span class='hero-accent'>Explorer</span></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 3])
    with col1:
        selected_zone = st.selectbox(
            "Select Zone",
            options=stats['top_10_zones'],
            format_func=lambda z: f"{z} · {ZONE_NAMES.get(z, 'Zone '+str(z))}"
        )
        view_type = st.radio("View", ["Hourly Pattern", "Full Month Timeline", "Day Comparison"])

    with col2:
        zone_data = demand_top[demand_top['PULocationID'] == selected_zone]

        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor('#111120')
        ax.set_facecolor('#111120')

        if view_type == "Hourly Pattern":
            hourly_avg = zone_data.groupby('hour')['ride_count'].mean()
            rush = [7,8,9,17,18,19]
            colors = ['#f6c90e' if h in rush else '#2a2a4a' for h in hourly_avg.index]
            ax.bar(hourly_avg.index, hourly_avg.values, color=colors, edgecolor='#0a0a0f', width=0.8)
            ax.set_xlabel('Hour of Day', color='#6b6b8a', fontsize=9)
            ax.set_ylabel('Avg Rides/Hour', color='#6b6b8a', fontsize=9)
            ax.set_title(f'Hourly Pattern — {ZONE_NAMES.get(selected_zone)}', color='#e8e6e0', fontsize=11)
            ax.set_xticks(range(24))

        elif view_type == "Full Month Timeline":
            ts = zone_data.set_index('ds').sort_index()
            ax.plot(ts.index, ts['ride_count'], color='#2a2a4a', linewidth=0.7)
            ax.plot(ts.index, ts['rolling_24h'], color='#f6c90e', linewidth=1.5, label='24h rolling avg')
            ax.set_xlabel('Date', color='#6b6b8a', fontsize=9)
            ax.set_ylabel('Rides/Hour', color='#6b6b8a', fontsize=9)
            ax.set_title(f'Full Month — {ZONE_NAMES.get(selected_zone)}', color='#e8e6e0', fontsize=11)
            ax.legend(facecolor='#111120', labelcolor='#b0aec8', fontsize=8)

        elif view_type == "Day Comparison":
            day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
            day_avg = zone_data.groupby('day_name')['ride_count'].mean().reindex(day_order)
            bar_colors = ['#f6c90e' if d in ['Friday','Thursday'] else '#2a2a4a' for d in day_order]
            ax.bar(day_avg.index, day_avg.values, color=bar_colors, edgecolor='#0a0a0f')
            ax.set_xlabel('Day of Week', color='#6b6b8a', fontsize=9)
            ax.set_ylabel('Avg Rides/Hour', color='#6b6b8a', fontsize=9)
            ax.set_title(f'Day of Week Pattern — {ZONE_NAMES.get(selected_zone)}', color='#e8e6e0', fontsize=11)
            ax.tick_params(axis='x', rotation=20)

        ax.tick_params(colors='#6b6b8a', labelsize=8)
        ax.spines[['top','right','left','bottom']].set_color('#1e1e2e')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        z = zone_data
        m1, m2, m3 = st.columns(3)
        for col, label, val, sub in [
            (m1, "Avg Rides/Hour", f"{z['ride_count'].mean():.0f}", "monthly average"),
            (m2, "Peak Hour", f"{z.groupby('hour')['ride_count'].mean().idxmax()}:00", "highest demand hour"),
            (m3, "Rush Hour Lift", f"{z[z['is_rush_hour']==1]['ride_count'].mean() / z[z['is_rush_hour']==0]['ride_count'].mean():.1f}×", "vs off-peak"),
        ]:
            with col:
                st.markdown(f"""
                <div class='metric-card' style='padding: 1rem 1.2rem;'>
                  <div class='metric-label'>{label}</div>
                  <div class='metric-value' style='font-size:1.5rem'>{val}</div>
                  <div class='metric-sub'>{sub}</div>
                </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — DEMAND FORECAST
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Demand Forecast":
    st.markdown("<div class='hero-title' style='font-size:2rem; padding: 1.5rem 0 2rem;'>Demand <span class='hero-accent'>Forecast</span></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 3])
    with col1:
        forecast_zone = st.selectbox(
            "Select Zone",
            options=stats['top_10_zones'],
            format_func=lambda z: f"{z} · {ZONE_NAMES.get(z, 'Zone '+str(z))}"
        )
        st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class='insight-box'>
          <strong style='color:#f6c90e'>Model</strong><br>XGBoost Regressor<br><br>
          <strong style='color:#f6c90e'>Features</strong><br>
          Hour · Day · Rush flag · Weekend flag · Zone ID · 7-day lag · 24h rolling avg<br><br>
          <strong style='color:#f6c90e'>Performance</strong><br>
          MAE: 28 rides/hr<br>
          Accuracy: 83.1%
        </div>
        """, unsafe_allow_html=True)

    with col2:
        cutoff = pd.Timestamp('2025-01-23')
        feature_cols = ['hour','dayofweek','is_weekend','is_rush_hour',
                        'PULocationID','lag_7d','rolling_24h']

        test_data = demand_top[demand_top['ds'] >= cutoff].copy()
        test_data['predicted'] = np.maximum(model.predict(test_data[feature_cols]), 0)
        zone_test = test_data[test_data['PULocationID'] == forecast_zone].set_index('ds').sort_index()

        from sklearn.metrics import mean_absolute_error
        zone_mae = mean_absolute_error(zone_test['ride_count'], zone_test['predicted'])

        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_facecolor('#111120')
        ax.set_facecolor('#111120')
        ax.fill_between(zone_test.index, zone_test['ride_count'], alpha=0.15, color='#4a4a8a')
        ax.plot(zone_test.index, zone_test['ride_count'], color='#4a7ab5', linewidth=1.2, label='Actual demand')
        ax.plot(zone_test.index, zone_test['predicted'], color='#f6c90e', linewidth=1.5,
                linestyle='--', label='Predicted demand', alpha=0.9)
        ax.set_title(f'Actual vs Predicted — {ZONE_NAMES.get(forecast_zone)} (Last Week of Jan)',
                     color='#e8e6e0', fontsize=11)
        ax.set_xlabel('Date', color='#6b6b8a', fontsize=9)
        ax.set_ylabel('Rides per Hour', color='#6b6b8a', fontsize=9)
        ax.tick_params(colors='#6b6b8a', labelsize=8)
        ax.spines[['top','right','left','bottom']].set_color('#1e1e2e')
        ax.legend(facecolor='#111120', labelcolor='#b0aec8', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        m1, m2, m3 = st.columns(3)
        avg_actual = zone_test['ride_count'].mean()
        for col, label, val, sub in [
            (m1, "Zone MAE", f"{zone_mae:.1f}", "rides/hour error"),
            (m2, "Zone Accuracy", f"{(1 - zone_mae/avg_actual)*100:.1f}%", "for this zone"),
            (m3, "Avg Actual Demand", f"{avg_actual:.0f}", "rides/hour (test week)"),
        ]:
            with col:
                st.markdown(f"""
                <div class='metric-card' style='padding: 1rem 1.2rem;'>
                  <div class='metric-label'>{label}</div>
                  <div class='metric-value' style='font-size:1.5rem'>{val}</div>
                  <div class='metric-sub'>{sub}</div>
                </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — REBALANCING SIMULATION
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "Rebalancing Simulation":
    st.markdown("<div class='hero-title' style='font-size:2rem; padding: 1.5rem 0 2rem;'>Rebalancing <span class='hero-accent'>Simulation</span></div>", unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    for col, label, val, sub in [
        (c1, "Avg Shortfall Reduction", "53.4%", "across all hours"),
        (c2, "Rides Recovered / Day", "104,597", "via smart rebalancing"),
        (c3, "Best Rebalancing Window", "07:00", "highest impact hour"),
    ]:
        with col:
            st.markdown(f"""
            <div class='metric-card'>
              <div class='metric-label'>{label}</div>
              <div class='metric-value'>{val}</div>
              <div class='metric-sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown("<div class='section-title'>Unmet Demand — Before vs After</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor('#111120')
        ax.set_facecolor('#111120')
        ax.fill_between(rebalance_df['hour'], rebalance_df['total_unmet_demand'],
                        alpha=0.35, color='#ff6b35', label='Before rebalancing')
        ax.fill_between(rebalance_df['hour'], rebalance_df['remaining_shortfall'],
                        alpha=0.8, color='#f6c90e', label='After rebalancing')
        ax.plot(rebalance_df['hour'], rebalance_df['total_unmet_demand'],
                color='#ff6b35', linewidth=1.5)
        ax.plot(rebalance_df['hour'], rebalance_df['remaining_shortfall'],
                color='#f6c90e', linewidth=1.5)
        ax.set_xlabel('Hour of Day', color='#6b6b8a', fontsize=9)
        ax.set_ylabel('Unmet Demand (rides)', color='#6b6b8a', fontsize=9)
        ax.set_xticks(range(0, 24))
        ax.tick_params(colors='#6b6b8a', labelsize=8)
        ax.spines[['top','right','left','bottom']].set_color('#1e1e2e')
        ax.legend(facecolor='#111120', labelcolor='#b0aec8', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col_r:
        st.markdown("<div class='section-title'>Reduction % by Hour</div>", unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor('#111120')
        ax.set_facecolor('#111120')
        bar_colors = ['#f6c90e' if x >= 50 else '#2a2a4a'
                      for x in rebalance_df['shortfall_reduction_pct']]
        ax.barh(rebalance_df['hour'], rebalance_df['shortfall_reduction_pct'],
                color=bar_colors, edgecolor='#0a0a0f', height=0.7)
        ax.axvline(x=50, color='#6b6b8a', linestyle='--', linewidth=1)
        ax.set_xlabel('% Reduction', color='#6b6b8a', fontsize=9)
        ax.set_ylabel('Hour', color='#6b6b8a', fontsize=9)
        ax.set_yticks(range(0, 24))
        ax.tick_params(colors='#6b6b8a', labelsize=8)
        ax.spines[['top','right','left','bottom']].set_color('#1e1e2e')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.markdown("<div class='section-title' style='margin-top:1.5rem'>Hour-by-Hour Breakdown</div>", unsafe_allow_html=True)
    display_df = rebalance_df.copy()
    display_df.columns = ['Hour', 'Undersupplied Zones', 'Oversupplied Zones',
                          'Unmet Demand', 'Rides Transferred', 'Remaining Shortfall', 'Reduction %']
    st.dataframe(
        display_df.style
            .background_gradient(subset=['Reduction %'], cmap='YlOrRd')
            .format({'Reduction %': '{:.1f}%', 'Unmet Demand': '{:,}',
                     'Rides Transferred': '{:,}', 'Remaining Shortfall': '{:,}'}),
        use_container_width=True,
        hide_index=True
    )