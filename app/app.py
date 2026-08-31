import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import plotly.graph_objects as go
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent
import warnings
warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NYC Urban Mobility Intelligence",
    page_icon="🗽",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Design tokens (used by both CSS and Plotly charts below) ───────────────────
COLORS = {
    'bg': '#F7F3EC', 'card': '#FFFFFF', 'border': '#E8E1D3',
    'text': '#1A1A1A', 'muted': '#8B8879',
    'coral': '#D8552E', 'olive': '#6B7A3D', 'amber': '#E8A33D', 'pink': '#C6547E',
    'neutral_bar': '#EDE6D6',
}

def style_fig(fig, height=320, showlegend=False):
    """Applies the shared light-theme layout to every Plotly chart in the app."""
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(family='DM Mono', color=COLORS['muted'], size=10),
        margin=dict(l=10, r=10, t=30, b=10),
        height=height,
        showlegend=showlegend,
        legend=dict(font=dict(size=9), orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
    )
    fig.update_xaxes(gridcolor=COLORS['border'], tickfont=dict(size=9), zeroline=False)
    fig.update_yaxes(gridcolor=COLORS['border'], tickfont=dict(size=9), zeroline=False)
    return fig

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://api.fontshare.com/v2/css?f[]=general-sans@400,500,600,700&display=swap');
  @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Space+Grotesk:wght@600;700&family=Syne:wght@700;800&display=swap');
  :root {
    --bg-page: #F7F3EC;
    --bg-card: #FFFFFF;
    --border-hairline: #E8E1D3;
    --text-primary: #1A1A1A;
    --text-secondary: #8B8879;
    --accent-coral: #D8552E;
    --accent-olive: #6B7A3D;
    --accent-amber: #E8A33D;
    --accent-pink: #C6547E;
  }

  html, body, [class*="css"], p, label, div { font-family: 'General Sans', sans-serif; }
  .hero-title, .metric-value { font-family: 'Space Grotesk', sans-serif !important; }

  .stApp { background: var(--bg-page); color: var(--text-primary); }
  .block-container { padding-top: 1.5rem; max-width: 1200px; }

  #MainMenu { visibility: hidden; }
  footer { visibility: hidden; }
  header[data-testid="stHeader"] { background: transparent; }

  div[data-testid="stButton"] button {
    border-radius: 999px !important;
    font-family: 'General Sans', sans-serif !important;
    font-weight: 600 !important;
    border: 1px solid var(--border-hairline) !important;
    background: var(--bg-card) !important;
    color: var(--text-primary) !important;
    transition: all 0.2s ease;
  }
  div[data-testid="stButton"] button:hover {
    background: rgba(216,85,46,0.08) !important;
    border-color: var(--accent-coral) !important;
  }
  div[data-testid="stButton"] button[kind="primary"] {
    background: var(--accent-coral) !important;
    color: #FFFFFF !important;
    border-color: var(--accent-coral) !important;
  }

  .eyebrow-badge {
    display: inline-block;
    font-family: 'DM Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    background: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 999px;
    padding: 4px 12px;
    color: var(--text-secondary);
    margin-bottom: 12px;
  }

  .metric-card {
    background: var(--bg-card);
    border-top: 3px solid var(--card-accent, var(--accent-coral));
    border-radius: 16px;
    padding: 1.4rem 1.6rem;
    opacity: 0;
    animation: fadeUp 0.5s ease forwards;
    transition: transform 0.25s ease, box-shadow 0.25s ease;
  }
  .metric-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 12px 24px rgba(26,26,26,0.08);
  }
  @keyframes fadeUp {
    from { opacity: 0; transform: translateY(12px); }
    to { opacity: 1; transform: translateY(0); }
  }
  .metric-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-secondary);
    margin-bottom: 0.5rem;
  }
  .metric-value {
    font-size: 2rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1;
  }
  .metric-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-secondary);
    margin-top: 0.4rem;
  }

  .section-title {
    font-family: 'Syne', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--accent-coral);
    text-transform: uppercase;
    border-bottom: 1px solid var(--border-hairline);
    padding-bottom: 0.5rem;
    margin-bottom: 1.2rem;
  }

  .hero-title {
    font-size: 3.2rem;
    font-weight: 700;
    line-height: 1.05;
    color: var(--text-primary);
  }
  .hero-accent { color: var(--accent-coral); }
  .hero-sub {
    font-family: 'DM Mono', monospace;
    font-size: 0.82rem;
    color: var(--text-secondary);
    letter-spacing: 0.08em;
    margin-top: 0.8rem;
  }

  .insight-box {
    background: var(--bg-card);
    border-left: 3px solid var(--accent-coral);
    border-radius: 0 8px 8px 0;
    padding: 0.9rem 1.2rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-secondary);
    margin: 0.6rem 0;
  }

  div[data-testid="stSelectbox"] label,
  div[data-testid="stSlider"] label { color: var(--text-secondary) !important; font-size: 0.82rem; }

  div[data-baseweb="select"] {
    background: var(--bg-card) !important;
    border-color: var(--border-hairline) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
  }

  div[role="radiogroup"] label {
    font-family: 'General Sans', sans-serif !important;
  }

  div[data-testid="stMetric"] { display: none; }

  hr { border-color: var(--border-hairline); }
</style>
""", unsafe_allow_html=True)

# ── Load core data (required — app can't run without these) ───────────────────
@st.cache_data
def load_data():
    demand = pd.read_parquet(BASE_DIR / 'data' / 'processed' / 'demand_features.parquet')
    rebalance = pd.read_parquet(BASE_DIR / 'data' / 'processed' / 'rebalancing_results.parquet')
    with open(BASE_DIR / 'models' / 'app_stats.pkl', 'rb') as f:
        stats = pickle.load(f)
    model = xgb.XGBRegressor()
    model.load_model(str(BASE_DIR / 'models' / 'xgb_model.json'))
    return demand, rebalance, stats, model

try:
    demand_top, rebalance_df, stats, model = load_data()
except FileNotFoundError as e:
    st.error(
        f"Couldn't load a required data or model file: `{e.filename}`.\n\n"
        "Make sure `data/processed/demand_features.parquet`, `data/processed/rebalancing_results.parquet`, "
        "`models/app_stats.pkl`, and `models/xgb_model.json` all exist relative to the project root."
    )
    st.stop()
except Exception as e:
    st.error(f"Something went wrong loading the app's data: {e}")
    st.stop()

# ── Load walk-forward comparison results (optional — degrades gracefully) ─────
@st.cache_data
def load_comparison_data():
    path = BASE_DIR / 'data' / 'processed' / 'baseline_comparison.pkl'
    if not path.exists():
        return None
    try:
        with open(path, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return None

comparison = load_comparison_data()

def get_xgb_stats(comp):
    if comp is None:
        return None
    row = comp['summary'][comp['summary']['model'] == 'XGBoost']
    if row.empty:
        return None
    r = row.iloc[0]
    return {'mae': r['mae'], 'wape': r['wape']}

xgb_stats = get_xgb_stats(comparison)

ZONE_NAMES = {
    237: "Upper East Side S", 161: "Midtown Center",
    236: "Upper East Side N", 132: "JFK Airport",
    186: "Penn Station/Madison Sq W", 230: "Times Sq/Theatre District",
    162: "Midtown East", 142: "Lincoln Square E",
    138: "LaGuardia Airport", 163: "Midtown North"
}

# ── Top navigation ────────────────────────────────────────────────────────────
if 'page' not in st.session_state:
    st.session_state.page = "Overview"

pages = ["Overview", "Demand Explorer", "Demand Forecast", "Model Comparison", "Rebalancing Simulation"]

top_l, top_r = st.columns([2, 3])
with top_l:
    st.markdown("""
    <div style='padding: 1.2rem 0 0.2rem;'>
      <div style='font-family: "Space Grotesk"; font-size: 1.1rem; font-weight: 700;
                  color: #D8552E; letter-spacing: 0.04em;'>NYC MOBILITY</div>
      <div style='font-family: DM Mono; font-size: 0.65rem; color: #8B8879;
                  letter-spacing: 0.1em; margin-top: 2px;'>INTELLIGENCE PLATFORM</div>
    </div>
    """, unsafe_allow_html=True)
with top_r:
    st.markdown("""
    <div style='text-align:right; padding: 1.4rem 0 0.2rem; font-family: DM Mono;
                font-size: 0.68rem; color: #8B8879; line-height: 1.5;'>
      Dataset · NYC TLC Jan 2025 &nbsp;·&nbsp; Model · XGBoost &nbsp;·&nbsp; Built by · Akanksha Nayak
    </div>
    """, unsafe_allow_html=True)

nav_cols = st.columns(len(pages))
for i, p in enumerate(pages):
    with nav_cols[i]:
        if st.button(p, key=f"nav_{p}", type="primary" if st.session_state.page == p else "secondary", use_container_width=True):
            st.session_state.page = p
            st.rerun()

st.markdown("<hr style='margin-top:1rem'>", unsafe_allow_html=True)

page = st.session_state.page

# ── Page content — wrapped in a single st.empty() container so Streamlit ──────
# ── replaces it atomically on each page switch. ────────────────────────────────
page_container = st.empty()

with page_container.container():

    # ═══════════════════════════════════════════════════════════════════════════
    # PAGE 1 — OVERVIEW
    # ═══════════════════════════════════════════════════════════════════════════
    if page == "Overview":
        st.markdown("""
        <div style='padding: 2rem 0 2.5rem;'>
          <div class='eyebrow-badge'>◆ Demand Intelligence Platform</div><br>
          <div class='hero-title'>Urban Mobility<br><span class='hero-accent'>Demand Intelligence</span></div>
          <div class='hero-sub'>NYC YELLOW TAXI · JANUARY 2025 · 10 HIGH-DEMAND ZONES</div>
        </div>
        """, unsafe_allow_html=True)

        if xgb_stats is not None:
            error_value = f"{xgb_stats['mae']:.1f} rides/hr"
            error_sub = f"XGBoost · WAPE {xgb_stats['wape']*100:.1f}% · 3-fold walk-forward"
        else:
            error_value = "Not yet run"
            error_sub = "Run baseline_comparison.py to populate this"

        c1, c2, c3, c4 = st.columns(4)
        cards = [
            (c1, "Total Trips Analyzed", "2.82M", "January 2025, NYC", "amber"),
            (c2, "Model Error (MAE)", error_value, error_sub, "olive"),
            (c3, "Shortfall Reduced", "53.4%", "via rebalancing simulation", "coral"),
            (c4, "Rides Recovered", "104K", "per day, across 10 zones", "pink"),
        ]
        for i, (col, label, value, sub, accent) in enumerate(cards):
            with col:
                st.markdown(f"""
                <div class='metric-card' style='--card-accent: var(--accent-{accent}); animation-delay: {i*0.08}s;'>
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

            fig = go.Figure(data=go.Heatmap(
                z=pivot.values,
                x=pivot.columns,
                y=pivot.index,
                colorscale=[[0, COLORS['bg']], [0.5, COLORS['amber']], [1, COLORS['coral']]],
                hovertemplate='%{y}, %{x}:00<br>%{z:.0f} rides/hr<extra></extra>',
                colorbar=dict(title='Rides/hr', tickfont=dict(color=COLORS['muted'], size=10)),
            ))
            style_fig(fig, height=320)
            fig.update_layout(xaxis_title='Hour of day', yaxis_title='')
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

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

    # ═══════════════════════════════════════════════════════════════════════════
    # PAGE 2 — DEMAND EXPLORER
    # ═══════════════════════════════════════════════════════════════════════════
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

            if view_type == "Hourly Pattern":
                hourly_avg = zone_data.groupby('hour')['ride_count'].mean()
                rush = [7,8,9,17,18,19]
                bar_colors = [COLORS['coral'] if h in rush else COLORS['neutral_bar'] for h in hourly_avg.index]
                fig = go.Figure(go.Bar(
                    x=hourly_avg.index, y=hourly_avg.values, marker_color=bar_colors,
                    hovertemplate='%{x}:00 — %{y:.0f} rides/hr<extra></extra>'
                ))
                style_fig(fig, height=340)
                fig.update_layout(
                    title=dict(text=f'Hourly Pattern — {ZONE_NAMES.get(selected_zone)}', font=dict(size=13, color=COLORS['text'])),
                    xaxis=dict(title='Hour of day', tickmode='linear', dtick=1),
                    yaxis_title='Avg rides/hour'
                )
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

            elif view_type == "Full Month Timeline":
                ts = zone_data.set_index('ds').sort_index()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=ts.index, y=ts['ride_count'], mode='lines',
                                          line=dict(color=COLORS['neutral_bar'], width=1),
                                          name='Hourly', hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
                fig.add_trace(go.Scatter(x=ts.index, y=ts['rolling_24h'], mode='lines',
                                          line=dict(color=COLORS['coral'], width=2.5),
                                          name='24h rolling avg', hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
                style_fig(fig, height=340, showlegend=True)
                fig.update_layout(
                    title=dict(text=f'Full Month — {ZONE_NAMES.get(selected_zone)}', font=dict(size=13, color=COLORS['text'])),
                    xaxis_title='Date', yaxis_title='Rides/hour'
                )
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

            elif view_type == "Day Comparison":
                day_order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
                day_avg = zone_data.groupby('day_name')['ride_count'].mean().reindex(day_order)
                bar_colors = [COLORS['coral'] if d in ['Friday','Thursday'] else COLORS['neutral_bar'] for d in day_order]
                fig = go.Figure(go.Bar(
                    x=day_avg.index, y=day_avg.values, marker_color=bar_colors,
                    hovertemplate='%{x} — %{y:.0f} rides/hr<extra></extra>'
                ))
                style_fig(fig, height=340)
                fig.update_layout(
                    title=dict(text=f'Day of Week Pattern — {ZONE_NAMES.get(selected_zone)}', font=dict(size=13, color=COLORS['text'])),
                    xaxis_title='Day of week', yaxis_title='Avg rides/hour'
                )
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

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

    # ═══════════════════════════════════════════════════════════════════════════
    # PAGE 3 — DEMAND FORECAST
    # ═══════════════════════════════════════════════════════════════════════════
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

            if xgb_stats is not None:
                perf_html = f"MAE: {xgb_stats['mae']:.1f} rides/hr<br>WAPE: {xgb_stats['wape']*100:.1f}%<br><span style='font-size:0.7rem'>(3-fold walk-forward vs. Seasonal-Naive &amp; Prophet)</span>"
            else:
                perf_html = "Run baseline_comparison.py to populate validated performance metrics."

            st.markdown(f"""
            <div class='insight-box'>
              <strong style='color:#D8552E'>Model</strong><br>XGBoost Regressor<br><br>
              <strong style='color:#D8552E'>Features</strong><br>
              Hour · Day · Rush flag · Weekend flag · Zone ID · 7-day lag · 24h rolling avg<br><br>
              <strong style='color:#D8552E'>Performance</strong><br>
              {perf_html}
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

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=zone_test.index, y=zone_test['ride_count'], mode='lines',
                                      fill='tozeroy', fillcolor='rgba(107,122,61,0.12)',
                                      line=dict(color=COLORS['olive'], width=1.5), name='Actual demand',
                                      hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
            fig.add_trace(go.Scatter(x=zone_test.index, y=zone_test['predicted'], mode='lines',
                                      line=dict(color=COLORS['coral'], width=2, dash='dash'), name='Predicted demand',
                                      hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
            style_fig(fig, height=340, showlegend=True)
            fig.update_layout(
                title=dict(text=f'Actual vs Predicted — {ZONE_NAMES.get(forecast_zone)} (Last Week of Jan)',
                           font=dict(size=13, color=COLORS['text'])),
                xaxis_title='Date', yaxis_title='Rides per hour'
            )
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

            m1, m2, m3 = st.columns(3)
            avg_actual = zone_test['ride_count'].mean()
            # Note: zone_mae / avg_actual is mathematically WAPE for this window — displaying it
            # honestly as WAPE instead of dressing it up as "accuracy" (which regression doesn't have).
            zone_wape = (zone_mae / avg_actual) * 100 if avg_actual else 0
            for col, label, val, sub in [
                (m1, "Zone MAE", f"{zone_mae:.1f}", "rides/hour error"),
                (m2, "Zone WAPE", f"{zone_wape:.1f}%", "for this zone, this window"),
                (m3, "Avg Actual Demand", f"{avg_actual:.0f}", "rides/hour (test week)"),
            ]:
                with col:
                    st.markdown(f"""
                    <div class='metric-card' style='padding: 1rem 1.2rem;'>
                      <div class='metric-label'>{label}</div>
                      <div class='metric-value' style='font-size:1.5rem'>{val}</div>
                      <div class='metric-sub'>{sub}</div>
                    </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>Feature Importance</div>", unsafe_allow_html=True)
        if comparison is not None:
            fi = comparison['feature_importance'].sort_values('importance', ascending=True)
            fig = go.Figure(go.Bar(
                x=fi['importance'], y=fi['feature'], orientation='h',
                marker_color=COLORS['coral'],
                hovertemplate='%{y}: %{x:.3f}<extra></extra>'
            ))
            style_fig(fig, height=280)
            fig.update_layout(xaxis_title='Relative importance', yaxis_title='')
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
            st.caption("Hour of day dominates — makes sense for a demand curve this peaked. `is_weekend` contributes ~0, since `hour` and `dayofweek` already capture that signal.")
        else:
            st.info("Run `src/baseline_comparison.py` to populate feature importance.")

    # ═══════════════════════════════════════════════════════════════════════════
    # PAGE 4 — MODEL COMPARISON
    # ═══════════════════════════════════════════════════════════════════════════
    elif page == "Model Comparison":
        st.markdown("<div class='hero-title' style='font-size:2rem; padding: 1.5rem 0 2rem;'>Model <span class='hero-accent'>Comparison</span></div>", unsafe_allow_html=True)

        if comparison is None:
            st.warning("No comparison results found. Run `src/baseline_comparison.py` from the project root to generate this page's data.")
        else:
            summary = comparison['summary']
            model_colors = {'Seasonal-Naive': COLORS['neutral_bar'], 'Prophet': COLORS['amber'], 'XGBoost': COLORS['coral']}
            model_order = ['Seasonal-Naive', 'Prophet', 'XGBoost']

            cols = st.columns(3)
            for i, m in enumerate(model_order):
                row = summary[summary['model'] == m]
                if row.empty:
                    continue
                r = row.iloc[0]
                accent = 'coral' if m == 'XGBoost' else ('amber' if m == 'Prophet' else 'olive')
                with cols[i]:
                    st.markdown(f"""
                    <div class='metric-card' style='--card-accent: var(--accent-{accent}); animation-delay: {i*0.08}s;'>
                      <div class='metric-label'>{m}</div>
                      <div class='metric-value'>{r['mae']:.1f}</div>
                      <div class='metric-sub'>MAE, rides/hr · WAPE {r['wape']*100:.1f}%</div>
                    </div>
                    """, unsafe_allow_html=True)

            st.markdown("<div style='height:2rem'></div>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>MAE by Fold — Consistency, Not Just Average</div>", unsafe_allow_html=True)

            fold_results = comparison['fold_results']
            fig = go.Figure()
            for m in model_order:
                sub = fold_results[fold_results['model'] == m]
                fig.add_trace(go.Bar(x=sub['fold'], y=sub['mae'], name=m, marker_color=model_colors[m],
                                      hovertemplate='%{x} — %{y:.1f} MAE<extra></extra>'))
            style_fig(fig, height=340, showlegend=True)
            fig.update_layout(barmode='group', xaxis_title='', yaxis_title='MAE (rides/hr)')
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

            xgb_row = summary[summary['model'] == 'XGBoost'].iloc[0]
            prophet_row = summary[summary['model'] == 'Prophet'].iloc[0]
            naive_row = summary[summary['model'] == 'Seasonal-Naive'].iloc[0]
            vs_prophet = (1 - xgb_row['mae'] / prophet_row['mae']) * 100
            vs_naive = (1 - xgb_row['mae'] / naive_row['mae']) * 100

            st.markdown(f"""
            <div class='insight-box' style='margin-top:1.2rem; font-size:0.85rem;'>
              <strong style='color:#D8552E'>Bottom line</strong><br>
              XGBoost wins all 3 folds, cutting MAE by ~{vs_prophet:.0f}% vs. Prophet (best baseline)
              and ~{vs_naive:.0f}% vs. Seasonal-Naive. Prophet's fold-to-fold swing is wider than XGBoost's —
              it needs more training history to stabilize its weekly seasonality, which matters for a model
              that might not always see a full month of data in production.
            </div>
            """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════════════════════════
    # PAGE 5 — REBALANCING SIMULATION
    # ═══════════════════════════════════════════════════════════════════════════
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
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rebalance_df['hour'], y=rebalance_df['total_unmet_demand'],
                                      mode='lines', fill='tozeroy', fillcolor='rgba(232,163,61,0.35)',
                                      line=dict(color=COLORS['amber'], width=1.5), name='Before rebalancing',
                                      hovertemplate='Hour %{x} — %{y:,.0f} unmet<extra></extra>'))
            fig.add_trace(go.Scatter(x=rebalance_df['hour'], y=rebalance_df['remaining_shortfall'],
                                      mode='lines', fill='tozeroy', fillcolor='rgba(216,85,46,0.5)',
                                      line=dict(color=COLORS['coral'], width=1.5), name='After rebalancing',
                                      hovertemplate='Hour %{x} — %{y:,.0f} unmet<extra></extra>'))
            style_fig(fig, height=340, showlegend=True)
            fig.update_layout(xaxis=dict(title='Hour of day', tickmode='linear', dtick=1),
                              yaxis_title='Unmet demand (rides)')
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

        with col_r:
            st.markdown("<div class='section-title'>Reduction % by Hour</div>", unsafe_allow_html=True)
            bar_colors = [COLORS['coral'] if x >= 50 else COLORS['neutral_bar']
                          for x in rebalance_df['shortfall_reduction_pct']]
            fig = go.Figure(go.Bar(
                y=rebalance_df['hour'], x=rebalance_df['shortfall_reduction_pct'],
                orientation='h', marker_color=bar_colors,
                hovertemplate='Hour %{y} — %{x:.1f}% reduction<extra></extra>'
            ))
            fig.add_vline(x=50, line_dash='dash', line_color=COLORS['muted'], line_width=1)
            style_fig(fig, height=340)
            fig.update_layout(xaxis_title='% Reduction', yaxis=dict(title='Hour', tickmode='linear', dtick=1))
            st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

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