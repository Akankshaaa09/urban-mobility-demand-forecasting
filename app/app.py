import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore')
BASE_DIR = Path(__file__).resolve().parent.parent

st.set_page_config(page_title="NYC Urban Mobility Intelligence", page_icon="🗽",
                   layout="wide", initial_sidebar_state="collapsed")

# Works on both old and new Streamlit (use_container_width was replaced by width="stretch")
_v = tuple(int(p) for p in st.__version__.split(".")[:2])
STRETCH = {"width": "stretch"} if _v >= (1, 52) else {"use_container_width": True}

C = dict(page='#F6F1E7', card='#FFFFFF', line='#E9E2D3', ink='#111111', mute='#8A8578',
         coral='#E4572E', pink='#F4A9C8', olive='#A8B968', blue='#B9C8F2', yellow='#F6D86B',
         grey='#E6E1D6', hatch='#C9C2B2')
TINTS = {'yellow': ('#FBF0C4', '#E8B93A'), 'olive': ('#E7EDCB', '#8FA14A'),
         'pink': ('#FBE0EC', '#E884AD'), 'blue': ('#E3EAFB', '#7F97E0')}

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,600;0,9..144,800;1,9..144,600;1,9..144,800&family=Inter+Tight:wght@400;500;600;700&family=DM+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stApp, p, label { font-family: 'Inter Tight', sans-serif !important; color: #111; }
.stApp { background: #F6F1E7; }
.block-container { padding-top: 1.4rem !important; max-width: 1220px; }
#MainMenu, footer, .stDeployButton, [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent !important; }
@keyframes up { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes pop { from { opacity: 0; transform: scale(.92); } to { opacity: 1; transform: none; } }
.up { animation: up .7s ease both; } .up2 { animation: up .7s .12s ease both; }
.mono, .lab, .eyebrow { font-family: 'DM Mono', monospace !important; font-size: 11px; letter-spacing: .09em; text-transform: uppercase; color: #8A8578; }
.eyebrow { display: inline-block; background: #fff; border: 1px solid #E9E2D3; border-radius: 999px; padding: 6px 13px; }
.dot { display: inline-block; width: 7px; height: 7px; border-radius: 50%; background: #E4572E; margin-right: 8px; }
.mega { font-family: 'Fraunces', serif !important; font-weight: 800; font-size: clamp(2.6rem, 5.4vw, 4.8rem); line-height: .98; letter-spacing: -.035em; margin: 18px 0 16px; }
.mega em, .title em { color: #E4572E; font-style: italic; }
.title { font-family: 'Fraunces', serif !important; font-weight: 800; font-size: clamp(2rem, 3.6vw, 3rem); line-height: 1; letter-spacing: -.03em; margin: 10px 0 10px; }
.dek { font-size: 15px; color: #5E5A4F; line-height: 1.7; max-width: 560px; }
.pill { display: inline-block; background: #fff; border: 1px solid #E9E2D3; border-radius: 999px; padding: 6px 14px; margin-left: 8px; font-family: 'DM Mono', monospace; font-size: 11px; color: #5E5A4F; }
.brand { font-family: 'Fraunces', serif; font-weight: 800; font-size: 22px; letter-spacing: -.02em; }

/* nav + buttons: black active pill, white inactive pills */
div[data-testid="stButton"] button { border-radius: 999px !important; font-weight: 600 !important; font-size: 13.5px !important;
  padding: 9px 16px !important; border: 1px solid #E9E2D3 !important; background: #fff !important; color: #111 !important; transition: all .2s ease; }
div[data-testid="stButton"] button:hover { border-color: #E4572E !important; color: #E4572E !important; transform: translateY(-1px); }
div[data-testid="stButton"] button p, div[data-testid="stButton"] button span { color: inherit !important; }
div[data-testid="stButton"] button[kind="primary"], div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] { background: #111 !important; color: #fff !important; border-color: #111 !important; }
div[data-testid="stButton"] button[kind="primary"] *, div[data-testid="stButton"] button[data-testid="stBaseButton-primary"] * { color: #fff !important; }
div[data-testid="stButton"] button[kind="primary"]:hover, div[data-testid="stButton"] button[data-testid="stBaseButton-primary"]:hover { background: #E4572E !important; border-color: #E4572E !important; color: #fff !important; }

/* cards */
div[data-testid="stVerticalBlockBorderWrapper"] > div { background: #fff !important; border: 1px solid #E9E2D3 !important;
  border-radius: 24px !important; padding: 22px 24px !important; }
.kpi { background: var(--tint); border-radius: 20px; padding: 20px 22px; height: 100%; animation: pop .5s ease both; transition: transform .25s ease, box-shadow .25s ease; }
.kpi:hover { transform: translateY(-4px); box-shadow: 0 14px 28px rgba(17,17,17,.08); }
.kpi .val { font-family: 'Fraunces', serif; font-weight: 800; font-size: 2.3rem; letter-spacing: -.03em; line-height: 1.05; margin: 8px 0 4px; }
.kpi .sub { font-size: 12.5px; color: #5E5A4F; }
.seg { display: flex; gap: 5px; margin-top: 14px; }
.seg i { flex: 1; height: 20px; border-radius: 7px; background: rgba(17,17,17,.07); }
.seg i.on { background: var(--deep); } .seg i.half { background: var(--deep); opacity: .45; }
.card-hed { font-family: 'Fraunces', serif; font-weight: 800; font-size: 1.35rem; letter-spacing: -.02em; margin-bottom: 6px; }
.find { display: flex; gap: 16px; align-items: baseline; padding: 13px 0; border-top: 1px solid #E9E2D3; }
.find span { font-family: 'DM Mono', monospace; font-size: 11px; color: #8A8578; }
.find p { margin: 0; font-size: 14.5px; line-height: 1.5; }
.dark { background: #141414; color: #fff; border-radius: 24px; padding: 24px 26px; }
.dark .h { font-family: 'Fraunces', serif; font-weight: 800; font-size: 1.5rem; line-height: 1.15; letter-spacing: -.02em; margin: 8px 0 8px; }
.dark p { color: #bdb8ab; font-size: 13.5px; line-height: 1.65; margin: 0; } .dark em { color: #F4A9C8; font-style: normal; }
.note { background: #fff; border: 1px solid #E9E2D3; border-left: 4px solid #E4572E; border-radius: 4px 16px 16px 4px; padding: 14px 18px; font-size: 13.5px; line-height: 1.7; color: #5E5A4F; }
div[data-baseweb="select"] > div { border-radius: 14px !important; background: #fff !important; border-color: #E9E2D3 !important; }
hr { border-color: #E9E2D3 !important; }
@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } }
</style>
""", unsafe_allow_html=True)


def style_fig(fig, height=320, showlegend=False):
    fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                      font=dict(family='Inter Tight', color=C['mute'], size=11),
                      margin=dict(l=8, r=8, t=26, b=8), height=height, showlegend=showlegend,
                      legend=dict(font=dict(size=11), orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
                      hoverlabel=dict(bgcolor=C['ink'], bordercolor=C['ink'], font=dict(color='#fff', family='Inter Tight')))
    try:
        fig.update_layout(barcornerradius=8)  # newer plotly only
    except Exception:
        pass
    fig.update_xaxes(gridcolor='#F0EADD', linecolor=C['line'], tickfont=dict(size=10), zeroline=False)
    fig.update_yaxes(gridcolor='#F0EADD', linecolor=C['line'], tickfont=dict(size=10), zeroline=False)
    return fig


def show(fig, height=320, showlegend=False):
    st.plotly_chart(style_fig(fig, height, showlegend), config={'displayModeBar': False}, **STRETCH)


def hatched(colors, hatch_mask):
    """Bar marker: solid colour, or hatched 'empty' look (like the pastel dashboard inspo) where mask is True."""
    return dict(color=colors, pattern=dict(shape=['/' if m else '' for m in hatch_mask],
                                           fgcolor=C['hatch'], size=7, solidity=0.3))


def kpi(label, value, sub, tint, bar=None, delay=0):
    bg, deep = TINTS[tint]
    seg = ''
    if bar is not None:
        n, f = 10, bar / 10
        seg = "<div class='seg'>" + ''.join(
            f"<i class='{'on' if k + 1 <= f else ('half' if k < f else '')}'></i>" for k in range(n)) + "</div>"
    st.markdown(f"<div class='kpi' style='--tint:{bg};--deep:{deep};animation-delay:{delay}s'>"
                f"<div class='lab'>{label}</div><div class='val'>{value}</div><div class='sub'>{sub}</div>{seg}</div>",
                unsafe_allow_html=True)


def page_head(num, name, title, dek):
    st.markdown(f"<div class='up'><span class='mono'>{num} / {name}</span><div class='title'>{title}</div>"
                f"<div class='dek'>{dek}</div></div><div style='height:22px'></div>", unsafe_allow_html=True)


def gauge(pct, n=12):
    """Half-circle of chunky pastel segments, filled to pct (same idea as the 'overall progress' inspo)."""
    cx, cy, r1, r2, half = 230, 232, 124, 200, 4.8
    palette = [C['pink'], C['pink'], C['olive'], C['olive'], C['blue'], C['blue'],
               C['yellow'], C['yellow'], C['pink'], C['olive'], C['blue'], C['yellow']]
    lit = pct / 100 * n
    segs = []
    for i in range(n):
        mid = 180 - (i + 0.5) * 180 / n
        pts = []
        for rad, ang in ((r1, mid + half), (r2, mid + half), (r2, mid - half), (r1, mid - half)):
            a = math.radians(ang)
            pts.append(f"{cx + rad * math.cos(a):.1f},{cy - rad * math.sin(a):.1f}")
        on = i + 1 <= lit
        partial = (not on) and i < lit
        col = palette[i] if (on or partial) else C['grey']
        op = 1 if on else (0.5 if partial else 0.9)
        segs.append(f"<polygon points='{' '.join(pts)}' fill='{col}' stroke='{col}' stroke-width='6' "
                    f"stroke-linejoin='round' opacity='{op}' style='animation:pop .5s {i * 0.05:.2f}s ease both'/>")
    return (f"<svg viewBox='0 0 460 258' width='100%' role='img' aria-label='{pct}% of unmet demand recovered'>"
            f"{''.join(segs)}<text x='230' y='206' text-anchor='middle' font-family='Fraunces, serif' font-size='66' "
            f"font-weight='800' fill='#111' letter-spacing='-2'>{pct}%</text>"
            f"<text x='230' y='238' text-anchor='middle' font-family='Inter Tight, sans-serif' font-size='15' "
            f"fill='#8A8578'>of unmet demand recovered</text></svg>")


# ── Data (unchanged) ──────────────────────────────────────────────────────────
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
    st.error(f"Couldn't load a required data or model file: `{e.filename}`.\n\n"
             "Make sure `data/processed/demand_features.parquet`, `data/processed/rebalancing_results.parquet`, "
             "`models/app_stats.pkl`, and `models/xgb_model.json` all exist relative to the project root.")
    st.stop()
except Exception as e:
    st.error(f"Something went wrong loading the app's data: {e}")
    st.stop()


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

ZONE_NAMES = {237: "Upper East Side S", 161: "Midtown Center", 236: "Upper East Side N", 132: "JFK Airport",
              186: "Penn Station/Madison Sq W", 230: "Times Sq/Theatre District", 162: "Midtown East",
              142: "Lincoln Square E", 138: "LaGuardia Airport", 163: "Midtown North"}
zone_fmt = lambda z: f"{z} · {ZONE_NAMES.get(z, 'Zone ' + str(z))}"
DAYS = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']

# ── Header + pill navigation ──────────────────────────────────────────────────
PAGES = ["Overview", "Demand Explorer", "Demand Forecast", "Model Comparison", "Rebalancing Simulation"]
if 'page' not in st.session_state:
    st.session_state.page = "Overview"


def go_to(p):
    st.session_state.page = p


hl, hr_ = st.columns([1, 2])
hl.markdown("<div class='brand'><span class='dot'></span>NYC Mobility</div>", unsafe_allow_html=True)
hr_.markdown("<div style='text-align:right'><span class='pill'>NYC TLC · Jan 2025</span><span class='pill'>XGBoost</span>"
             "<span class='pill'>Built by Akanksha Nayak</span></div>", unsafe_allow_html=True)
st.write("")
page = st.session_state.page
for col, p in zip(st.columns(len(PAGES)), PAGES):
    with col:
        st.button(p, key=f"nav_{p}", type="primary" if page == p else "secondary",
                  on_click=go_to, args=(p,), **STRETCH)
st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)

page_container = st.empty()
with page_container.container():

    # ═══ OVERVIEW ═════════════════════════════════════════════════════════════
    if page == "Overview":
        if xgb_stats is not None:
            err_val = f"{xgb_stats['mae']:.1f} rides/hr"
            err_sub = f"XGBoost · WAPE {xgb_stats['wape'] * 100:.1f}% · 3-fold walk-forward"
        else:
            err_val, err_sub = "Not yet run", "Run baseline_comparison.py to populate this"

        with st.container(border=True):
            left, right = st.columns([1.1, 1], gap="large", vertical_alignment="center")
            with left:
                st.markdown("""<div class='up'><span class='eyebrow'><span class='dot'></span>Demand intelligence platform</span>
                <div class='mega'>Rush hour <em>more than doubles</em> demand.</div>
                <div class='dek'>NYC yellow taxis, January 2025, ten high-demand zones. In simulation, moving rides between zones
                recovers 53.4% of the demand that goes unmet.</div></div>""", unsafe_allow_html=True)
            with right:
                st.markdown(f"<div class='up2'>{gauge(53.4)}</div>", unsafe_allow_html=True)

        st.write("")
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1: kpi("Total trips analyzed", "2.82M", "January 2025, NYC", 'yellow', delay=0)
        with k2: kpi("Model error (MAE)", err_val, err_sub, 'olive', delay=.08)
        with k3: kpi("Shortfall reduced", "53.4%", "via rebalancing simulation", 'pink', bar=53.4, delay=.16)
        with k4: kpi("Rides recovered", "104K", "per day, across 10 zones", 'blue', delay=.24)

        st.write("")
        col_l, col_r = st.columns([3, 2], gap="medium")
        with col_l:
            with st.container(border=True):
                st.markdown("<div class='card-hed'>Demand heatmap, full month</div>", unsafe_allow_html=True)
                pivot = demand_top.groupby(['day_name', 'hour'])['ride_count'].mean().unstack().reindex(DAYS)
                fig = go.Figure(go.Heatmap(
                    z=pivot.values, x=pivot.columns, y=pivot.index, xgap=3, ygap=3,
                    colorscale=[[0, '#F6F1E7'], [0.4, C['yellow']], [0.72, C['pink']], [1, C['coral']]],
                    hovertemplate='%{y}, %{x}:00<br>%{z:.0f} rides/hr<extra></extra>',
                    colorbar=dict(title='Rides/hr', thickness=12, tickfont=dict(size=10))))
                fig.update_layout(xaxis_title='Hour of day', yaxis_title='')
                show(fig, 330)
        with col_r:
            findings = ["Peak demand: Wed–Thu at 17:00–18:00", "Dead zone: 3–5am across all zones",
                        "Zone 237 (UES) is highest volume zone", "JFK (Zone 132) spikes on Friday evenings",
                        "Rush hour drives 2.1× baseline demand", "Weekend demand drops ~30% vs weekdays"]
            with st.container(border=True):
                st.markdown("<div class='card-hed'>Key findings</div>", unsafe_allow_html=True)
                st.markdown(''.join(f"<div class='find'><span>{i + 1:02d}</span><p>{t}</p></div>"
                                    for i, t in enumerate(findings)), unsafe_allow_html=True)
            st.write("")
            st.markdown("<div class='dark'><span class='mono' style='color:#8a8578'>Simulation</span>"
                        "<div class='h'>See what rebalancing <em>wins back</em></div>"
                        "<p>Hour by hour: unmet demand before and after, and where the biggest gains are.</p></div>",
                        unsafe_allow_html=True)
            st.button("Open the simulation  →", key="cta_sim", type="primary", on_click=go_to,
                      args=("Rebalancing Simulation",), **STRETCH)

    # ═══ DEMAND EXPLORER ══════════════════════════════════════════════════════
    elif page == "Demand Explorer":
        page_head("01", "Demand explorer", "Zone by zone, <em>hour by hour</em>.",
                  "Pick a zone and a view to see how demand moves through the day, the week and the month.")
        col1, col2 = st.columns([1, 3], gap="medium")
        with col1:
            with st.container(border=True):
                selected_zone = st.selectbox("Zone", options=stats['top_10_zones'], format_func=zone_fmt)
                view_type = st.radio("View", ["Hourly Pattern", "Full Month Timeline", "Day Comparison"])
        zone_data = demand_top[demand_top['PULocationID'] == selected_zone]
        zname = ZONE_NAMES.get(selected_zone, f"Zone {selected_zone}")
        with col2:
            with st.container(border=True):
                if view_type == "Hourly Pattern":
                    hourly = zone_data.groupby('hour')['ride_count'].mean()
                    rush = [7, 8, 9, 17, 18, 19]
                    fig = go.Figure(go.Bar(x=hourly.index, y=hourly.values,
                                           marker=hatched([C['coral'] if h in rush else C['blue'] for h in hourly.index],
                                                          [False] * len(hourly)),
                                           hovertemplate='%{x}:00, %{y:.0f} rides/hr<extra></extra>'))
                    fig.update_layout(xaxis=dict(title='Hour of day', tickmode='linear', dtick=1), yaxis_title='Avg rides/hour')
                    ttl = f"Hourly pattern · {zname}"
                elif view_type == "Full Month Timeline":
                    ts = zone_data.set_index('ds').sort_index()
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=ts.index, y=ts['ride_count'], mode='lines', name='Hourly',
                                             line=dict(color=C['blue'], width=1), hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
                    fig.add_trace(go.Scatter(x=ts.index, y=ts['rolling_24h'], mode='lines', name='24h rolling avg',
                                             line=dict(color=C['ink'], width=2.5), hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
                    fig.update_layout(xaxis_title='Date', yaxis_title='Rides/hour')
                    ttl = f"Full month · {zname}"
                else:
                    day_avg = zone_data.groupby('day_name')['ride_count'].mean().reindex(DAYS)
                    fig = go.Figure(go.Bar(x=day_avg.index, y=day_avg.values,
                                           marker=hatched([C['coral'] if d in ['Thursday', 'Friday'] else C['grey'] for d in DAYS],
                                                          [d not in ['Thursday', 'Friday'] for d in DAYS]),
                                           hovertemplate='%{x}, %{y:.0f} rides/hr<extra></extra>'))
                    fig.update_layout(xaxis_title='Day of week', yaxis_title='Avg rides/hour')
                    ttl = f"Day of week · {zname}"
                st.markdown(f"<div class='card-hed'>{ttl}</div>", unsafe_allow_html=True)
                show(fig, 340, showlegend=(view_type == "Full Month Timeline"))
            z = zone_data
            m1, m2, m3 = st.columns(3, gap="medium")
            lift = z[z['is_rush_hour'] == 1]['ride_count'].mean() / z[z['is_rush_hour'] == 0]['ride_count'].mean()
            with m1: kpi("Avg rides/hour", f"{z['ride_count'].mean():.0f}", "monthly average", 'yellow')
            with m2: kpi("Peak hour", f"{z.groupby('hour')['ride_count'].mean().idxmax()}:00", "highest demand hour", 'olive')
            with m3: kpi("Rush hour lift", f"{lift:.1f}×", "vs off-peak", 'pink')

    # ═══ DEMAND FORECAST ══════════════════════════════════════════════════════
    elif page == "Demand Forecast":
        page_head("02", "Demand forecast", "What the model <em>expects</em>, against what happened.",
                  "XGBoost predictions for the last week of January, checked against actual demand.")
        col1, col2 = st.columns([1, 3], gap="medium")
        with col1:
            with st.container(border=True):
                forecast_zone = st.selectbox("Zone", options=stats['top_10_zones'], format_func=zone_fmt)
            st.write("")
            if xgb_stats is not None:
                perf = (f"MAE {xgb_stats['mae']:.1f} rides/hr<br>WAPE {xgb_stats['wape'] * 100:.1f}%<br>"
                        "<span style='font-size:12px;color:#8A8578'>3-fold walk-forward vs. Seasonal-Naive &amp; Prophet</span>")
            else:
                perf = "Run baseline_comparison.py to populate validated performance metrics."
            st.markdown(f"""<div class='dark'><span class='mono' style='color:#8a8578'>Model</span>
              <div class='h' style='font-size:1.2rem'>XGBoost Regressor</div>
              <p><em>Features</em><br>Hour, day, rush flag, weekend flag, zone ID, 7-day lag, 24h rolling average</p>
              <p style='margin-top:12px'><em>Performance</em><br>{perf}</p></div>""", unsafe_allow_html=True)

        cutoff = pd.Timestamp('2025-01-23')
        feature_cols = ['hour', 'dayofweek', 'is_weekend', 'is_rush_hour', 'PULocationID', 'lag_7d', 'rolling_24h']
        test_data = demand_top[demand_top['ds'] >= cutoff].copy()
        test_data['predicted'] = np.maximum(model.predict(test_data[feature_cols]), 0)
        zt = test_data[test_data['PULocationID'] == forecast_zone].set_index('ds').sort_index()
        zone_mae = mean_absolute_error(zt['ride_count'], zt['predicted'])
        avg_actual = zt['ride_count'].mean()
        zone_wape = (zone_mae / avg_actual) * 100 if avg_actual else 0

        with col2:
            with st.container(border=True):
                st.markdown(f"<div class='card-hed'>Actual vs predicted · {ZONE_NAMES.get(forecast_zone)} (last week of Jan)</div>",
                            unsafe_allow_html=True)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=zt.index, y=zt['ride_count'], mode='lines', fill='tozeroy', name='Actual demand',
                                         fillcolor='rgba(185,200,242,0.45)', line=dict(color=C['blue'], width=1.5),
                                         hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
                fig.add_trace(go.Scatter(x=zt.index, y=zt['predicted'], mode='lines', name='Predicted demand',
                                         line=dict(color=C['ink'], width=2, dash='dash'),
                                         hovertemplate='%{y:.0f} rides/hr<extra></extra>'))
                fig.update_layout(xaxis_title='Date', yaxis_title='Rides per hour')
                show(fig, 340, showlegend=True)
            m1, m2, m3 = st.columns(3, gap="medium")
            with m1: kpi("Zone MAE", f"{zone_mae:.1f}", "rides/hour error", 'yellow')
            with m2: kpi("Zone WAPE", f"{zone_wape:.1f}%", "for this zone, this window", 'olive')
            with m3: kpi("Avg actual demand", f"{avg_actual:.0f}", "rides/hour (test week)", 'blue')

        st.write("")
        with st.container(border=True):
            st.markdown("<div class='card-hed'>Feature importance</div>", unsafe_allow_html=True)
            if comparison is not None:
                fi = comparison['feature_importance'].sort_values('importance', ascending=True)
                top = fi['importance'].max()
                fig = go.Figure(go.Bar(x=fi['importance'], y=fi['feature'], orientation='h',
                                       marker=hatched([C['coral'] if v == top else C['pink'] for v in fi['importance']],
                                                      [v < 0.01 for v in fi['importance']]),
                                       hovertemplate='%{y}: %{x:.3f}<extra></extra>'))
                fig.update_layout(xaxis_title='Relative importance', yaxis_title='')
                show(fig, 280)
                st.caption("Hour of day dominates, which makes sense for a demand curve this peaked. `is_weekend` "
                           "contributes ~0, since `hour` and `dayofweek` already capture that signal.")
            else:
                st.info("Run `src/baseline_comparison.py` to populate feature importance.")

    # ═══ MODEL COMPARISON ═════════════════════════════════════════════════════
    elif page == "Model Comparison":
        page_head("03", "Model comparison", "Does the fancy model <em>earn its place</em>?",
                  "XGBoost against two baselines, using 3-fold walk-forward validation so every fold is tested on the future.")
        if comparison is None:
            st.warning("No comparison results found. Run `src/baseline_comparison.py` from the project root to generate this page's data.")
        else:
            summary = comparison['summary']
            order = ['Seasonal-Naive', 'Prophet', 'XGBoost']
            mcol = {'Seasonal-Naive': C['grey'], 'Prophet': C['yellow'], 'XGBoost': C['coral']}
            tint = {'Seasonal-Naive': 'olive', 'Prophet': 'yellow', 'XGBoost': 'pink'}
            for i, (col, m) in enumerate(zip(st.columns(3, gap="medium"), order)):
                row = summary[summary['model'] == m]
                if row.empty:
                    continue
                r = row.iloc[0]
                with col: kpi(m, f"{r['mae']:.1f}", f"MAE, rides/hr · WAPE {r['wape'] * 100:.1f}%", tint[m], delay=i * .08)
            st.write("")
            with st.container(border=True):
                st.markdown("<div class='card-hed'>MAE by fold: consistency, not just the average</div>", unsafe_allow_html=True)
                fr = comparison['fold_results']
                fig = go.Figure()
                for m in order:
                    sub = fr[fr['model'] == m]
                    fig.add_trace(go.Bar(x=sub['fold'], y=sub['mae'], name=m,
                                         marker=hatched(mcol[m], [m == 'Seasonal-Naive'] * len(sub)),
                                         hovertemplate='%{x}: %{y:.1f} MAE<extra></extra>'))
                fig.update_layout(barmode='group', xaxis_title='', yaxis_title='MAE (rides/hr)')
                show(fig, 340, showlegend=True)
            x_, p_, n_ = (summary[summary['model'] == m].iloc[0] for m in ['XGBoost', 'Prophet', 'Seasonal-Naive'])
            vs_p, vs_n = (1 - x_['mae'] / p_['mae']) * 100, (1 - x_['mae'] / n_['mae']) * 100
            st.write("")
            st.markdown(f"""<div class='dark'><span class='mono' style='color:#8a8578'>Bottom line</span>
              <div class='h'>XGBoost wins all 3 folds, cutting MAE by <em>~{vs_p:.0f}%</em> vs. Prophet.</div>
              <p>That's against the best baseline, and ~{vs_n:.0f}% better than Seasonal-Naive. Prophet's fold-to-fold swing is wider
              than XGBoost's: it needs more training history to stabilize its weekly seasonality, which matters for a model that
              might not always see a full month of data in production.</p></div>""", unsafe_allow_html=True)

    # ═══ REBALANCING SIMULATION ═══════════════════════════════════════════════
    elif page == "Rebalancing Simulation":
        page_head("04", "Rebalancing simulation", "Moving rides to where they're <em>missing</em>.",
                  "Hour by hour, how much unmet demand a smarter fleet allocation wins back across the ten busiest zones.")
        c1, c2, c3 = st.columns(3, gap="medium")
        with c1: kpi("Avg shortfall reduction", "53.4%", "across all hours", 'pink', bar=53.4)
        with c2: kpi("Rides recovered / day", "104,597", "via smart rebalancing", 'blue')
        with c3: kpi("Best rebalancing window", "07:00", "highest impact hour", 'yellow')
        st.write("")
        col_l, col_r = st.columns([3, 2], gap="medium")
        with col_l:
            with st.container(border=True):
                st.markdown("<div class='card-hed'>Unmet demand, before vs after</div>", unsafe_allow_html=True)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=rebalance_df['hour'], y=rebalance_df['total_unmet_demand'], mode='lines',
                                         fill='tozeroy', fillcolor='rgba(246,216,107,0.55)', name='Before rebalancing',
                                         line=dict(color=C['yellow'], width=1.5),
                                         hovertemplate='Hour %{x}: %{y:,.0f} unmet<extra></extra>'))
                fig.add_trace(go.Scatter(x=rebalance_df['hour'], y=rebalance_df['remaining_shortfall'], mode='lines',
                                         fill='tozeroy', fillcolor='rgba(228,87,46,0.55)', name='After rebalancing',
                                         line=dict(color=C['coral'], width=1.5),
                                         hovertemplate='Hour %{x}: %{y:,.0f} unmet<extra></extra>'))
                fig.update_layout(xaxis=dict(title='Hour of day', tickmode='linear', dtick=1), yaxis_title='Unmet demand (rides)')
                show(fig, 340, showlegend=True)
        with col_r:
            with st.container(border=True):
                st.markdown("<div class='card-hed'>Reduction % by hour</div>", unsafe_allow_html=True)
                red = rebalance_df['shortfall_reduction_pct']
                fig = go.Figure(go.Bar(y=rebalance_df['hour'], x=red, orientation='h',
                                       marker=hatched([C['coral'] if v >= 50 else C['grey'] for v in red], [v < 50 for v in red]),
                                       hovertemplate='Hour %{y}: %{x:.1f}% reduction<extra></extra>'))
                fig.add_vline(x=50, line_dash='dash', line_color=C['mute'], line_width=1)
                fig.update_layout(xaxis_title='% reduction', yaxis=dict(title='Hour', tickmode='linear', dtick=1))
                show(fig, 340)

        st.markdown("<div style='height:18px'></div><span class='mono'>Detail</span>"
                    "<div class='card-hed' style='font-size:1.6rem;margin:6px 0 10px'>Hour-by-hour breakdown</div>",
                    unsafe_allow_html=True)
        display_df = rebalance_df.copy()
        display_df.columns = ['Hour', 'Undersupplied Zones', 'Oversupplied Zones', 'Unmet Demand',
                              'Rides Transferred', 'Remaining Shortfall', 'Reduction %']
        with st.container(border=True):
            st.dataframe(display_df.style.background_gradient(subset=['Reduction %'], cmap='OrRd')
                         .format({'Reduction %': '{:.1f}%', 'Unmet Demand': '{:,}',
                                  'Rides Transferred': '{:,}', 'Remaining Shortfall': '{:,}'}),
                         hide_index=True, **STRETCH)
