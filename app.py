"""Valora — an interactive California census-block value demo."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "house_price_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

st.set_page_config(
    page_title="Valora | Home Value Explorer",
    page_icon="⌂",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { --ink:#101b2d; --muted:#66758b; --blue:#3667f5; --mint:#8de0c1; --line:#e8edf4; }
    .stApp { background: #f4f7fb; color:var(--ink); font-family:'DM Sans',sans-serif; }
    [data-testid="stHeader"] { background:transparent; }
    [data-testid="stSidebar"] { background:#101b2d; }
    [data-testid="stSidebar"] * { color:#e8eef8 !important; }
    [data-testid="stSidebar"] [data-testid="stMetricValue"] { color:#fff !important; }
    .block-container { max-width:1240px; padding-top:2.2rem; padding-bottom:3rem; }
    h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:var(--ink); letter-spacing:-.035em; }
    .hero { position:relative; overflow:hidden; padding:2.25rem 2.5rem; border-radius:26px;
      background:linear-gradient(120deg,#101b2d 0%,#1a3150 62%,#1e5570 100%); color:white; margin-bottom:1.35rem; }
    .hero:after { content:''; position:absolute; width:280px; height:280px; right:7%; top:-55%; border-radius:50%;
      border:1px solid rgba(141,224,193,.3); box-shadow:0 0 0 38px rgba(141,224,193,.04),0 0 0 78px rgba(141,224,193,.035); }
    .hero-kicker { color:#9be6cb; font-size:.76rem; font-weight:700; letter-spacing:.16em; text-transform:uppercase; }
    .hero h1 { color:white !important; font-size:clamp(2rem,4vw,3.25rem); line-height:1.07; margin:.7rem 0 .65rem; }
    .hero-copy { color:#c8d5e5; font-size:1rem; max-width:660px; line-height:1.65; margin:0; }
    .hero-tag { display:inline-flex; margin-top:1.15rem; gap:.45rem; align-items:center; border:1px solid rgba(255,255,255,.18);
      border-radius:999px; padding:.38rem .75rem; color:#e5edf8; font-size:.76rem; background:rgba(255,255,255,.07); }
    .section-kicker { color:var(--blue); font-size:.72rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; margin-bottom:.25rem; }
    .section-title { font-family:'Manrope',sans-serif; color:var(--ink); font-weight:800; font-size:1.42rem; letter-spacing:-.035em; margin:0 0 .25rem; }
    .section-copy { color:var(--muted); font-size:.9rem; margin:0 0 1rem; }
    .surface { background:#fff; border:1px solid var(--line); border-radius:20px; padding:1.25rem 1.35rem; box-shadow:0 8px 28px rgba(19,37,66,.045); }
    .metric-card { background:#fff; border:1px solid var(--line); border-radius:17px; padding:1rem 1.15rem; min-height:104px; box-shadow:0 6px 20px rgba(19,37,66,.035); }
    .metric-label { color:var(--muted); font-size:.78rem; font-weight:600; }
    .metric-value { color:var(--ink); font:800 1.45rem 'Manrope',sans-serif; letter-spacing:-.04em; margin-top:.35rem; }
    .metric-note { color:#8290a2; font-size:.72rem; margin-top:.15rem; }
    .result-card { background:linear-gradient(135deg,#e7f8f1,#f2fbf7); border:1px solid #c8eddf; border-radius:20px; padding:1.5rem; }
    .result-label { color:#397c65; font-size:.76rem; text-transform:uppercase; font-weight:700; letter-spacing:.12em; }
    .result-value { color:#123c33; font:800 clamp(2rem,4vw,3.1rem) 'Manrope',sans-serif; letter-spacing:-.055em; margin:.3rem 0; }
    .result-note { color:#527a6c; font-size:.85rem; }
    .pill { display:inline-block; border-radius:99px; padding:.28rem .6rem; background:#eaf0ff; color:#3159c9; font-size:.72rem; font-weight:700; }
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button { background:#3667f5; color:#fff; border:0; border-radius:12px; padding:.7rem 1.25rem; font-weight:700; min-height:46px; box-shadow:0 7px 18px rgba(54,103,245,.2); }
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover { background:#2455e5; color:#fff; border:0; }
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div { border-radius:10px; border-color:#dce4ef; background:#fbfcfe; }
    [data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:14px; }
    .footer { border-top:1px solid var(--line); padding-top:1rem; color:#8693a4; font-size:.75rem; margin-top:2rem; }
    @media (max-width:700px) { .block-container {padding:1.1rem 1rem 2rem;} .hero {padding:1.6rem 1.35rem;border-radius:20px;} .hero:after {right:-30%;} }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("## ⌂ Valora")
    st.caption("HOUSING INSIGHTS · ML DEMO")
    st.markdown("---")
    st.markdown("**How it works**")
    st.caption("Enter census-block characteristics. The model combines income, housing, population and location signals to estimate a median value.")
    st.markdown("---")
    st.markdown("**Model**")
    st.markdown("Linear Regression")
    st.caption("Median imputation · Standard scaling")
    st.markdown("**Data**")
    st.markdown("California Housing · 20,640 records")
    st.caption("Historical census-block data. Not individual property or live market data.")

st.markdown(
    """
    <section class="hero">
      <div class="hero-kicker">QSkill · Python Development Project</div>
      <h1>Explore a home value<br>estimate.</h1>
      <p class="hero-copy">A clean, interactive look at how income, housing and location patterns relate to median home values across California census blocks.</p>
      <span class="hero-tag">● &nbsp;California Housing dataset</span>
      <span class="hero-tag">&nbsp; &nbsp;8 predictive features</span>
    </section>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    st.error("The trained model is missing. From the project folder, run `python src/train.py` and reload the app.")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
feature_names = bundle["feature_names"]
metrics = {}
if METRICS_PATH.exists():
    try:
        metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        metrics = {}

mae = float(metrics.get("mae_100k_usd", 0.5332)) * 100_000
rmse = float(metrics.get("rmse_100k_usd", 0.7456)) * 100_000
r2 = float(metrics.get("r2", 0.5758))

st.markdown('<div class="section-kicker">Model snapshot</div><div class="section-title">Test-set performance</div><div class="section-copy">Evaluated on unseen records · 80/20 split · fixed random seed</div>', unsafe_allow_html=True)
score_cols = st.columns(3)
for col, label, value, note in [
    (score_cols[0], "Mean absolute error", f"${mae:,.0f}", "Typical absolute miss · USD"),
    (score_cols[1], "Root mean squared error", f"${rmse:,.0f}", "Penalizes larger misses · USD"),
    (score_cols[2], "R² score", f"{r2:.3f}", "Variance explained on test set"),
]:
    with col:
        st.markdown(f'<div class="metric-card"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)
left, right = st.columns([1.18, 0.82], gap="large")
labels = {
    "MedInc": ("Median household income", "Measured in $10,000s"),
    "HouseAge": ("Median house age", "Years"),
    "AveRooms": ("Average rooms per household", "Rooms"),
    "AveBedrms": ("Average bedrooms per household", "Bedrooms"),
    "Population": ("Block population", "People"),
    "AveOccup": ("Average household occupancy", "People per household"),
    "Latitude": ("Latitude", "California range: 32.5–42.0"),
    "Longitude": ("Longitude", "California range: −124.5 to −114.0"),
}
defaults = {"MedInc": 5.0, "HouseAge": 25.0, "AveRooms": 5.0, "AveBedrms": 1.0,
            "Population": 1000.0, "AveOccup": 3.0, "Latitude": 34.05, "Longitude": -118.25}

with left:
    st.markdown('<div class="section-kicker">Try the estimator</div><div class="section-title">Describe the neighborhood</div><div class="section-copy">Use census-block averages. Change any value to explore the model.</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown("**01 &nbsp; Household & housing**")
        row1a, row1b = st.columns(2)
        row2a, row2b = st.columns(2)
        row3a, row3b = st.columns(2)
        field_columns = {
            "MedInc": row1a, "HouseAge": row1b,
            "AveRooms": row2a, "AveBedrms": row2b,
            "Population": row3a, "AveOccup": row3b,
        }
        values = {}
        for feature in ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup"]:
            title, unit = labels[feature]
            with field_columns[feature]:
                values[feature] = st.number_input(
                    title, min_value=0.0, value=float(defaults[feature]),
                    step=0.5 if feature in ("MedInc", "HouseAge", "AveRooms", "AveBedrms", "AveOccup") else 100.0,
                    help=unit, key=f"input_{feature}",
                )
        st.markdown("**02 &nbsp; Location**")
        loc_a, loc_b = st.columns(2)
        with loc_a:
            values["Latitude"] = st.number_input("Latitude", min_value=32.5, max_value=42.0, value=34.05, step=0.1, help=labels["Latitude"][1])
        with loc_b:
            values["Longitude"] = st.number_input("Longitude", min_value=-124.5, max_value=-114.0, value=-118.25, step=0.1, help=labels["Longitude"][1])
        submitted = st.button("Estimate median value  →", type="primary", width="stretch")

with right:
    st.markdown('<div class="section-kicker">Your estimate</div><div class="section-title">Model output</div><div class="section-copy">A baseline estimate for the described census block.</div>', unsafe_allow_html=True)
    if submitted:
        row = pd.DataFrame([{name: values[name] for name in feature_names}], columns=feature_names)
        estimate = float(model.predict(row)[0]) * 100_000
        st.session_state["last_estimate"] = estimate
        st.session_state["last_values"] = values.copy()

    if "last_estimate" in st.session_state:
        estimate = st.session_state["last_estimate"]
        st.markdown(
            f'<div class="result-card"><div class="result-label">Estimated median value</div><div class="result-value">${estimate:,.0f}</div><div class="result-note">Per census block · USD · California</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Estimate context**")
        st.caption(f"Model baseline error is about ${mae:,.0f} on the held-out test set. Actual values vary; use this as a learning demo, not a property valuation.")
    else:
        st.markdown('<div class="surface"><span class="pill">READY</span><h3 style="margin-top:1rem">Your estimate will appear here</h3><p style="color:#66758b;line-height:1.6">Adjust the neighborhood inputs, then select <b>Estimate median value</b> to see the model output.</p></div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("This model was trained on historical California census data. Results are not current market prices.")

st.markdown("<br>", unsafe_allow_html=True)
with st.expander("Model diagnostics & project notes", expanded=False):
    chart_left, chart_right = st.columns(2)
    actual_chart = ROOT / "reports" / "actual_vs_predicted.png"
    residual_chart = ROOT / "reports" / "residual_distribution.png"
    if actual_chart.exists():
        chart_left.image(str(actual_chart), caption="Actual vs predicted values on the held-out test split", width="stretch")
    if residual_chart.exists():
        chart_right.image(str(residual_chart), caption="Distribution of test-set prediction errors", width="stretch")
    st.caption("Linear Regression uses median imputation and standard scaling. Source: scikit-learn California Housing dataset. Target values are capped in the original dataset.")

st.markdown('<div class="footer">QSkill Python Development Internship · California Housing ML demo · Built with Streamlit and scikit-learn</div>', unsafe_allow_html=True)

