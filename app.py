"""
app.py - Streamlit Web Interface (v3 - Lean)
Academic Performance Forecasting & Risk Analytics System
Removed low-impact inputs. Cleaner UI.
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
import base64
import json
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import math

try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
PREPROCESSOR_PATH = os.path.join(BASE_DIR, "preprocessor.pkl")
PLOT_DIR = os.path.join(BASE_DIR, "plots")

CATEGORY_COLORS = {
    "At Risk": "#ef4444",
    "Pass": "#f59e0b",
    "First Class": "#10b981",
    "Distinction": "#4f46e5",
}

st.set_page_config(
    page_title="Academic Performance Forecasting",
    page_icon="page_with_curl",
    layout="wide",
)

st.markdown("""
<style>
    /* ===== FORCE LIGHT THEME ON EVERYTHING ===== */
    .stApp,
    .stApp > header,
    .main .block-container {
        background-color: #f8fafc !important;
        color: #1e293b !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #f1f5f9 !important;
        border-right: 1px solid #cbd5e1 !important;
        color: #1e293b !important;
    }
    section[data-testid="stSidebar"] * {
        color: #222 !important;
    }
    .stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
    .stText, label, .stSelectbox label, .stSlider label,
    .stFileUploader label, .stButton label,
    h1, h2, h3, h4, h5, h6,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stMetricValue"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricDelta"] {
        color: #222222 !important;
    }
    .stSelectbox > div > div,
    .stSelectbox [data-baseweb="select"] span,
    .stMultiSelect > div > div,
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input,
    [data-baseweb="select"] * {
        color: #222 !important;
        background-color: #fff !important;
    }
    [data-baseweb="popover"] { background-color: #fff !important; }
    [data-baseweb="menu"] { background-color: #fff !important; }
    [data-baseweb="menu"] li { color: #222 !important; }
    [data-baseweb="menu"] li:hover { background-color: #f0f0f0 !important; }
    .stSlider [data-testid="stTickBarMin"],
    .stSlider [data-testid="stTickBarMax"],
    .stSlider [data-baseweb="slider"] div { color: #222 !important; }
    [data-testid="stThumbValue"] { color: #222 !important; }
    .stTabs [data-baseweb="tab-list"] {
        background-color: transparent !important;
        border-bottom: 2px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        color: #64748b !important;
        background-color: transparent !important;
        font-family: 'Inter', system-ui, sans-serif;
        font-size: 1rem;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        color: #4f46e5 !important;
        background-color: #e0e7ff !important;
        border-bottom: 3px solid #4f46e5 !important;
        font-weight: 700;
        border-radius: 8px 8px 0 0;
    }
    .stTable, .stDataFrame,
    .stTable td, .stTable th,
    .stDataFrame td, .stDataFrame th,
    [data-testid="stTable"] * {
        color: #222 !important;
        background-color: #fff !important;
    }
    thead tr th {
        background-color: #e8eef4 !important;
        color: #1a3c5e !important;
    }
    .stButton > button[kind="primary"],
    .stButton > button[kind="primary"] p,
    .stButton > button[kind="primary"] span,
    .stDownloadButton > button,
    .stDownloadButton > button p,
    .stDownloadButton > button span {
        background: linear-gradient(135deg, #4f46e5 0%, #0ea5e9 100%) !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Inter', system-ui, sans-serif !important;
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        padding: 0.6rem 1.5rem !important;
        box-shadow: 0 4px 6px rgba(79, 70, 229, 0.2) !important;
        transition: all 0.3s ease !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stDownloadButton > button:hover {
        background: linear-gradient(135deg, #4338ca 0%, #0284c7 100%) !important;
        box-shadow: 0 6px 8px rgba(79, 70, 229, 0.3) !important;
        color: #ffffff !important;
    }
    [data-testid="stMetricValue"] { color: #4f46e5 !important; font-weight: 800 !important; }
    [data-testid="stFileUploader"] { color: #222 !important; }
    [data-testid="stFileUploader"] * { color: #222 !important; }
    [data-testid="stFileUploaderDropzone"] {
        background-color: #fafafa !important;
        border: 2px dashed #ccc !important;
    }
    .stProgress > div > div > div > div { background-color: #1a5276 !important; }
    .stAlert { color: #222 !important; }

    /* ===== CUSTOM STYLES ===== */
    .report-title {
        font-family: 'Inter', system-ui, sans-serif;
        font-size: 2.2rem; font-weight: 800; text-align: center;
        background: linear-gradient(90deg, #4f46e5 0%, #0ea5e9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem; padding-top: 1rem;
    }
    .report-subtitle {
        text-align: center; color: #64748b !important;
        font-family: 'Inter', system-ui, sans-serif;
        font-size: 1.1rem; font-weight: 500; margin-bottom: 2rem;
        letter-spacing: 0.5px;
    }
    .sec-header {
        font-family: 'Inter', system-ui, sans-serif;
        font-size: 1.25rem; font-weight: 700;
        color: #1e293b !important;
        border-left: 5px solid #0ea5e9;
        background: linear-gradient(90deg, #e0f2fe 0%, transparent 100%);
        padding: 0.5rem 0 0.5rem 1rem; margin: 2rem 0 1rem;
        border-radius: 4px;
    }
    .field-group-title {
        font-family: 'Inter', system-ui, sans-serif;
        font-weight: 700; font-size: 0.95rem;
        color: #4f46e5 !important;
        margin-bottom: 0.8rem; padding-bottom: 0.3rem;
        border-bottom: 2px solid #e0e7ff;
        text-transform: uppercase; letter-spacing: 0.5px;
    }
    .result-card {
        border: 1px solid #e2e8f0; border-radius: 12px;
        padding: 1.8rem; text-align: center;
        background: #ffffff !important;
        margin: 0.5rem 0;
        box-shadow: 0 4px 15px rgba(14, 165, 233, 0.08);
        transition: transform 0.2s ease;
    }
    .result-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(79, 70, 229, 0.12);
    }
    .result-category {
        font-family: 'Inter', system-ui, sans-serif;
        font-size: 2rem; font-weight: 800; margin-bottom: 0.5rem;
        color: #0f172a;
    }
    .result-sub { font-size: 0.95rem; color: #64748b !important; font-weight: 500; }
    .alert-risk {
        background-color: #fef2f2 !important;
        border-left: 5px solid #ef4444;
        padding: 1rem 1.2rem; margin: 0.8rem 0;
        color: #991b1b !important; font-size: 0.95rem; font-weight: 500;
        border-radius: 6px; box-shadow: 0 2px 4px rgba(239, 68, 68, 0.05);
    }
    .alert-good {
        background-color: #ecfdf5 !important;
        border-left: 5px solid #10b981;
        padding: 1rem 1.2rem; margin: 0.8rem 0;
        color: #065f46 !important; font-size: 0.95rem; font-weight: 500;
        border-radius: 6px; box-shadow: 0 2px 4px rgba(16, 185, 129, 0.05);
    }
    .thin-rule { border: none; border-top: 1px solid #ddd; margin: 1.2rem 0; }
    .sidebar-heading {
        font-family: 'Inter', system-ui, sans-serif;
        font-size: 0.9rem; font-weight: 700;
        color: #4f46e5 !important; text-transform: uppercase;
        letter-spacing: 1px; border-bottom: 2px solid #cbd5e1;
        padding-bottom: 0.3rem; margin-bottom: 0.6rem;
    }
    .sidebar-row {
        display: flex; justify-content: space-between;
        padding: 0.4rem 0; border-bottom: 1px solid #e2e8f0;
        font-size: 0.9rem; font-family: 'Inter', system-ui, sans-serif;
    }
    .sidebar-row-label { color: #475569 !important; font-weight: 500; }
    .sidebar-row-value { font-weight: 700; color: #0f172a !important; }
    .summary-grid {
        display: grid; grid-template-columns: repeat(4, 1fr);
        gap: 1rem; margin: 1.5rem 0;
    }
    .summary-item {
        border: 1px solid #e2e8f0; border-radius: 8px;
        padding: 1.5rem 1rem; text-align: center;
        background: #ffffff !important;
        box-shadow: 0 2px 8px rgba(14, 165, 233, 0.05);
    }
    .summary-count {
        font-family: 'Inter', system-ui, sans-serif;
        font-size: 2rem; font-weight: 800;
    }
    .summary-label { font-size: 0.9rem; color: #64748b !important; font-weight: 600; margin-top: 0.4rem; text-transform: uppercase; letter-spacing: 0.5px;}
    .footer-text {
        text-align: center; color: #94a3b8 !important;
        font-size: 0.85rem; font-family: 'Inter', system-ui, sans-serif;
        padding: 2rem 0 1rem;
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] { background-color: #f8fafc !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    artifacts = joblib.load(PREPROCESSOR_PATH)
    return model, artifacts


def predict_single(raw_input, model, artifacts):
    label_encoders = artifacts["label_encoders"]
    scaler = artifacts["scaler"]
    feature_names = artifacts["feature_names"]
    target_le = label_encoders["__target__"]
    raw = dict(raw_input)

    for c in ["schoolsup", "famsup", "paid", "activities", "internet", "romantic"]:
        raw[c] = 1 if str(raw[c]).strip().lower() == "yes" else 0

    for c in ["sex", "address", "Mjob", "Fjob"]:
        le = label_encoders[c]
        val = str(raw[c]).strip()
        raw[c] = le.transform([val])[0] if val in le.classes_ else 0

    g1 = float(raw["G1"]); g2 = float(raw["G2"])

    # Scale conversions
    travel_hours_map = {1: 0.2, 2: 0.4, 3: 0.75, 4: 1.0}
    tt_val = int(round(float(raw["traveltime"])))
    raw["travel_hours_weekly"] = travel_hours_map.get(tt_val, 0.4)

    # Age
    raw["age_squared"] = float(raw["age"]) ** 2

    # Grade features
    raw["grade_trend"] = g2 - g1
    raw["avg_prev_grades"] = (g1 + g2) / 2.0
    raw["grade_product"] = g1 * g2
    raw["grade_max"] = max(g1, g2)
    raw["grade_min"] = min(g1, g2)
    raw["grade_range"] = raw["grade_max"] - raw["grade_min"]
    raw["weighted_grade"] = 0.4 * g1 + 0.6 * g2

    # Study & efficiency
    raw["study_efficiency"] = float(raw["studytime"]) / (float(raw["failures"]) + 1)
    raw["study_social_ratio"] = float(raw["studytime"]) / (float(raw["goout"]) + 0.5)
    raw["net_study_time"] = float(raw["studytime"]) - float(raw["traveltime"])

    # Family
    raw["parent_edu_avg"] = (float(raw["Medu"]) + float(raw["Fedu"])) / 2.0
    raw["parent_edu_max"] = max(float(raw["Medu"]), float(raw["Fedu"]))
    raw["parent_edu_diff"] = abs(float(raw["Medu"]) - float(raw["Fedu"]))

    # Risk
    raw["total_alcohol"] = float(raw["Dalc"]) + float(raw["Walc"])
    raw["alcohol_index"] = (float(raw["Dalc"]) + float(raw["Walc"])) / 2.0
    raw["social_index"] = (float(raw["freetime"]) + float(raw["goout"])) / 2.0
    raw["absence_rate"] = float(raw["absences"]) / 76.0
    raw["risk_composite"] = float(raw["failures"]) * 2 + float(raw["absences"]) / 10.0 + raw["alcohol_index"]

    # Support
    raw["support_score"] = (raw["schoolsup"] + raw["famsup"] + raw["paid"] +
                            raw["activities"] + raw["internet"])
    raw["parent_involvement"] = raw["parent_edu_avg"] * raw["support_score"]
    raw["family_stability"] = float(raw["famrel"])

    X_input = pd.DataFrame([raw])[feature_names]
    num_cols = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
                "famrel", "freetime", "goout", "Dalc", "Walc",
                "absences", "G1", "G2",
                "travel_hours_weekly", "age_squared",
                "grade_trend", "avg_prev_grades", "grade_product", "grade_max",
                "grade_min", "grade_range", "weighted_grade",
                "study_efficiency", "study_social_ratio", "net_study_time",
                "parent_edu_avg", "parent_edu_max", "parent_edu_diff",
                "total_alcohol", "alcohol_index", "social_index", "absence_rate",
                "risk_composite",
                "support_score", "parent_involvement", "family_stability"]
    X_input[num_cols] = scaler.transform(X_input[num_cols])

    proba = model.predict_proba(X_input)[0]
    pred_idx = np.argmax(proba)
    pred_label = target_le.inverse_transform([pred_idx])[0]
    return pred_label, proba[pred_idx] * 100, proba, target_le.classes_


def draw_prob_chart(proba, classes):
    prob_df = pd.DataFrame({"Category": classes, "Probability": proba * 100})
    prob_df = prob_df.sort_values("Probability", ascending=True)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    colors = [CATEGORY_COLORS.get(c, "#555") for c in prob_df["Category"]]
    bars = ax.barh(prob_df["Category"], prob_df["Probability"],
                   color=colors, height=0.5, edgecolor="white")
    for bar, val in zip(bars, prob_df["Probability"]):
        ax.text(bar.get_width() + 1.2, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10, fontfamily="serif", color="#222")
    ax.set_xlim(0, 110)
    ax.set_xlabel("Probability (%)", fontsize=10, fontfamily="serif", color="#333")
    ax.tick_params(axis="y", labelsize=10)
    ax.tick_params(axis="x", labelsize=9)
    for s in ["top", "right"]: ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#ccc")
    ax.spines["left"].set_color("#ccc")
    plt.tight_layout()
    return fig


def draw_gauge(confidence, pred_label):
    color = CATEGORY_COLORS.get(pred_label, "#333")
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    theta_bg = np.linspace(math.pi, 0, 200)
    ax.plot(np.cos(theta_bg), np.sin(theta_bg), color="#e0e0e0", linewidth=14, solid_capstyle="round")
    theta_fill = np.linspace(math.pi, math.pi - (confidence / 100) * math.pi, 200)
    ax.plot(np.cos(theta_fill), np.sin(theta_fill), color=color, linewidth=14, solid_capstyle="round")
    ax.text(0, 0.12, f"{confidence:.1f}%", ha="center", va="center",
            fontsize=20, fontweight="bold", color="#1a1a1a", fontfamily="serif")
    ax.text(0, -0.18, "Confidence Level", ha="center", va="center",
            fontsize=9, color="#777", fontfamily="serif")
    ax.set_xlim(-1.3, 1.3); ax.set_ylim(-0.4, 1.25)
    ax.set_aspect("equal"); ax.axis("off"); plt.tight_layout(pad=0)
    return fig


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.markdown('<div class="sidebar-heading">Model Performance</div>', unsafe_allow_html=True)
if os.path.exists(os.path.join(BASE_DIR, "eval_results.pkl")):
    res = joblib.load(os.path.join(BASE_DIR, "eval_results.pkl"))
    for lbl, val in [("Accuracy", f"{res['accuracy']:.2%}"),
                     ("F1 Score", f"{res['f1_weighted']:.2%}"),
                     ("ROC-AUC", f"{res['roc_auc']:.2%}")]:
        st.sidebar.markdown(
            f'<div class="sidebar-row"><span class="sidebar-row-label">{lbl}</span>'
            f'<span class="sidebar-row-value">{val}</span></div>', unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-heading">Algorithm Details</div>', unsafe_allow_html=True)
n_feats = len(joblib.load(PREPROCESSOR_PATH)["feature_names"]) if os.path.exists(PREPROCESSOR_PATH) else "?"
for lbl, val in [("Model", "XGBoost"), ("Features", str(n_feats)),
                 ("CV Folds", "5"), ("Tuning", "RandomizedSearch (100)")]:
    st.sidebar.markdown(
        f'<div class="sidebar-row"><span class="sidebar-row-label">{lbl}</span>'
        f'<span class="sidebar-row-value">{val}</span></div>', unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-heading">Grade Categories</div>', unsafe_allow_html=True)
for cat, rng in [("Distinction", "16 - 20"), ("First Class", "14 - 15"),
                 ("Pass", "10 - 13"), ("At Risk", "0 - 9")]:
    clr = CATEGORY_COLORS[cat]
    st.sidebar.markdown(
        f'<div class="sidebar-row"><span class="sidebar-row-label">{cat}</span>'
        f'<span class="sidebar-row-value" style="color:{clr} !important;">{rng}</span></div>',
        unsafe_allow_html=True)

st.sidebar.markdown("<br>", unsafe_allow_html=True)
st.sidebar.markdown('<div class="sidebar-heading">Groq Vision API</div>', unsafe_allow_html=True)
groq_api_key = st.sidebar.text_input("API Key", type="password", key="groq_key",
                                      help="Paste your Groq API key here for marksheet scanning")


# ---------------------------------------------------------------------------
# Groq Vision Helper
# ---------------------------------------------------------------------------
def scan_marksheet(image_bytes, api_key):
    """Use Groq vision API to extract CGPA/grades from a marksheet image."""
    if not GROQ_AVAILABLE:
        return None, "Groq package not installed. Run: pip install groq"
    if not api_key:
        return None, "Please enter your Groq API key in the sidebar."

    try:
        b64_image = base64.b64encode(image_bytes).decode("utf-8")
        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "This is a student marksheet/report card image. "
                                "Extract the following information and return ONLY a JSON object, nothing else:\n"
                                '{"cgpa": <number between 0-10, or null if not found>, '
                                '"percentage": <number between 0-100, or null if not found>, '
                                '"total_marks": <number or null>, '
                                '"max_marks": <number or null>, '
                                '"subjects": [{ "name": "...", "marks": <number> }], '
                                '"student_name": "...", '
                                '"grade": "..."}\n'
                                "If you see CGPA, extract it directly. "
                                "If you only see percentage, extract that. "
                                "If you only see total/max marks, extract those. "
                                "Return ONLY the JSON, no explanation."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_image}",
                            },
                        },
                    ],
                }
            ],
            temperature=0.1,
            max_tokens=500,
        )

        raw_text = response.choices[0].message.content.strip()

        # Try to parse JSON from the response
        json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group())
        else:
            return None, f"Could not parse response: {raw_text}"

        # Determine CGPA
        cgpa_val = None
        if data.get("cgpa") is not None:
            cgpa_val = float(data["cgpa"])
        elif data.get("percentage") is not None:
            cgpa_val = float(data["percentage"]) / 10.0
        elif data.get("total_marks") and data.get("max_marks"):
            pct = (float(data["total_marks"]) / float(data["max_marks"])) * 100
            cgpa_val = pct / 10.0

        if cgpa_val is not None:
            cgpa_val = round(min(max(cgpa_val, 0.0), 10.0), 1)

        return {"cgpa": cgpa_val, "raw": data, "raw_text": raw_text}, None

    except Exception as e:
        return None, f"Groq API error: {str(e)}"


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown('<div class="report-title">Academic Performance Forecasting</div>', unsafe_allow_html=True)
st.markdown('<div class="report-subtitle">End-Semester Risk Analytics System</div>', unsafe_allow_html=True)

tab_manual, tab_csv, tab_analytics = st.tabs(["Individual Prediction", "Batch CSV Upload", "Model Analytics"])


# ========================  TAB 1  ==========================================
with tab_manual:
    st.markdown('<div class="sec-header">Student Information</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown('<div class="field-group-title">Demographics</div>', unsafe_allow_html=True)
        sex = st.selectbox("Sex", ["F", "M"], key="m_sex")
        age = st.slider("Age", 15, 22, 17, key="m_age")
        address = st.selectbox("Address", ["U", "R"],
                               format_func=lambda x: "Urban" if x == "U" else "Rural", key="m_addr")

    with col2:
        st.markdown('<div class="field-group-title">Family Background</div>', unsafe_allow_html=True)
        Medu = st.slider("Mother's Education (0-4)", 0, 4, 2, key="m_me")
        Fedu = st.slider("Father's Education (0-4)", 0, 4, 2, key="m_fe")
        Mjob = st.selectbox("Mother's Occupation",
                            ["teacher", "health", "services", "at_home", "other"], key="m_mj")
        Fjob = st.selectbox("Father's Occupation",
                            ["teacher", "health", "services", "at_home", "other"], key="m_fj")
        famrel = st.slider("Family Relationship Quality (1-5)", 1, 5, 4, key="m_fr")

    with col3:
        st.markdown('<div class="field-group-title">Academic Record</div>', unsafe_allow_html=True)
        traveltime = st.slider("Travel Time (1-4)", 1, 4, 1, key="m_tt")
        studytime = st.slider("Weekly Study Hours (1-4)", 1, 4, 2, key="m_st")
        failures = st.slider("Past Failures (0-4)", 0, 4, 0, key="m_fl")
        absences = st.slider("Absences (0-75)", 0, 75, 4, key="m_ab")

        # CGPA - manual or from marksheet
        default_cgpa = st.session_state.get("scanned_cgpa", 5.0)
        cgpa = st.slider("CGPA till date", 0.0, 10.0, default_cgpa, step=0.1, key="m_cgpa")

    # --- Marksheet Upload Section ---
    st.markdown('<div class="sec-header">Marksheet Upload (Optional)</div>', unsafe_allow_html=True)
    st.write("Upload a photo of your marksheet/report card. "
             "The system will scan it using AI and auto-extract your CGPA.")

    marksheet_file = st.file_uploader(
        "Upload marksheet image", type=["jpg", "jpeg", "png", "webp"],
        key="marksheet_upload"
    )

    if marksheet_file is not None:
        ms_col1, ms_col2 = st.columns([1, 1])
        with ms_col1:
            st.image(marksheet_file, caption="Uploaded Marksheet", use_container_width=True)

        with ms_col2:
            if st.button("Scan Marksheet", type="primary", key="scan_btn"):
                with st.spinner("Scanning marksheet with Groq Vision AI..."):
                    result, error = scan_marksheet(marksheet_file.getvalue(), groq_api_key)

                if error:
                    st.session_state["scan_error"] = error
                    st.session_state.pop("scan_result", None)
                elif result and result["cgpa"] is not None:
                    st.session_state["scanned_cgpa"] = result["cgpa"]
                    st.session_state["scan_result"] = result
                    st.session_state.pop("scan_error", None)
                else:
                    st.session_state["scan_error"] = ("Could not extract CGPA from the marksheet. "
                                                       "Please enter it manually using the slider.")
                    st.session_state.pop("scan_result", None)

        # Display stored scan results persistently
        if "scan_error" in st.session_state:
            st.error(st.session_state["scan_error"])

        if "scan_result" in st.session_state:
            scan_res = st.session_state["scan_result"]
            st.markdown(
                f'<div class="alert-good"><strong>Marksheet Scanned Successfully</strong><br>'
                f'Extracted CGPA: <strong>{scan_res["cgpa"]}</strong></div>',
                unsafe_allow_html=True)

            raw_data = scan_res.get("raw", {})
            if raw_data.get("student_name"):
                st.write(f"**Student:** {raw_data['student_name']}")
            if raw_data.get("percentage"):
                st.write(f"**Percentage:** {raw_data['percentage']}%")
            if raw_data.get("subjects"):
                subj_df = pd.DataFrame(raw_data["subjects"])
                if not subj_df.empty:
                    st.write("**Subject-wise Marks:**")
                    st.table(subj_df)

            st.info("CGPA has been extracted. Adjust the CGPA slider above if needed, "
                    "then click Submit for Prediction.")

    st.markdown('<div class="sec-header">Support & Lifestyle</div>', unsafe_allow_html=True)
    col4, col5 = st.columns(2)

    with col4:
        st.markdown('<div class="field-group-title">Educational Support</div>', unsafe_allow_html=True)
        schoolsup = st.selectbox("Extra School Support", ["yes", "no"], key="m_ss")
        famsup = st.selectbox("Family Educational Support", ["yes", "no"], key="m_fs")
        paid = st.selectbox("Paid Tutoring", ["yes", "no"], key="m_pd")
        activities = st.selectbox("Extra-curricular Activities", ["yes", "no"], key="m_ac")
        internet = st.selectbox("Home Internet Access", ["yes", "no"], key="m_in")
        romantic = st.selectbox("In a Relationship", ["yes", "no"], key="m_ro")

    with col5:
        st.markdown('<div class="field-group-title">Lifestyle (1-5)</div>', unsafe_allow_html=True)
        freetime = st.slider("Free Time After School", 1, 5, 3, key="m_ft")
        goout = st.slider("Going Out With Friends", 1, 5, 3, key="m_go")
        Dalc = st.slider("Workday Alcohol", 1, 5, 1, key="m_da")
        Walc = st.slider("Weekend Alcohol", 1, 5, 1, key="m_wa")

    st.markdown('<hr class="thin-rule">', unsafe_allow_html=True)
    predict_btn = st.button("Submit for Prediction", use_container_width=True,
                            type="primary", key="m_predict")

    if predict_btn:
        model, artifacts = load_model()
        raw = {
            "sex": sex, "age": age, "address": address,
            "Medu": Medu, "Fedu": Fedu, "Mjob": Mjob, "Fjob": Fjob,
            "traveltime": traveltime, "studytime": studytime,
            "failures": failures, "schoolsup": schoolsup,
            "famsup": famsup, "paid": paid, "activities": activities,
            "internet": internet, "romantic": romantic, "famrel": famrel,
            "freetime": freetime, "goout": goout, "Dalc": Dalc, "Walc": Walc,
            "absences": absences, "G1": cgpa * 2, "G2": cgpa * 2,
        }
        pred_label, confidence, proba, classes = predict_single(raw, model, artifacts)

        st.markdown('<div class="sec-header">Prediction Result</div>', unsafe_allow_html=True)
        r1, r2 = st.columns([1, 1])

        with r1:
            color = CATEGORY_COLORS.get(pred_label, "#333")
            st.markdown(
                f'<div class="result-card" style="border-color:{color};">'
                f'<div class="result-category" style="color:{color};">{pred_label}</div>'
                f'<div class="result-sub">Predicted Performance Category</div></div>',
                unsafe_allow_html=True)

            if pred_label == "At Risk":
                st.markdown(
                    '<div class="alert-risk"><strong>Risk Identified.</strong> '
                    'This student shows indicators of academic difficulty. '
                    'Timely intervention is recommended.</div>', unsafe_allow_html=True)
            elif pred_label == "Distinction":
                st.markdown(
                    '<div class="alert-good"><strong>Strong Performance.</strong> '
                    'This student is on track for distinction-level results.</div>',
                    unsafe_allow_html=True)

        with r2:
            fig = draw_gauge(confidence, pred_label)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        st.markdown('<div class="sec-header">Probability Distribution</div>', unsafe_allow_html=True)
        p1, p2 = st.columns([3, 2])
        with p1:
            fig = draw_prob_chart(proba, classes)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with p2:
            st.table(pd.DataFrame({
                "Category": classes,
                "Probability (%)": [f"{p:.2f}" for p in proba * 100],
            }))

        # --- Estimated Final Marks ---
        grade_midpoints = {"At Risk": 4.5, "Pass": 11.5, "First Class": 14.5, "Distinction": 18.0}
        estimated_g3 = sum(proba[i] * grade_midpoints.get(c, 10) for i, c in enumerate(classes))
        estimated_pct = (estimated_g3 / 20) * 100
        estimated_10 = estimated_g3 / 2  # on 10-point scale

        st.markdown('<div class="sec-header">Estimated Final Score</div>', unsafe_allow_html=True)
        e1, e2, e3 = st.columns(3)
        with e1:
            st.markdown(
                f'<div class="result-card">'
                f'<div class="result-category" style="color:#1a3c5e;">{estimated_g3:.1f} / 20</div>'
                f'<div class="result-sub">Estimated Grade (G3)</div></div>',
                unsafe_allow_html=True)
        with e2:
            st.markdown(
                f'<div class="result-card">'
                f'<div class="result-category" style="color:#1a3c5e;">{estimated_pct:.1f}%</div>'
                f'<div class="result-sub">Estimated Percentage</div></div>',
                unsafe_allow_html=True)
        with e3:
            st.markdown(
                f'<div class="result-card">'
                f'<div class="result-category" style="color:#1a3c5e;">{estimated_10:.1f} / 10</div>'
                f'<div class="result-sub">Estimated CGPA</div></div>',
                unsafe_allow_html=True)


# ========================  TAB 2  ==========================================
with tab_csv:
    st.markdown('<div class="sec-header">Batch Prediction</div>', unsafe_allow_html=True)
    st.write("Upload a CSV file with student records. "
             "The system will predict a performance category and confidence for each student.")

    uploaded_file = st.file_uploader("Select CSV file", type=["csv"], key="csv_upload")

    if uploaded_file is not None:
        try:
            df_upload = pd.read_csv(uploaded_file)
            df_upload.dropna(how="all", inplace=True)
            st.write(f"**{len(df_upload)} student records loaded.**")
            st.dataframe(df_upload.head(10), use_container_width=True)

            if st.button("Run Batch Prediction", type="primary",
                         use_container_width=True, key="csv_predict"):
                model, artifacts = load_model()
                predictions, confidences, all_probas = [], [], []
                progress = st.progress(0, text="Processing...")

                for i, (_, row) in enumerate(df_upload.iterrows()):
                    try:
                        pl, cf, pr, cl = predict_single(row.to_dict(), model, artifacts)
                        predictions.append(pl); confidences.append(round(cf, 2))
                        all_probas.append({c: round(p * 100, 2) for c, p in zip(cl, pr)})
                    except Exception:
                        predictions.append("Error"); confidences.append(0.0); all_probas.append({})
                    progress.progress((i + 1) / len(df_upload),
                                      text=f"Processing {i + 1} of {len(df_upload)}...")
                progress.empty()

                result_df = df_upload.copy()
                result_df["Predicted Category"] = predictions
                result_df["Confidence (%)"] = confidences
                proba_df = pd.DataFrame(all_probas)
                for cn in proba_df.columns:
                    result_df[f"P({cn}) %"] = proba_df[cn].values

                st.markdown('<div class="sec-header">Results Summary</div>', unsafe_allow_html=True)
                counts = pd.Series(predictions).value_counts()
                html = '<div class="summary-grid">'
                for cat in ["At Risk", "Pass", "First Class", "Distinction"]:
                    cnt = counts.get(cat, 0)
                    clr = CATEGORY_COLORS.get(cat, "#333")
                    html += (f'<div class="summary-item"><div class="summary-count" style="color:{clr};">'
                             f'{cnt}</div><div class="summary-label">{cat}</div></div>')
                html += '</div>'
                st.markdown(html, unsafe_allow_html=True)

                n_risk = counts.get("At Risk", 0)
                if n_risk > 0:
                    rpct = (n_risk / len(predictions)) * 100
                    if rpct > 30:
                        st.markdown(
                            f'<div class="alert-risk"><strong>Note:</strong> {rpct:.0f}% of students '
                            f'are classified as At Risk.</div>', unsafe_allow_html=True)

                def hl(row):
                    if row["Predicted Category"] == "At Risk":
                        return ["background-color:#fef2f1"] * len(row)
                    if row["Predicted Category"] == "Distinction":
                        return ["background-color:#eef4f7"] * len(row)
                    return [""] * len(row)

                st.dataframe(result_df.style.apply(hl, axis=1),
                             use_container_width=True, height=400)
                st.download_button("Download Results as CSV",
                    result_df.to_csv(index=False).encode("utf-8"),
                    "prediction_results.csv", "text/csv", use_container_width=True)
        except Exception as e:
            st.error(f"Error: {str(e)}")


# ========================  TAB 3  ==========================================
with tab_analytics:
    st.markdown('<div class="sec-header">Model Evaluation</div>', unsafe_allow_html=True)
    if os.path.exists(PLOT_DIR):
        a1, a2 = st.columns(2)
        with a1:
            p = os.path.join(PLOT_DIR, "confusion_matrix.png")
            if os.path.exists(p): st.image(p, caption="Fig 1. Confusion Matrix", use_container_width=True)
        with a2:
            p = os.path.join(PLOT_DIR, "roc_curves.png")
            if os.path.exists(p): st.image(p, caption="Fig 2. ROC Curves", use_container_width=True)

        st.markdown('<hr class="thin-rule">', unsafe_allow_html=True)
        a3, a4 = st.columns(2)
        with a3:
            p = os.path.join(PLOT_DIR, "grade_distribution.png")
            if os.path.exists(p): st.image(p, caption="Fig 3. Grade Distribution", use_container_width=True)
        with a4:
            p = os.path.join(PLOT_DIR, "correlation_heatmap.png")
            if os.path.exists(p): st.image(p, caption="Fig 4. Correlation Heatmap", use_container_width=True)

        st.markdown('<hr class="thin-rule">', unsafe_allow_html=True)
        p = os.path.join(PLOT_DIR, "feature_importance.png")
        if os.path.exists(p): st.image(p, caption="Fig 5. Feature Importance", use_container_width=True)
    else:
        st.info("Run analysis.py to generate visualizations.")

st.markdown('<hr class="thin-rule">', unsafe_allow_html=True)
st.markdown('<div class="footer-text">Academic Performance Forecasting and Risk Analytics System</div>',
            unsafe_allow_html=True)
