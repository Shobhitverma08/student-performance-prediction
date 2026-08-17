import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date
import importlib

import database as db
import train_model as tm

# Force reload train_model module to ensure all functions are up to date
importlib.reload(tm)

# Initialize Database
db.init_db()

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="STUDYPREP - AI Student Performance Prediction & Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state for theme if not present
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "🌙 Dark Mode"

# ============================================================
# SIDEBAR SETTINGS & CONTROLS PANEL
# ============================================================
st.sidebar.markdown("## ⚙️ STUDYPREP Settings")

# 1. Theme Selector Radio (Connected to Session State)
def on_theme_change():
    st.session_state["theme_mode"] = st.session_state["theme_radio_input"]

current_index = 0 if "Light" in st.session_state["theme_mode"] else 1

theme_mode = st.sidebar.radio(
    "🎨 Select Color Theme",
    ["☀️ Light Mode", "🌙 Dark Mode"],
    index=current_index,
    key="theme_radio_input",
    on_change=on_theme_change
)

# 2. Prediction Engine Calibration
model_engine = st.sidebar.selectbox(
    "⚡ Prediction Model Priority",
    [
        "🔥 Priority Model (Study 38%, PYQ 25%, Sleep 20%)",
        "⚖️ Standard Machine Learning Ensemble"
    ],
    index=0
)

# 3. Notification Preferences
st.sidebar.markdown("---")
st.sidebar.markdown("### 🔔 Alert Settings")
enable_sleep_alert = st.sidebar.checkbox("Enable Sleep Deficit Alerts (< 6 hrs)", value=True)
enable_pyq_alert = st.sidebar.checkbox("Enable PYQ Target Reminders (< 3 papers)", value=True)

# 4. System Maintenance Actions
st.sidebar.markdown("---")
st.sidebar.markdown("### 🛠️ System Actions")

retrain_clicked = st.sidebar.button("🔁 Re-train STUDYPREP Model", use_container_width=True)
if retrain_clicked:
    tm.train_and_save_model()
    st.sidebar.success("STUDYPREP Model re-trained successfully!")

reset_clicked = st.sidebar.button("🗑️ Reset & Re-seed Database", use_container_width=True)
if reset_clicked:
    db.init_db()
    st.sidebar.success("Database re-seeded successfully!")
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption("⚡ STUDYPREP Performance: $R^2 \\approx 0.989$ | MAE $\\approx 1.61$")
st.sidebar.caption("📁 Dataset: `Student_Performance.csv` (10,000 samples)")

# ============================================================
# DYNAMIC INDIGO + VIOLET SAAS THEME PALETTES (LIGHT & DARK)
# ============================================================
is_light = "Light" in st.session_state["theme_mode"]

if is_light:
    # ☀️ Indigo & Violet SaaS Light Mode Theme Palette
    bg_color = "radial-gradient(circle at 10% 10%, rgba(99, 102, 241, 0.08) 0%, transparent 45%), radial-gradient(circle at 90% 90%, rgba(139, 92, 246, 0.08) 0%, transparent 45%), #F8FAFC"
    sidebar_bg = "#FFFFFF"
    header_bar_bg = "#F8FAFC"
    header_bar_border = "rgba(99, 102, 241, 0.25)"
    header_bg = "linear-gradient(135deg, #4F46E5 0%, #6366F1 45%, #8B5CF6 100%)"
    header_text = "#FFFFFF"
    card_bg = "#FFFFFF"
    card_border = "rgba(99, 102, 241, 0.25)"
    text_color = "#0F172A"
    subtext_color = "#334155"
    border_color = "rgba(99, 102, 241, 0.25)"
    accent_color = "#4F46E5"
    highlight_color = "#7C3AED"
    card_shadow = "0 6px 24px rgba(15, 23, 42, 0.08)"
    input_bg = "#F1F5F9"
    input_text = "#0F172A"
    popover_bg = "#FFFFFF"
    btn_bg = "linear-gradient(135deg, #4F46E5 0%, #6366F1 50%, #8B5CF6 100%)"
    btn_border = "#8B5CF6"
    btn_shadow = "0 4px 16px rgba(79, 70, 229, 0.25)"
    target_card_bg = "linear-gradient(135deg, rgba(255, 255, 255, 0.95) 0%, rgba(241, 245, 249, 0.95) 100%)"
    target_card_border = "rgba(99, 102, 241, 0.35)"
    plt_style = 'seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default'
    plotly_theme = "plotly_white"
else:
    # 🌙 Indigo & Violet SaaS Dark Mode Theme Palette
    bg_color = "radial-gradient(circle at 10% 10%, rgba(99, 102, 241, 0.08) 0%, transparent 45%), radial-gradient(circle at 90% 90%, rgba(139, 92, 246, 0.08) 0%, transparent 45%), #0F172A"
    sidebar_bg = "#111827"
    header_bar_bg = "#0F172A"
    header_bar_border = "rgba(139, 92, 246, 0.25)"
    header_bg = "linear-gradient(135deg, #4F46E5 0%, #6366F1 45%, #8B5CF6 100%)"
    header_text = "#FFFFFF"
    card_bg = "#1E293B"
    card_border = "rgba(139, 92, 246, 0.35)"
    text_color = "#F8FAFC"
    subtext_color = "#CBD5E1"
    border_color = "rgba(139, 92, 246, 0.35)"
    accent_color = "#22D3EE"
    highlight_color = "#8B5CF6"
    card_shadow = "0 8px 30px rgba(0, 0, 0, 0.35)"
    input_bg = "#0F172A"
    input_text = "#F8FAFC"
    popover_bg = "#1E293B"
    btn_bg = "linear-gradient(135deg, #4F46E5 0%, #6366F1 50%, #8B5CF6 100%)"
    btn_border = "#8B5CF6"
    btn_shadow = "0 4px 16px rgba(79, 70, 229, 0.35)"
    target_card_bg = "linear-gradient(135deg, rgba(30, 41, 59, 0.95) 0%, rgba(17, 24, 39, 0.95) 100%)"
    target_card_border = "rgba(139, 92, 246, 0.45)"
    plt_style = 'dark_background'
    plotly_theme = "plotly_dark"

plt.style.use(plt_style)

st.markdown(f"""
<style>
    /* Upper Header Bar */
    header[data-testid="stHeader"], div[data-testid="stHeader"] {{
        background: {header_bar_bg} !important;
        border-bottom: 1px solid {header_bar_border} !important;
    }}

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {sidebar_bg} !important;
        border-right: 1px solid {border_color} !important;
    }}

    /* Global Main App Background & Typography */
    .stApp {{
        background-color: {"#F8FAFC" if is_light else "#0F172A"} !important;
        background: {bg_color} !important;
        color: {text_color} !important;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif !important;
    }}
    
    p, span, label, div, button, input, select, option, td, th, small, caption {{
        font-weight: 600 !important;
        color: {text_color} !important;
    }}
    
    h1, h2, h3, h4, h5, h6 {{
        font-weight: 800 !important;
        color: {text_color} !important;
        letter-spacing: -0.3px !important;
    }}

    /* Input, Select Box & Date Picker Styling */
    div[data-baseweb="input"] input, div[data-testid="stDateInput"] input {{
        color: {input_text} !important;
        background-color: {input_bg} !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
    }}
    div[data-baseweb="input"], div[data-testid="stDateInput"] {{
        background-color: {input_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 12px !important;
    }}
    div[data-baseweb="select"] > div {{
        background-color: {input_bg} !important;
        color: {input_text} !important;
        border: 1px solid {border_color} !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        font-size: 1rem !important;
    }}
    div[data-baseweb="select"] span {{
        color: {input_text} !important;
        font-weight: 700 !important;
    }}
    div[data-testid="stNumberInput"] button {{
        color: {input_text} !important;
        background-color: {input_bg} !important;
        border-color: {border_color} !important;
        font-weight: 700 !important;
    }}
    
    /* Popover & Top Right Main Menu Styling */
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"], div[role="listbox"], ul[data-testid="stMainMenu"] {{
        background-color: {popover_bg} !important;
        border: 1px solid {border_color} !important;
        border-radius: 14px !important;
        box-shadow: 0 10px 30px rgba(0,0,0,0.3) !important;
    }}
    div[data-baseweb="popover"] li, div[data-baseweb="menu"] li, ul[role="listbox"] li, div[role="option"] {{
        background-color: {popover_bg} !important;
        color: {input_text} !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }}

    /* Modal Dialogs */
    div[role="dialog"], div[data-baseweb="modal"], div[data-baseweb="modal-container"] {{
        background-color: {popover_bg} !important;
        color: {text_color} !important;
        border: 1px solid {border_color} !important;
        border-radius: 18px !important;
        box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4) !important;
    }}

    /* Primary & Secondary Buttons Styling */
    button, div[data-testid="stButton"] > button, div.stButton > button {{
        background: {btn_bg} !important;
        color: #FFFFFF !important;
        border: 1px solid {btn_border} !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        padding: 0.55rem 1.2rem !important;
        box-shadow: {btn_shadow} !important;
        transition: all 0.2s ease-in-out !important;
    }}
    button:hover, div[data-testid="stButton"] > button:hover, div.stButton > button:hover {{
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 24px rgba(99, 102, 241, 0.4) !important;
        color: #FFFFFF !important;
    }}

    /* Radio Pills for Tabs Navigation */
    div[data-testid="stRadio"] div[role="radiogroup"] {{
        background: {"#F1F5F9" if is_light else "#111827"};
        padding: 6px;
        border-radius: 16px;
        border: 1px solid {border_color};
        gap: 8px;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label {{
        background: {card_bg};
        color: {subtext_color} !important;
        padding: 10px 22px;
        border-radius: 12px;
        border: 1px solid {border_color};
        cursor: pointer;
        transition: all 0.2s ease-in-out;
        font-weight: 700 !important;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label:hover {{
        border-color: #6366F1;
        color: {text_color} !important;
    }}
    div[data-testid="stRadio"] div[role="radiogroup"] label[data-checked="true"] {{
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 50%, #8B5CF6 100%) !important;
        color: #FFFFFF !important;
        border-color: #8B5CF6 !important;
        box-shadow: 0 4px 16px rgba(79, 70, 229, 0.4) !important;
    }}

    /* Card Box Styling */
    .card-box {{
        background: {card_bg} !important;
        border: 1px solid {card_border} !important;
        border-radius: 18px !important;
        padding: 1.8rem !important;
        box-shadow: {card_shadow} !important;
        backdrop-filter: blur(12px) !important;
        margin-bottom: 1.2rem;
    }}
    
    /* Target Prediction Outcome Card Styling */
    .target-pred-card {{
        background: {target_card_bg} !important;
        border: 1px solid {target_card_border} !important;
        border-radius: 18px !important;
        padding: 2rem !important;
        box-shadow: {card_shadow} !important;
        backdrop-filter: blur(12px) !important;
        color: {text_color} !important;
    }}
    
    /* Top Brand Hero Banner */
    .top-brand {{
        background: linear-gradient(135deg, #4F46E5 0%, #6366F1 45%, #8B5CF6 100%) !important;
        border-radius: 18px;
        padding: 1.6rem 2.2rem;
        border: 1px solid rgba(139, 92, 246, 0.4);
        box-shadow: 0 12px 36px rgba(79, 70, 229, 0.25);
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 2rem;
    }}

    /* Code Block Contrast */
    code {{
        background: transparent !important;
        color: {text_color} !important;
        border: none !important;
    }}

    /* Placeholder Text Contrast */
    input::placeholder, textarea::placeholder {{
        color: {"#64748b" if is_light else "#94A3B8"} !important;
        opacity: 0.8 !important;
    }}
</style>
""", unsafe_allow_html=True)

# Load Models & Assets
assets = tm.get_trained_model()
importance_pcts = assets.get('importance_pcts', {
    'Hours Studied': 38.0,
    'Sample Question Papers Practiced': 25.0,
    'Sleep Hours': 20.0,
    'Previous Scores': 12.0,
    'Extracurricular Activities': 5.0
})

# ============================================================
# TOP HERO HEADER BAR
# ============================================================
st.markdown("""
<div class="top-brand">
    <div>
        <div style="font-size: 2.2rem; font-weight: 900; color: #FFFFFF; letter-spacing: -0.5px; display: flex; align-items: center; gap: 10px;">
            🎓 STUDYPREP
        </div>
        <div style="color: #E0E7FF; font-size: 1.05rem; font-weight: 600; margin-top: 4px;">
            AI-Powered Student Performance & Target Prediction
        </div>
    </div>
    <div>
        <span style="background: rgba(15, 23, 42, 0.6); backdrop-filter: blur(8px); color: #22D3EE; border: 1px solid rgba(34, 211, 238, 0.4); padding: 8px 16px; border-radius: 20px; font-weight: 700; font-size: 0.85rem; display: inline-flex; align-items: center; gap: 8px; box-shadow: 0 4px 14px rgba(0,0,0,0.2);">
            <span style="height: 8px; width: 8px; background-color: #22D3EE; border-radius: 50%; display: inline-block; box-shadow: 0 0 10px #22D3EE;"></span>
            ● STUDYPREP AI Active
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# Main Pill Navigation Tabs
nav_choice = st.radio(
    "Navigation Tabs",
    ["🎯 Predict", "📋 To-Do", "📊 Analyze / History"],
    horizontal=True,
    label_visibility="collapsed"
)

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# TAB 1: PREDICT (STUDYPREP PREDICTION ENGINE)
# ============================================================
if nav_choice == "🎯 Predict":
    st.subheader("STUDYPREP Target Prediction Engine")
    st.caption("Analyze your study habits and academic data to estimate your performance outcome.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col_inputs, col_target = st.columns([1.6, 1.1])
    
    with col_inputs:
        st.markdown("<div class='card-box'>", unsafe_allow_html=True)
        
        # Real-time Column Search/Filter Bar
        search_query = st.text_input("🔍 Filter Features", placeholder="Type feature name to filter...").strip().lower()
        
        # Priority Order: Hours Studied (38%), PYQs (25%), Sleep (20%), Previous Scores (12%), Extracurriculars (5%)
        all_features_meta = [
            {"name": "Hours Studied", "key": "hours_std", "min": 0, "max": 24, "val": 7, "step": 1, "type": "num", "desc": "Daily study & revision hours (Priority Weight: 38%)"},
            {"name": "Sample Question Papers Practiced", "key": "papers_pract", "min": 0, "max": 20, "val": 4, "step": 1, "type": "num", "desc": "Mock PYQ exam papers completed (Priority Weight: 25%)"},
            {"name": "Sleep Hours", "key": "sleep_hrs", "min": 0, "max": 24, "val": 7, "step": 1, "type": "num", "desc": "Sleep & recovery per night (Priority Weight: 20%)"},
            {"name": "Previous Scores", "key": "prev_score", "min": 0, "max": 100, "val": 78, "step": 1, "type": "num", "desc": "Previous academic test score (12%)"},
            {"name": "Extracurricular Activities", "key": "extra_act", "options": ["Yes", "No"], "val": "Yes", "type": "select", "desc": "Participation in extracurricular activities (5%)"},
        ]
        
        filtered_features = [f for f in all_features_meta if search_query in f["name"].lower()]
        
        if not filtered_features:
            st.warning("No matching features found for your search query.")
        
        # Table Header
        h1, h2, h3 = st.columns([2.2, 1.6, 1.8])
        h1.markdown("**Feature Name**")
        h2.markdown("**Priority Weight**")
        h3.markdown("**Value Input**")
        st.divider()
        
        input_values = {}
        
        for item in all_features_meta:
            fname = item["name"]
            weight_pct = importance_pcts.get(fname, 15.0)
            
            if search_query and search_query not in fname.lower():
                input_values[fname] = item["val"]
                continue
                
            c_name, c_weight, c_val = st.columns([2.2, 1.6, 1.8])
            
            c_name.markdown(f"**{fname}**  \n<small style='color:#CBD5E1; font-weight:600;'>{item['desc']}</small>", unsafe_allow_html=True)
            
            c_weight.progress(int(min(weight_pct, 100)) / 100.0)
            c_weight.caption(f"Priority: `{weight_pct:.1f}%`")
            
            if item["type"] == "num":
                input_values[fname] = c_val.number_input(fname, min_value=item["min"], max_value=item["max"], value=item["val"], step=item["step"], label_visibility="collapsed", key=f"inp_{item['key']}")
            else:
                sel_v = c_val.selectbox(fname, item["options"], index=0 if item["val"] == "Yes" else 1, label_visibility="collapsed", key=f"inp_{item['key']}")
                input_values[fname] = 1 if sel_v == "Yes" else 0
                
            st.divider()
            
        predict_clicked = st.button("🚀 Predict Target Outcome", use_container_width=True, type="primary")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_target:
        if hasattr(tm, 'predict_pass_chance'):
            res = tm.predict_pass_chance(
                hours_studied=input_values["Hours Studied"],
                previous_scores=input_values["Previous Scores"],
                extracurricular=input_values["Extracurricular Activities"],
                sleep_hours=input_values["Sleep Hours"],
                sample_papers=input_values["Sample Question Papers Practiced"]
            )
        else:
            rf_c = assets['rf_classifier']
            rf_m = assets['rf_model']
            df_in = pd.DataFrame([{
                'Hours Studied': float(input_values["Hours Studied"]),
                'Previous Scores': float(input_values["Previous Scores"]),
                'Extracurricular Activities': int(1 if str(input_values["Extracurricular Activities"]).lower() in ['yes', '1'] else 0),
                'Sleep Hours': float(input_values["Sleep Hours"]),
                'Sample Question Papers Practiced': float(input_values["Sample Question Papers Practiced"])
            }])[tm.FEATURE_COLUMNS]
            pr = rf_c.predict_proba(df_in)[0]
            p_pass = round(float(pr[1]) * 100, 2)
            p_fail = round(float(pr[0]) * 100, 2)
            est_s = round(float(np.clip(rf_m.predict(df_in)[0], 10.0, 100.0)), 2)
            res = {
                'pass_chance': p_pass,
                'fail_chance': p_fail,
                'estimated_score': est_s,
                'status': 'DISTINCTION / HIGH PASS' if p_pass >= 75.0 else ('PASS / GRADUATE' if p_pass >= 50.0 else 'FAIL / AT RISK'),
                'recommendation': 'Keep up study hours and PYQ targets.'
            }
        
        pass_pct = res['pass_chance']
        fail_pct = res['fail_chance']
        est_score = res['estimated_score']
        
        if pass_pct >= 75.0:
            status_label = "DISTINCTION / HIGH PASS"
            status_color = "#22D3EE"
        elif pass_pct >= 50.0:
            status_label = "PASS / GRADUATE"
            status_color = "#34D399"
        else:
            status_label = "FAIL / AT RISK"
            status_color = "#F87171"
            
        rec_text = res.get('recommendation', 'Keep up study hours and PYQ practice targets.')
        
        card_html = f"""
        <div class="target-pred-card">
            <div style="display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid rgba(139, 92, 246, 0.25); padding-bottom: 0.8rem; margin-bottom: 1rem;">
                <span style="font-size: 0.85rem; font-weight: 800; text-transform: uppercase; letter-spacing: 1px; color: #94A3B8;">TARGET PREDICTION OUTCOME</span>
                <span style="color: #22D3EE; font-size: 0.85rem; font-weight: 800; background: rgba(34, 211, 238, 0.12); border: 1px solid rgba(34, 211, 238, 0.3); padding: 4px 12px; border-radius: 20px;">⚡ STUDYPREP AI</span>
            </div>
            <div style="color: {status_color}; font-size: 2.1rem; font-weight: 900; letter-spacing: -0.5px; margin-bottom: 0.8rem;">
                {status_label}
            </div>
            <div style="margin-bottom: 1.2rem;">
                <span style="font-size: 1.25rem; font-weight: 800; color: #F8FAFC;">Estimated Score: {est_score:.2f} / 100</span>
            </div>
            <div style="margin-bottom: 1.2rem;">
                <div style="display: flex; justify-content: space-between; font-weight: 700; color: #CBD5E1; font-size: 0.9rem; margin-bottom: 6px;">
                    <span>Passing Probability</span>
                    <span style="color: #22D3EE; font-weight: 800;">{pass_pct:.2f}%</span>
                </div>
                <div style="background: rgba(15, 23, 42, 0.8); border-radius: 8px; height: 12px; overflow: hidden; border: 1px solid rgba(139, 92, 246, 0.25);">
                    <div style="width: {pass_pct}%; background: linear-gradient(90deg, #6366F1 0%, #22D3EE 100%); height: 100%; border-radius: 8px;"></div>
                </div>
            </div>
            <div style="background: rgba(15, 23, 42, 0.7); border: 1px solid rgba(139, 92, 246, 0.3); padding: 1.1rem; border-radius: 14px; font-size: 0.9rem; color: #CBD5E1; line-height: 1.5;">
                💡 <b>Key Influencing Factors</b>: {rec_text}
            </div>
        </div>
        """
        st.markdown(card_html, unsafe_allow_html=True)


# ============================================================
# TAB 2: TO-DO (STUDYPREP PLANNER)
# ============================================================
elif nav_choice == "📋 To-Do":
    st.subheader("📋 STUDYPREP Productivity Dashboard & Study Planner")
    st.caption("Organize priority study sessions, PYQ mock papers, and daily recovery goals.")
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Quick Preset Buttons
    st.markdown("### ⚡ Quick Priority Task Presets")
    q_col1, q_col2, q_col3 = st.columns(3)
    
    if q_col1.button("➕ Add 3 PYQs Mock Papers Goal", use_container_width=True):
        db.add_todo("Solve 3 PYQ Sample Exam Papers", "Practice Papers", 3.0, 3, date.today())
        st.success("Added 3 PYQs Practice task!")
        st.rerun()
        
    if q_col2.button("➕ Add 5 Hrs Study Session", use_container_width=True):
        db.add_todo("Complete 5 Hours Intensive Revision", "Study Session", 5.0, 0, date.today())
        st.success("Added Study Session task!")
        st.rerun()
        
    if q_col3.button("➕ Add 8 Hrs Sleep Goal", use_container_width=True):
        db.add_todo("Maintain 8 Hours Recovery Sleep", "Sleep & Wellness", 8.0, 0, date.today())
        st.success("Added Sleep Goal task!")
        st.rerun()
        
    st.markdown("---")
    
    c_left, c_right = st.columns([1, 1.8])
    
    with c_left:
        st.markdown("<div class='card-box'>", unsafe_allow_html=True)
        st.subheader("➕ Create Custom Task")
        with st.form("todo_form", clear_on_submit=True):
            t_desc = st.text_input("Task Description", placeholder="e.g., Complete Physics PYQs")
            t_cat = st.selectbox("Category", ["Practice Papers", "Study Session", "Sleep & Wellness", "Extracurricular"])
            t_hrs = st.number_input("Hours Allocated", 0.5, 12.0, 2.0, 0.5)
            t_papers = st.number_input("Sample Question Papers Target", 0, 10, 1 if t_cat == "Practice Papers" else 0)
            t_due = st.date_input("Due Date", date.today())
            
            if st.form_submit_button("Save Task"):
                if t_desc.strip():
                    db.add_todo(t_desc.strip(), t_cat, t_hrs, t_papers, t_due)
                    st.success("Task saved successfully!")
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with c_right:
        st.subheader("📌 Active Task Dashboard")
        todos_df = db.get_all_todos()
        
        todo_search = st.text_input("🔍 Search tasks...", placeholder="Search tasks by name or category...").strip().lower()
        
        if not todos_df.empty:
            if todo_search:
                todos_df = todos_df[todos_df['task'].str.lower().str.contains(todo_search) | todos_df['category'].str.lower().str.contains(todo_search)]
                
            for idx, r in todos_df.iterrows():
                is_done = bool(r['completed'])
                cat_name = r['category']
                
                if cat_name == "Practice Papers":
                    badge_html = '<span style="background: rgba(139, 92, 246, 0.2); color: #C084FC; border: 1px solid rgba(192, 132, 252, 0.4); padding: 3px 10px; border-radius: 12px; font-weight: 700; font-size: 0.8rem;">🔥 Priority PYQ</span>'
                elif cat_name == "Study Session":
                    badge_html = '<span style="background: rgba(99, 102, 241, 0.2); color: #818CF8; border: 1px solid rgba(129, 140, 248, 0.4); padding: 3px 10px; border-radius: 12px; font-weight: 700; font-size: 0.8rem;">📖 Study</span>'
                elif cat_name == "Sleep & Wellness":
                    badge_html = '<span style="background: rgba(34, 211, 238, 0.2); color: #22D3EE; border: 1px solid rgba(34, 211, 238, 0.4); padding: 3px 10px; border-radius: 12px; font-weight: 700; font-size: 0.8rem;">😴 Sleep & Recovery</span>'
                else:
                    badge_html = '<span style="background: rgba(203, 213, 225, 0.15); color: #CBD5E1; border: 1px solid rgba(203, 213, 225, 0.3); padding: 3px 10px; border-radius: 12px; font-weight: 700; font-size: 0.8rem;">🎨 Extracurricular</span>'
                
                status_indicator = '<span style="color: #34D399; font-weight: 800;">✓ Completed</span>' if is_done else '<span style="color: #94A3B8; font-weight: 700;">⏳ Pending</span>'
                
                task_card_html = f"""
                <div style="background: #1E293B; border: 1px solid rgba(139, 92, 246, 0.35); border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: 0.8rem; box-shadow: 0 4px 18px rgba(0,0,0,0.25);">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span style="font-size: 1.05rem; font-weight: 800; color: #F8FAFC;">{r['task']}</span>
                            <span style="margin-left: 8px;">{badge_html}</span>
                        </div>
                        <div>
                            {status_indicator}
                        </div>
                    </div>
                    <div style="color: #94A3B8; font-size: 0.85rem; margin-top: 6px; display: flex; gap: 14px;">
                        <span>📅 Due: <b>{r['due_date']}</b></span>
                        <span>🕒 Allocated: <b>{r['hours_allocated']} hrs</b></span>
                        <span>📄 Papers Target: <b>{r['sample_papers_target']}</b></span>
                    </div>
                </div>
                """
                
                col_card, col_c, col_d = st.columns([4.2, 0.9, 0.7])
                col_card.markdown(task_card_html, unsafe_allow_html=True)
                
                if col_c.button("✅ Done" if is_done else "⏳ Mark", key=f"td_{r['id']}"):
                    db.toggle_todo_status(r['id'], r['completed'])
                    st.rerun()
                    
                if col_d.button("🗑️", key=f"del_td_{r['id']}"):
                    db.delete_todo(r['id'])
                    st.rerun()
        else:
            st.info("No active tasks recorded yet.")


# ============================================================
# TAB 3: ANALYZE / HISTORY
# ============================================================
elif nav_choice == "📊 Analyze / History":
    st.header("📊 STUDYPREP Performance Analytics & History")
    st.caption("Analyze historical study patterns, rise & fall performance trajectories, and feature importance distributions.")
    
    logs_df = db.get_all_performance_logs()
    todos_df = db.get_all_todos()
    
    sub_tab0, sub_tab1, sub_tab2, sub_tab3 = st.tabs([
        "📈 Rise & Fall Trend & Strategy",
        "📋 To-Do & Task Execution History", 
        "📜 Daily Performance Logs", 
        "📊 Priority Feature Distribution"
    ])
    
    # ------------------------------------------------------------
    # SUB-TAB 0: PERFORMANCE RISE & FALL TREND & FUTURE STRATEGY
    # ------------------------------------------------------------
    with sub_tab0:
        st.subheader("📈 Performance Rise & Fall Trajectory & Prep Strategy")
        st.write("Track how study habits, sleep, and PYQ paper practice drive performance peaks and dips over time.")
        
        if not logs_df.empty:
            logs_sorted = logs_df.sort_values("log_date", ascending=True).copy()
            
            # Compute Peak, Dip, and Trajectory metrics
            valid_scores = logs_sorted['predicted_score'].dropna()
            peak_score = valid_scores.max() if not valid_scores.empty else 0.0
            peak_row = logs_sorted[logs_sorted['predicted_score'] == peak_score].iloc[0] if not valid_scores.empty else None
            peak_date = peak_row['log_date'] if peak_row is not None else "N/A"
            
            trough_score = valid_scores.min() if not valid_scores.empty else 0.0
            trough_row = logs_sorted[logs_sorted['predicted_score'] == trough_score].iloc[0] if not valid_scores.empty else None
            trough_date = trough_row['log_date'] if trough_row is not None else "N/A"
            
            first_score = valid_scores.iloc[0] if len(valid_scores) > 0 else 0.0
            last_score = valid_scores.iloc[-1] if len(valid_scores) > 0 else 0.0
            net_change = last_score - first_score
            trend_icon = "📈 Rising" if net_change > 0 else ("📉 Dip" if net_change < 0 else "➡️ Stable")
            
            # High-Yield Metrics Bar
            m_c1, m_c2, m_c3, m_c4 = st.columns(4)
            m_c1.metric("Highest Performance Peak", f"{peak_score:.1f} / 100", f"Peak on {peak_date}")
            m_c2.metric("Lowest Trough Dip", f"{trough_score:.1f} / 100", f"Dip on {trough_date}")
            m_c3.metric("Net Trend Trajectory", f"{net_change:+.1f} pts", f"{trend_icon}")
            
            # Calculate optimal study habit combination from top 3 peak days
            top_days = logs_sorted.nlargest(min(3, len(logs_sorted)), "predicted_score")
            opt_hrs = top_days['hours_studied'].mean()
            opt_papers = top_days['sample_papers'].mean()
            m_c4.metric("Optimal Strategy Target", f"{opt_hrs:.1f} hrs study", f"{opt_papers:.0f} PYQ papers/day")
            
            st.markdown("---")
            
            # Interactive Rise & Fall Dual-Axis Chart using Plotly Graph Objects
            fig_trend = go.Figure()
            
            # 1. Line for Predicted Score Index
            fig_trend.add_trace(go.Scatter(
                x=logs_sorted['log_date'],
                y=logs_sorted['predicted_score'],
                name='Predicted Score Index',
                mode='lines+markers',
                line=dict(color='#22D3EE', width=3),
                marker=dict(size=8),
                yaxis='y1'
            ))
            
            # 2. Line for Actual Score (if present)
            if 'actual_score' in logs_sorted.columns and logs_sorted['actual_score'].dropna().count() > 0:
                fig_trend.add_trace(go.Scatter(
                    x=logs_sorted['log_date'],
                    y=logs_sorted['actual_score'],
                    name='Actual Exam Score',
                    mode='lines+markers',
                    line=dict(color='#34D399', width=3, dash='dash'),
                    marker=dict(size=8, symbol='diamond'),
                    yaxis='y1'
                ))
                
            # 3. Bar trace for Daily Study Hours (Right Y-axis)
            fig_trend.add_trace(go.Bar(
                x=logs_sorted['log_date'],
                y=logs_sorted['hours_studied'],
                name='Hours Studied',
                opacity=0.35,
                marker_color='#6366F1',
                yaxis='y2'
            ))
            
            # 4. Bar trace for PYQs Practiced (Right Y-axis)
            fig_trend.add_trace(go.Bar(
                x=logs_sorted['log_date'],
                y=logs_sorted['sample_papers'],
                name='PYQ Papers Practiced',
                opacity=0.45,
                marker_color='#8B5CF6',
                yaxis='y2'
            ))
            
            fig_trend.update_layout(
                title='📈 Student Performance Rise & Fall Trajectory vs. Study Inputs',
                template=plotly_theme,
                paper_bgcolor='#0F172A',
                plot_bgcolor='#1E293B',
                xaxis=dict(title='Date'),
                yaxis=dict(
                    title='Score / Index (0-100)',
                    range=[40, 100],
                    side='left'
                ),
                yaxis2=dict(
                    title='Study Hours / PYQ Papers',
                    overlaying='y',
                    side='right',
                    range=[0, 15]
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=450
            )
            
            st.plotly_chart(fig_trend, use_container_width=True)
            
            # Comparative Diagnostic Breakdown (Rise vs Fall Root Causes)
            st.subheader("🔍 Performance Rise vs. Dip Comparative Root Cause Analysis")
            
            high_days = logs_sorted[logs_sorted['predicted_score'] >= 75.0]
            low_days = logs_sorted[logs_sorted['predicted_score'] < 75.0]
            
            rc_c1, rc_c2 = st.columns(2)
            with rc_c1:
                st.markdown("<div class='card-box'>", unsafe_allow_html=True)
                st.markdown("### 🟢 Characteristics of Performance PEAK Days")
                if not high_days.empty:
                    st.markdown(f"""
                    - 📖 **Avg Study Hours**: `{high_days['hours_studied'].mean():.1f} hrs/day`
                    - 📄 **Avg PYQ Mock Papers**: `{high_days['sample_papers'].mean():.1f} papers/day`
                    - 😴 **Avg Sleep Hours**: `{high_days['sleep_hours'].mean():.1f} hrs/day`
                    - 🎯 **Average Score Index**: `{high_days['predicted_score'].mean():.1f} / 100`
                    - 💡 **Key Driver**: Consistent PYQ practice & balanced 7.5+ hrs recovery sleep.
                    """)
                else:
                    st.info("No high performance peak entries recorded yet.")
                st.markdown("</div>", unsafe_allow_html=True)
                    
            with rc_c2:
                st.markdown("<div class='card-box'>", unsafe_allow_html=True)
                st.markdown("### 🔴 Characteristics of Performance DIP Days")
                if not low_days.empty:
                    st.markdown(f"""
                    - 📖 **Avg Study Hours**: `{low_days['hours_studied'].mean():.1f} hrs/day`
                    - 📄 **Avg PYQ Mock Papers**: `{low_days['sample_papers'].mean():.1f} papers/day`
                    - 😴 **Avg Sleep Hours**: `{low_days['sleep_hours'].mean():.1f} hrs/day`
                    - 🎯 **Average Score Index**: `{low_days['predicted_score'].mean():.1f} / 100`
                    - ⚠️ **Key Root Cause**: Low study hours (<5.0 hrs) or sleep deficit (<6.0 hrs).
                    """)
                else:
                    st.info("No performance dip entries recorded.")
                st.markdown("</div>", unsafe_allow_html=True)
            
            st.markdown("---")
            
            # AI Future Preparation Strategy Recommender Card
            st.subheader("🎓 STUDYPREP Future Preparation AI Action Strategy")
            
            avg_opt_study = max(7.5, opt_hrs)
            avg_opt_pyqs = max(4, int(round(opt_papers)))
            
            strat_card_html = f"""
            <div style="background: linear-gradient(135deg, #1E293B 0%, #0F172A 100%); border: 1px solid rgba(139, 92, 246, 0.45); border-radius: 18px; padding: 1.8rem; color: #F8FAFC; box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4);">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.2rem;">
                    <h4 style="margin: 0; color: #F8FAFC; font-size: 1.2rem; font-weight: 800;">🚀 Personal Future Preparation Plan</h4>
                    <span style="background: rgba(99, 102, 241, 0.2); color: #22D3EE; border: 1px solid rgba(34, 211, 238, 0.4); padding: 4px 14px; border-radius: 20px; font-weight: 800; font-size: 0.8rem;">ML AI RECOMMENDED</span>
                </div>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; margin-bottom: 1.2rem;">
                    <div style="background: rgba(15, 23, 42, 0.7); padding: 1rem; border-radius: 12px; border-left: 4px solid #6366F1;">
                        <span style="color: #CBD5E1; font-size: 0.85rem; font-weight: 700;">1. Daily Study Target</span>
                        <div style="font-size: 1.4rem; font-weight: 900; color: #F8FAFC; margin-top: 4px;">{avg_opt_study:.1f} Hours / Day</div>
                        <span style="color: #94A3B8; font-size: 0.8rem;">Focus on priority chapters & revision</span>
                    </div>
                    <div style="background: rgba(15, 23, 42, 0.7); padding: 1rem; border-radius: 12px; border-left: 4px solid #8B5CF6;">
                        <span style="color: #CBD5E1; font-size: 0.85rem; font-weight: 700;">2. PYQs Paper Target</span>
                        <div style="font-size: 1.4rem; font-weight: 900; color: #F8FAFC; margin-top: 4px;">{avg_opt_pyqs} Mock Papers / Day</div>
                        <span style="color: #94A3B8; font-size: 0.8rem;">Highest correlation with exam score rise</span>
                    </div>
                    <div style="background: rgba(15, 23, 42, 0.7); padding: 1rem; border-radius: 12px; border-left: 4px solid #22D3EE;">
                        <span style="color: #CBD5E1; font-size: 0.85rem; font-weight: 700;">3. Recovery Sleep Target</span>
                        <div style="font-size: 1.4rem; font-weight: 900; color: #F8FAFC; margin-top: 4px;">7.5 - 8.0 Hours</div>
                        <span style="color: #94A3B8; font-size: 0.8rem;">Prevents cognitive fatigue & score dips</span>
                    </div>
                </div>
                <div style="background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(139, 92, 246, 0.3); padding: 1rem; border-radius: 12px; font-size: 0.95rem; line-height: 1.5; color: #CBD5E1;">
                    💡 <b>Strategy Summary for Upcoming Exams</b>: Historical data demonstrates that your performance rises sharply when combining <b>{avg_opt_pyqs}+ PYQ question paper sessions</b> with at least <b>{avg_opt_study:.1f} hours of study</b>. Score dips were strongly associated with days having low practice papers or sleep under 6 hours. Follow this 3-step target to maintain peak trajectory!
                </div>
            </div>
            """
            st.markdown(strat_card_html, unsafe_allow_html=True)
            
        else:
            st.info("No performance log records available to analyze trends.")

    # ------------------------------------------------------------
    # SUB-TAB 1: TO-DO & TASK EXECUTION HISTORY ANALYTICS
    # ------------------------------------------------------------
    with sub_tab1:
        st.subheader("📋 Historical To-Do Task Execution & Goal Completion")
        
        if not todos_df.empty:
            total_tasks = len(todos_df)
            completed_tasks = len(todos_df[todos_df['completed'] == 1])
            completion_rate = (completed_tasks / total_tasks * 100) if total_tasks > 0 else 0.0
            total_hrs_logged = todos_df['hours_allocated'].sum()
            total_hrs_completed = todos_df[todos_df['completed'] == 1]['hours_allocated'].sum()
            total_papers_target = todos_df['sample_papers_target'].sum()
            total_papers_completed = todos_df[todos_df['completed'] == 1]['sample_papers_target'].sum()
            
            tc1, tc2, tc3, tc4, tc5 = st.columns(5)
            tc1.metric("Total Tasks Logged", f"{total_tasks}")
            tc2.metric("Completed Tasks", f"{completed_tasks} / {total_tasks}")
            tc3.metric("Completion Rate", f"{completion_rate:.1f}%")
            tc4.metric("Study Hours Done", f"{total_hrs_completed:.1f} / {total_hrs_logged:.1f} hrs")
            tc5.metric("PYQs Practiced", f"{total_papers_completed} / {total_papers_target} papers")
            st.markdown("---")
            
            # Visual To-Do Charts
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                cat_summary = todos_df.groupby(['category', 'completed']).size().reset_index(name='count')
                cat_summary['Status'] = cat_summary['completed'].map({1: 'Completed ✅', 0: 'Pending ⏳'})
                fig_cat = px.bar(
                    cat_summary,
                    x="category",
                    y="count",
                    color="Status",
                    title="Task Execution Breakdown by Category",
                    barmode="group",
                    template=plotly_theme,
                    color_discrete_map={'Completed ✅': '#34D399', 'Pending ⏳': '#F87171'}
                )
                fig_cat.update_layout(paper_bgcolor='#0F172A', plot_bgcolor='#1E293B')
                st.plotly_chart(fig_cat, use_container_width=True)
                
            with chart_col2:
                daily_todo = todos_df.groupby(['due_date', 'completed'])['hours_allocated'].sum().reset_index()
                daily_todo['Status'] = daily_todo['completed'].map({1: 'Completed Hrs', 0: 'Pending Hrs'})
                fig_timeline = px.bar(
                    daily_todo,
                    x="due_date",
                    y="hours_allocated",
                    color="Status",
                    title="Daily Planned vs Completed Study Hours Timeline",
                    barmode="stack",
                    template=plotly_theme,
                    color_discrete_map={'Completed Hrs': '#22D3EE', 'Pending Hrs': '#8B5CF6'}
                )
                fig_timeline.update_layout(paper_bgcolor='#0F172A', plot_bgcolor='#1E293B')
                st.plotly_chart(fig_timeline, use_container_width=True)
            
            st.markdown("---")
            
        # Filters and Controls Bar
        fc1, fc2, fc3, fc4 = st.columns([2, 1.5, 1.5, 1])
        with fc1:
            t_search = st.text_input("🔍 Search To-Do History...", placeholder="Filter by task or category...", key="todo_hist_search").strip()
        with fc2:
            status_filter = st.selectbox("Filter Status", ["All Statuses", "Completed Only ✅", "Pending Only ⏳"])
        with fc3:
            cat_filter = st.selectbox("Filter Category", ["All Categories", "Practice Papers", "Study Session", "Sleep & Wellness", "Extracurricular"])
        with fc4:
            st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Reset To-Do History", use_container_width=True):
                db.reset_todos()
                st.success("To-Do history reset to clean sample records!")
                st.rerun()
        
        # Add Historical Task Expander
        with st.expander("➕ Log Historical / Custom Task Entry"):
            with st.form("add_hist_todo_form", clear_on_submit=True):
                ht_col1, ht_col2, ht_col3 = st.columns(3)
                ht_task = ht_col1.text_input("Task Description", placeholder="e.g. Completed Chemistry Mock Exam")
                ht_cat = ht_col2.selectbox("Category", ["Practice Papers", "Study Session", "Sleep & Wellness", "Extracurricular"])
                ht_hrs = ht_col3.number_input("Hours Allocated", 0.5, 12.0, 3.0, 0.5)
                
                ht_col4, ht_col5, ht_col6 = st.columns(3)
                ht_papers = ht_col4.number_input("Sample Question Papers Target", 0, 10, 2 if ht_cat == "Practice Papers" else 0)
                ht_date = ht_col5.date_input("Due Date", date.today())
                ht_status = ht_col6.selectbox("Task Status", ["Completed", "Pending"])
                
                if st.form_submit_button("Save Historical Task"):
                    if ht_task.strip():
                        db.add_todo(ht_task.strip(), ht_cat, ht_hrs, ht_papers, ht_date)
                        if ht_status == "Completed":
                            new_df = db.get_all_todos()
                            latest_id = new_df['id'].max()
                            db.toggle_todo_status(latest_id, 0)
                        st.success(f"Task '{ht_task.strip()}' logged successfully!")
                        st.rerun()

        # Display Interactive Data Table for To-Dos
        if not todos_df.empty:
            filtered_df = todos_df.copy()
            if t_search:
                filtered_df = filtered_df[filtered_df['task'].str.lower().str.contains(t_search.lower()) | filtered_df['category'].str.lower().str.contains(t_search.lower())]
            if status_filter == "Completed Only ✅":
                filtered_df = filtered_df[filtered_df['completed'] == 1]
            elif status_filter == "Pending Only ⏳":
                filtered_df = filtered_df[filtered_df['completed'] == 0]
            if cat_filter != "All Categories":
                filtered_df = filtered_df[filtered_df['category'] == cat_filter]
                
            filtered_df['Status'] = filtered_df['completed'].map({1: 'Completed ✅', 0: 'Pending ⏳'})
            display_cols = ['id', 'due_date', 'task', 'category', 'hours_allocated', 'sample_papers_target', 'Status', 'created_at']
            st.dataframe(filtered_df[display_cols], use_container_width=True, hide_index=True)
            
            with st.expander("⚙️ Manage Specific To-Do Task"):
                m_col1, m_col2 = st.columns(2)
                with m_col1:
                    todo_action_id = st.selectbox("Select Task", todos_df['id'].tolist(), format_func=lambda x: f"ID {x}: [{todos_df[todos_df['id']==x]['due_date'].values[0]}] {todos_df[todos_df['id']==x]['task'].values[0]} ({'Completed' if todos_df[todos_df['id']==x]['completed'].values[0]==1 else 'Pending'})", key="mgmt_todo_sel")
                with m_col2:
                    st.markdown("<div style='margin-top:28px;'></div>", unsafe_allow_html=True)
                    btn_togg, btn_del = st.columns(2)
                    cur_stat = todos_df[todos_df['id']==todo_action_id]['completed'].values[0]
                    if btn_togg.button("Toggle Status ✅/⏳", key=f"togg_hist_{todo_action_id}"):
                        db.toggle_todo_status(todo_action_id, cur_stat)
                        st.success("Status updated!")
                        st.rerun()
                    if btn_del.button("🗑️ Delete Task", key=f"del_hist_{todo_action_id}"):
                        db.delete_todo(todo_action_id)
                        st.success("Task deleted!")
                        st.rerun()
        else:
            st.info("No To-Do items found in history.")

    # ------------------------------------------------------------
    # SUB-TAB 2: DAILY PERFORMANCE LOGS
    # ------------------------------------------------------------
    with sub_tab2:
        st.subheader("Logged Daily Entries")
        
        if not logs_df.empty:
            avg_study = logs_df['hours_studied'].mean()
            avg_papers = logs_df['sample_papers'].mean()
            avg_sleep = logs_df['sleep_hours'].mean()
            avg_score = logs_df['predicted_score'].dropna().mean() if 'predicted_score' in logs_df.columns else 75.0
            
            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Avg Study Hours", f"{avg_study:.1f} hrs", help="Priority Weight: 38%")
            mc2.metric("Avg PYQs Practiced", f"{avg_papers:.1f} papers", help="Priority Weight: 25%")
            mc3.metric("Avg Sleep Hours", f"{avg_sleep:.1f} hrs", help="Priority Weight: 20%")
            mc4.metric("Avg Predicted Index", f"{avg_score:.1f} / 100")
            st.markdown("---")
        
        c_search, c_reset = st.columns([3, 1])
        with c_search:
            hist_search = st.text_input("🔍 Search history by date or notes...", placeholder="Search date e.g. 2026-08...").strip()
        with c_reset:
            st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Reset Daily Logs", use_container_width=True):
                db.reset_performance_logs()
                st.success("Daily performance logs reset to clean, unique entries!")
                st.rerun()
        
        with st.expander("➕ Add / Update Daily History Entry"):
            with st.form("log_history_form", clear_on_submit=True):
                hl_col1, hl_col2, hl_col3 = st.columns(3)
                h_date = hl_col1.date_input("Date", date.today())
                h_hrs = hl_col2.number_input("Hours Studied", 0.0, 24.0, 6.0, 0.5)
                h_prev = hl_col3.number_input("Previous Test Score", 0.0, 100.0, 75.0, 1.0)
                
                hl_col4, hl_col5, hl_col6 = st.columns(3)
                h_extra = hl_col4.selectbox("Extracurricular Activities", ["Yes", "No"])
                h_sleep = hl_col5.number_input("Sleep Hours", 0.0, 12.0, 7.5, 0.5)
                h_papers = hl_col6.number_input("Sample Question Papers", 0, 15, 3, 1)
                
                hl_col7, hl_col8 = st.columns(2)
                h_act_score = hl_col7.number_input("Actual Score (Optional, leave 0 for Pending)", 0.0, 100.0, 0.0, 1.0)
                h_notes = hl_col8.text_input("Daily Notes / Summary", placeholder="e.g., Solved 3 PYQ papers and revised Physics")
                
                if st.form_submit_button("Save Performance Entry"):
                    actual_val = float(h_act_score) if h_act_score > 0 else None
                    try:
                        res = tm.predict_pass_chance(h_hrs, h_prev, h_extra, h_sleep, h_papers)
                        pred_val = res['estimated_score']
                    except Exception:
                        pred_val = round(h_prev * 0.95 + h_hrs * 0.8, 1)
                    
                    db.save_performance_log(h_date, h_hrs, h_prev, h_extra, h_sleep, h_papers, actual_val, pred_val, h_notes)
                    st.success(f"Performance log for {h_date} saved successfully!")
                    st.rerun()
        
        if not logs_df.empty:
            if hist_search:
                logs_df = logs_df[logs_df['log_date'].str.contains(hist_search) | logs_df['notes'].str.lower().str.contains(hist_search.lower())]
            
            st.dataframe(logs_df, use_container_width=True, hide_index=True)
            
            with st.expander("🗑️ Delete Specific Daily Log Entry"):
                del_id = st.selectbox("Select Log Entry to Delete", logs_df['id'].tolist(), format_func=lambda x: f"ID {x}: {logs_df[logs_df['id']==x]['log_date'].values[0]} ({logs_df[logs_df['id']==x]['notes'].values[0]})")
                if st.button("Delete Log", type="primary"):
                    db.delete_performance_log(del_id)
                    st.success(f"Deleted log ID {del_id}")
                    st.rerun()
        else:
            st.info("No performance logs recorded yet.")

    # ------------------------------------------------------------
    # SUB-TAB 3: PRIORITY FEATURE DISTRIBUTION
    # ------------------------------------------------------------
    with sub_tab3:
        st.subheader("STUDYPREP Priority Feature Weights")
        
        imp_df = pd.DataFrame({
            "Feature": list(importance_pcts.keys()),
            "Priority Weight (%)": list(importance_pcts.values())
        }).sort_values("Priority Weight (%)", ascending=True)
        
        fig = px.bar(
            imp_df,
            x="Priority Weight (%)",
            y="Feature",
            orientation="h",
            title="STUDYPREP Priority Feature Weights (%)",
            template=plotly_theme,
            color="Priority Weight (%)",
            color_continuous_scale="Purples"
        )
        fig.update_layout(paper_bgcolor='#0F172A', plot_bgcolor='#1E293B')
        st.plotly_chart(fig, use_container_width=True)
