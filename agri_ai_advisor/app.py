from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from src.advisor import assess_farm
from src.chatbot import generate_ai_reply
from src.model import load_or_train_model
from src.reporting import build_history_dataframe, load_history, save_assessment


st.set_page_config(
    page_title="Agri AI Advisor",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=Cormorant+Garamond:wght@600;700&display=swap');
        html, body, [class*="css"], [data-testid="stAppViewContainer"] { font-family: 'Sora', sans-serif; }
        .stApp {
            background:
                radial-gradient(circle at 10% 12%, rgba(244, 177, 65, 0.24), transparent 22%),
                radial-gradient(circle at 84% 18%, rgba(57, 147, 90, 0.18), transparent 20%),
                linear-gradient(180deg, #f7f3e8 0%, #eef4de 46%, #f6fbf2 100%);
            color: #1f3423;
        }
        .block-container { padding-top: 1.4rem; padding-bottom: 2.4rem; }
        [data-testid="stSidebar"] { background: linear-gradient(180deg, #183222 0%, #275437 100%); }
        [data-testid="stSidebar"] * { color: #f4f8f1 !important; }
        .hero {
            border-radius: 32px; padding: 2rem 2.2rem; margin-bottom: 1.2rem; color: #fbfff4;
            background: linear-gradient(135deg, rgba(42, 92, 46, 0.96), rgba(106, 139, 64, 0.94));
            box-shadow: 0 26px 90px rgba(36, 63, 34, 0.22); position: relative; overflow: hidden;
        }
        .hero:after {
            content: ""; position: absolute; right: -40px; bottom: -60px; width: 220px; height: 220px;
            border-radius: 50%; background: rgba(255,255,255,0.10);
        }
        .hero-title { font-family: 'Cormorant Garamond', serif; font-size: 3.3rem; line-height: 1; margin-bottom: 0.4rem; }
        .hero-copy { max-width: 760px; font-size: 1rem; color: rgba(250,255,244,0.92); }
        .pill {
            display: inline-block; margin: 0.1rem 0.4rem 0.1rem 0; padding: 0.42rem 0.82rem; border-radius: 999px;
            background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.18); font-size: 0.84rem; font-weight: 600;
        }
        .panel {
            background: rgba(255,255,255,0.72); backdrop-filter: blur(14px); border-radius: 26px; padding: 1.2rem;
            border: 1px solid rgba(63, 102, 59, 0.10); box-shadow: 0 20px 64px rgba(70, 91, 56, 0.10); margin-bottom: 1rem;
        }
        .section-title { font-family: 'Cormorant Garamond', serif; font-size: 1.95rem; color: #244125; margin-bottom: 0.15rem; }
        .section-copy { color: #627560; margin-bottom: 0.9rem; }
        .metric-card {
            background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(247,249,241,0.96)); border-radius: 22px; padding: 1rem;
            border: 1px solid rgba(83, 121, 61, 0.10); min-height: 110px; box-shadow: 0 12px 38px rgba(70, 91, 56, 0.08);
        }
        .metric-label { font-size: 0.76rem; letter-spacing: 0.14em; text-transform: uppercase; color: #74856f; }
        .metric-value { font-size: 1.55rem; font-weight: 800; color: #213b26; margin-top: 0.4rem; }
        .metric-help { font-size: 0.9rem; color: #65785e; margin-top: 0.35rem; }
        .chat-shell {
            background: linear-gradient(180deg, #eef5e4 0%, #e3f0d8 100%); border-radius: 24px; padding: 1rem;
            border: 1px solid rgba(93, 131, 66, 0.14);
        }
        .chat-user, .chat-ai { padding: 0.9rem 1rem; border-radius: 18px; margin-bottom: 0.8rem; white-space: pre-wrap; line-height: 1.55; }
        .chat-user { background: #fffef8; margin-left: 12%; color: #2e3d27; }
        .chat-ai { background: #24512d; margin-right: 12%; color: #f4fbef; }
        .stButton > button, .stDownloadButton > button {
            border-radius: 14px; border: 0; color: #fff; font-weight: 700;
            background: linear-gradient(135deg, #3c7b36 0%, #8aa33a 100%); box-shadow: 0 14px 34px rgba(75, 109, 48, 0.18);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def panel_start() -> None:
    st.markdown('<div class="panel">', unsafe_allow_html=True)


def panel_end() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def section_header(title: str, copy: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-copy">{copy}</div>', unsafe_allow_html=True)


def metric_row(metrics: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(metrics))
    for column, (label, value, help_text) in zip(columns, metrics):
        column.markdown(
            f"<div class='metric-card'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div><div class='metric-help'>{help_text}</div></div>",
            unsafe_allow_html=True,
        )


def init_state() -> None:
    if "latest_assessment" not in st.session_state:
        st.session_state.latest_assessment = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-title">Agri AI Advisor</div>
            <div class="hero-copy">
                A fresh agriculture intelligence workspace for crop disease prediction, pesticide direction,
                soil-weather crop suitability, and a built-in AI doubt assistant for farmers and students.
            </div>
            <div style="margin-top: 0.9rem;">
                <span class="pill">Crop disease prediction</span>
                <span class="pill">Suitable crop guidance</span>
                <span class="pill">Pesticide direction</span>
                <span class="pill">Soil and weather analysis</span>
                <span class="pill">Farmer AI chat</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def collect_farm_inputs() -> dict:
    panel_start()
    section_header("Field Input Lab", "Enter the crop, soil, and weather signals that describe the current farm condition.")
    left, right = st.columns(2, gap="large")
    with left:
        farm = {
            "crop_type": st.selectbox("Crop Type", ["Rice", "Wheat", "Tomato", "Cotton", "Maize", "Potato"]),
            "soil_type": st.selectbox("Soil Type", ["Loamy", "Clay", "Sandy", "Silty"]),
            "season": st.selectbox("Season", ["Kharif", "Rabi", "Zaid"]),
            "temperature_c": st.slider("Temperature (C)", 10, 45, 28),
            "humidity_pct": st.slider("Humidity (%)", 20, 100, 72),
            "rainfall_mm": st.slider("Rainfall (mm)", 0, 320, 110),
            "sunlight_hours": st.slider("Sunlight Hours", 2, 12, 7),
        }
    with right:
        farm.update(
            {
                "soil_ph": st.slider("Soil pH", 4.5, 8.5, 6.5, 0.1),
                "nitrogen": st.slider("Nitrogen", 10, 130, 62),
                "phosphorus": st.slider("Phosphorus", 5, 100, 45),
                "potassium": st.slider("Potassium", 10, 110, 52),
                "soil_moisture_pct": st.slider("Soil Moisture (%)", 10, 90, 48),
                "leaf_spot_severity": st.slider("Leaf Spot Severity (%)", 0, 100, 24),
                "yellowing_pct": st.slider("Leaf Yellowing (%)", 0, 100, 18),
                "pest_count": st.slider("Observed Pest Count", 0, 40, 8),
            }
        )
    panel_end()
    return farm


def overview_page(history_df: pd.DataFrame, artifacts) -> None:
    render_hero()
    latest_pressure = f"{history_df.iloc[-1]['adjusted_pressure']:.1%}" if not history_df.empty else "N/A"
    latest_crop = history_df.iloc[-1]["crop_type"] if not history_df.empty else "No runs yet"
    metric_row(
        [
            ("Model Accuracy", str(artifacts.metrics["accuracy"]), "Synthetic demo model quality"),
            ("Macro F1", str(artifacts.metrics["macro_f1"]), "Balanced across disease classes"),
            ("Analyses Saved", str(len(history_df)), "Local field assessments stored"),
            ("Latest Pressure", latest_pressure, f"Most recent crop: {latest_crop}"),
        ]
    )

    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        panel_start()
        section_header("What This Project Does", "Built from scratch for agriculture instead of adapting a medical project.")
        st.write("- Predicts probable crop disease class from soil, symptom, and weather inputs")
        st.write("- Suggests suitable crops for the same field condition")
        st.write("- Gives pesticide direction and non-spray preventive actions")
        st.write("- Adds a chat-style AI assistant for farmer doubts")
        st.write("- Stores previous analyses locally for dashboard-style review")
        panel_end()
    with right:
        panel_start()
        section_header("Current Model Source", "The app is ready with a synthetic agriculture dataset and can later accept a real CSV.")
        st.caption(artifacts.dataset_note)
        st.code(
            "crop_type, soil_type, season, temperature_c, humidity_pct, rainfall_mm,\n"
            "soil_ph, nitrogen, phosphorus, potassium, soil_moisture_pct,\n"
            "leaf_spot_severity, yellowing_pct, pest_count, sunlight_hours, target"
        )
        panel_end()

    if not history_df.empty:
        left, right = st.columns(2, gap="large")
        with left:
            panel_start()
            section_header("Pressure Trend", "Watch how estimated field pressure changes across saved analyses.")
            st.line_chart(history_df.set_index("generated_at")[["adjusted_pressure", "base_confidence"]])
            panel_end()
        with right:
            panel_start()
            section_header("Weather Snapshot Trend", "A fast view of humidity and rainfall in recent analyses.")
            st.line_chart(history_df.set_index("generated_at")[["humidity_pct", "rainfall_mm"]])
            panel_end()


def diagnosis_page() -> None:
    farm = collect_farm_inputs()
    if st.button("Analyze Farm With AI", type="primary", use_container_width=True):
        assessment = assess_farm(farm)
        st.session_state.latest_assessment = assessment
        save_assessment(assessment)
        st.session_state.chat_history = []

        metric_row(
            [
                ("Predicted Disease", assessment["predicted_disease"], "Top model prediction"),
                ("Model Confidence", f"{assessment['base_confidence']:.1%}", "Raw classifier confidence"),
                ("Field Pressure", f"{assessment['adjusted_pressure']:.1%}", assessment["pressure_level"]),
                ("Farm Score", f"{assessment['farm_score']}/100", "Overall field strength"),
            ]
        )

        left, right = st.columns(2, gap="large")
        with left:
            panel_start()
            section_header("Recommendations", "Actionable field advice based on the current crop, soil, symptoms, and weather.")
            for item in assessment["recommendations"]:
                st.write(f"- {item}")
            st.markdown("#### Summary")
            st.write(assessment["summary"])
            panel_end()
        with right:
            panel_start()
            section_header("Suitable Crops", "Alternative crops that fit the current soil-weather profile.")
            if assessment["suitable_crops"]:
                for crop in assessment["suitable_crops"]:
                    st.write(f"- {crop}")
            else:
                st.write("No strong crop alternatives were identified from the current conditions.")
            st.markdown("#### Top Drivers")
            for driver in assessment["drivers"]:
                st.write(f"- {driver}")
            panel_end()

        panel_start()
        section_header("Disease Probability Mix", "The model also scores alternate possibilities so the output is not a blind single label.")
        probability_df = pd.DataFrame(
            {
                "Disease": list(assessment["probability_map"].keys()),
                "Probability": list(assessment["probability_map"].values()),
            }
        ).set_index("Disease")
        st.bar_chart(probability_df)
        panel_end()


def ai_assistant_page() -> None:
    assessment = st.session_state.latest_assessment
    panel_start()
    section_header("Farmer AI Doubt Assistant", "Ask questions about disease, pesticide, crop suitability, soil, or weather.")
    st.write("Try prompts like:")
    st.write("- What disease is likely in my field?")
    st.write("- Which crop is best for this soil?")
    st.write("- Should I spray pesticide now?")
    st.write("- How do I reduce disease pressure?")
    panel_end()

    panel_start()
    st.markdown('<div class="chat-shell">', unsafe_allow_html=True)
    for item in st.session_state.chat_history:
        st.markdown(f"<div class='chat-user'>{item['question']}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='chat-ai'>{item['answer']}</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    panel_end()

    with st.form("chat_form"):
        question = st.text_area("Ask your agriculture question", height=110, placeholder="Example: Which pesticide direction is safer for this crop?")
        submitted = st.form_submit_button("Ask AI Assistant")

    if submitted:
        if not question.strip():
            st.warning("Please enter a question for the AI assistant.")
        else:
            answer = generate_ai_reply(question, assessment)
            st.session_state.chat_history.append({"question": question.strip(), "answer": answer})
            st.rerun()

    if assessment is None:
        st.info("Run one farm analysis first if you want the assistant to answer from your field context.")


def history_page(history_df: pd.DataFrame) -> None:
    panel_start()
    section_header("Analysis History", "Review previously saved consultations from the local project history.")
    if history_df.empty:
        st.info("No saved analyses yet. Run the farm diagnosis page first.")
    else:
        metric_row(
            [
                ("Saved Runs", str(len(history_df)), "Total local consultations"),
                ("Latest Disease", str(history_df.iloc[-1]["predicted_disease"]), "Most recent result"),
                ("Latest Crop", str(history_df.iloc[-1]["crop_type"]), "Last analyzed crop"),
                ("Updated", history_df.iloc[-1]["generated_at"].strftime("%d %b %Y"), "Last analysis date"),
            ]
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.line_chart(history_df.set_index("generated_at")[["adjusted_pressure", "farm_score"]])
        with right:
            disease_counts = history_df["predicted_disease"].value_counts().rename_axis("Disease").to_frame("Count")
            st.bar_chart(disease_counts)
        st.dataframe(history_df.sort_values("generated_at", ascending=False), use_container_width=True)
        st.download_button(
            "Download History CSV",
            history_df.to_csv(index=False).encode("utf-8"),
            file_name=f"agri_ai_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
        )
    panel_end()


def main() -> None:
    inject_styles()
    init_state()
    artifacts = load_or_train_model()
    history = load_history()
    history_df = build_history_dataframe(history)

    st.sidebar.markdown("## Agri AI Advisor")
    st.sidebar.caption("Fresh standalone agriculture project")
    page = st.sidebar.radio("Workspace", ["Overview", "Farm Diagnosis", "AI Assistant", "History"])
    st.sidebar.markdown("---")
    st.sidebar.write("Designed for crop disease prediction, crop planning, and farmer support.")

    if page == "Overview":
        overview_page(history_df, artifacts)
    elif page == "Farm Diagnosis":
        render_hero()
        diagnosis_page()
    elif page == "AI Assistant":
        render_hero()
        ai_assistant_page()
    else:
        render_hero()
        history_page(history_df)


if __name__ == "__main__":
    main()
