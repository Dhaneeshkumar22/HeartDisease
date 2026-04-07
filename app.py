from __future__ import annotations

import base64
from datetime import datetime

import pandas as pd
import streamlit as st

from src.database import DatabaseClient
from src.model import load_or_train_model
from src.report_parser import parse_uploaded_report
from src.reporting import build_assessment_dataframe, build_printable_report
from src.risk_engine import assess_patient


st.set_page_config(
    page_title="CardioAI Prevent",
    page_icon="H",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;700;800&family=DM+Serif+Display&display=swap');
        html, body, [class*="css"], [data-testid="stAppViewContainer"] {
            font-family: 'Manrope', sans-serif;
        }
        .stApp {
            background:
                radial-gradient(circle at 10% 15%, rgba(40, 175, 149, 0.22), transparent 24%),
                radial-gradient(circle at 88% 16%, rgba(255, 133, 102, 0.18), transparent 26%),
                radial-gradient(circle at 84% 82%, rgba(72, 135, 255, 0.14), transparent 24%),
                linear-gradient(180deg, #f5fbfc 0%, #eef4fb 48%, #f9fbfd 100%);
            color: #17313c;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(7, 45, 59, 0.98) 0%, rgba(19, 83, 102, 0.96) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }
        [data-testid="stSidebar"] .stRadio > div {
            gap: 0.35rem;
        }
        [data-testid="stSidebar"] .stRadio label {
            background: linear-gradient(180deg, rgba(255,255,255,0.08), rgba(255,255,255,0.05));
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 16px;
            padding: 0.45rem 0.7rem;
        }
        [data-testid="stSidebar"] * {
            color: #f4fbff !important;
        }
        .hero-card {
            position: relative;
            overflow: hidden;
            border-radius: 30px;
            padding: 2rem 2.1rem;
            background: linear-gradient(130deg, rgba(10, 83, 103, 0.94), rgba(30, 142, 126, 0.92));
            color: #f5ffff;
            box-shadow: 0 24px 80px rgba(13, 55, 73, 0.22);
            border: 1px solid rgba(255, 255, 255, 0.12);
        }
        .hero-card::after {
            content: "";
            position: absolute;
            inset: auto -80px -90px auto;
            width: 220px;
            height: 220px;
            background: rgba(255, 255, 255, 0.10);
            border-radius: 50%;
        }
        .hero-title {
            font-family: 'DM Serif Display', serif;
            font-size: 3rem;
            line-height: 1.03;
            color: #f6ffff;
            margin-bottom: 0.55rem;
        }
        .hero-subtitle {
            font-size: 1.02rem;
            color: rgba(244, 252, 255, 0.92);
        }
        .metric-chip {
            background: linear-gradient(180deg, rgba(255,255,255,0.92), rgba(240,249,251,0.94));
            border: 1px solid rgba(22, 123, 133, 0.10);
            border-radius: 20px;
            padding: 1rem 1rem;
            min-height: 106px;
            box-shadow: 0 14px 40px rgba(23, 71, 82, 0.08);
        }
        .metric-title {
            font-size: 0.74rem;
            color: #53707f;
            text-transform: uppercase;
            letter-spacing: 0.14em;
        }
        .metric-value {
            font-size: 1.5rem;
            font-weight: 700;
            color: #173a49;
        }
        .metric-help {
            font-size: 0.9rem;
            color: #668391;
            margin-top: 0.35rem;
        }
        .panel-card {
            background: rgba(255, 255, 255, 0.74);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(31, 97, 128, 0.12);
            border-radius: 24px;
            padding: 1.2rem;
            box-shadow: 0 18px 65px rgba(41, 77, 101, 0.10);
        }
        .section-title {
            font-family: 'DM Serif Display', serif;
            font-size: 1.8rem;
            color: #123746;
            margin-bottom: 0.2rem;
        }
        .section-copy {
            color: #5d7886;
            margin-bottom: 1rem;
        }
        .list-pill {
            background: rgba(20, 130, 145, 0.08);
            border: 1px solid rgba(20, 130, 145, 0.14);
            border-radius: 999px;
            color: #10586a;
            display: inline-block;
            padding: 0.4rem 0.75rem;
            margin: 0.15rem 0.35rem 0.15rem 0;
            font-size: 0.88rem;
            font-weight: 600;
        }
        .wa-shell {
            background: linear-gradient(180deg, #edf8ff 0%, #dff0ff 100%);
            border-radius: 24px;
            padding: 1rem;
            border: 1px solid rgba(36, 112, 181, 0.16);
        }
        .wa-bubble {
            background: #ffffff;
            border-radius: 18px 18px 4px 18px;
            padding: 0.9rem 1rem;
            box-shadow: 0 8px 24px rgba(28, 76, 122, 0.12);
            max-width: 92%;
            margin-left: auto;
            color: #15304b;
            line-height: 1.5;
            white-space: pre-wrap;
        }
        .wa-meta {
            font-size: 0.78rem;
            color: #52718b;
            margin-top: 0.45rem;
            text-align: right;
        }
        .sidebar-brand {
            background: linear-gradient(180deg, rgba(255,255,255,0.10), rgba(255,255,255,0.04));
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 22px;
            padding: 1rem;
            margin-bottom: 1rem;
        }
        .sidebar-brand h2 {
            margin: 0;
            font-family: 'DM Serif Display', serif;
            font-size: 1.55rem;
        }
        .sidebar-brand p {
            margin: 0.35rem 0 0;
            font-size: 0.88rem;
            color: rgba(244, 251, 255, 0.84);
        }
        .profile-shell {
            display: flex;
            align-items: center;
            gap: 0.9rem;
            background: linear-gradient(180deg, rgba(255,255,255,0.09), rgba(255,255,255,0.05));
            border: 1px solid rgba(255,255,255,0.10);
            border-radius: 22px;
            padding: 0.9rem;
            margin-bottom: 1rem;
        }
        .profile-avatar {
            width: 56px;
            height: 56px;
            border-radius: 50%;
            background: linear-gradient(135deg, #8ef0d6 0%, #b2d0ff 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #103349;
            font-weight: 800;
            font-size: 1.2rem;
            overflow: hidden;
            flex-shrink: 0;
        }
        .profile-avatar img {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }
        .profile-name {
            font-weight: 800;
            font-size: 1rem;
            margin: 0;
        }
        .profile-meta {
            font-size: 0.82rem;
            color: rgba(244, 251, 255, 0.82);
            margin: 0.1rem 0 0;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 14px;
            border: 0;
            background: linear-gradient(135deg, #107a8b 0%, #1cb49a 100%);
            color: white;
            font-weight: 700;
            box-shadow: 0 14px 34px rgba(17, 120, 135, 0.18);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    if "db" not in st.session_state:
        st.session_state.db = DatabaseClient()
    if "user" not in st.session_state:
        st.session_state.user = None
    if "prefill_report" not in st.session_state:
        st.session_state.prefill_report = {}


def open_panel() -> None:
    st.markdown('<div class="panel-card">', unsafe_allow_html=True)


def close_panel() -> None:
    st.markdown("</div>", unsafe_allow_html=True)


def section_header(title: str, copy: str) -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-copy">{copy}</div>', unsafe_allow_html=True)


def file_to_data_url(uploaded_file) -> str:
    file_bytes = uploaded_file.getvalue()
    mime = uploaded_file.type or "image/png"
    encoded = base64.b64encode(file_bytes).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def render_sidebar_identity(user: dict) -> None:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <h2>Intellico Care</h2>
            <p>Precision heart-prevention workspace</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    picture = user.get("profile_picture", "")
    initials = "".join(part[:1].upper() for part in user.get("full_name", "User").split()[:2]) or "U"
    avatar_html = f'<img src="{picture}" alt="Profile" />' if picture else initials
    st.sidebar.markdown(
        f"""
        <div class="profile-shell">
            <div class="profile-avatar">{avatar_html}</div>
            <div>
                <p class="profile-name">{user.get("full_name", "User")}</p>
                <p class="profile-meta">{user.get("email", "")}</p>
                <p class="profile-meta">{user.get("goal", "Preventive care")}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_row(metrics: list[tuple[str, str, str]]) -> None:
    columns = st.columns(len(metrics))
    for column, (title, value, help_text) in zip(columns, metrics):
        column.markdown(
            f"<div class='metric-chip'><div class='metric-title'>{title}</div><div class='metric-value'>{value}</div><div class='metric-help'>{help_text}</div></div>",
            unsafe_allow_html=True,
        )


def auth_screen(db: DatabaseClient) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">CardioAI Prevent</div>
            <p class="hero-subtitle">Personalized heart disease prevention with AI risk scoring, elevated report dashboards, chart-based monitoring, and friendlier patient follow-up.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <span class="list-pill">Food habits</span>
        <span class="list-pill">Sleep quality</span>
        <span class="list-pill">Exercise trends</span>
        <span class="list-pill">Report upload</span>
        <span class="list-pill">Monthly charts</span>
        <span class="list-pill">Reminder preview</span>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns(2, gap="large")
    with left:
        open_panel()
        section_header("Sign In", "Access saved assessments, visual reports, and reminder logs.")
        with st.form("signin_form"):
            email = st.text_input("Email")
            password = st.text_input("Password", type="password")
            login = st.form_submit_button("Login")
        if login:
            user = db.authenticate_user(email=email.strip().lower(), password=password)
            if user:
                st.session_state.user = user
                st.rerun()
            else:
                st.error("Invalid email or password.")
        close_panel()
    with right:
        open_panel()
        section_header("Create Account", "Use your own password directly so signup feels complete and realistic.")
        with st.form("signup_form"):
            full_name = st.text_input("Full Name")
            email = st.text_input("Email Address")
            phone = st.text_input("Phone Number")
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            password = st.text_input("Create Password", type="password")
            confirm_password = st.text_input("Confirm Password", type="password")
            signup = st.form_submit_button("Sign Up")
        if signup:
            if db.find_user_by_email(email.strip().lower()):
                st.error("This account already exists. Please sign in with that email.")
            elif not password:
                st.error("Please create a password.")
            elif len(password) < 6:
                st.error("Password must be at least 6 characters long.")
            elif password != confirm_password:
                st.error("Passwords do not match.")
            else:
                result = db.create_user(
                    {
                        "full_name": full_name.strip(),
                        "email": email.strip().lower(),
                        "phone": phone.strip(),
                        "age": int(age),
                        "password": password,
                    }
                )
                if result["ok"]:
                    st.success("Account created successfully. You can sign in now.")
                else:
                    st.error(result["message"])
        close_panel()


def reminder_banner(db: DatabaseClient, user: dict) -> None:
    reminder = db.get_due_reminder(user["user_id"])
    if reminder["due"]:
        st.warning(reminder["message"])
    else:
        st.info(reminder["message"])


def profile_page(db: DatabaseClient, user: dict) -> None:
    open_panel()
    section_header("Personal Profile", "Update your contact details, wellness goal, and password from one clean profile screen.")
    goals = ["Preventive care", "Reduce blood pressure", "Improve cholesterol", "Weight management"]
    current_goal = user.get("goal", goals[0])
    goal_index = goals.index(current_goal) if current_goal in goals else 0
    with st.form("profile_form"):
        full_name = st.text_input("Full Name", value=user.get("full_name", ""))
        phone = st.text_input("Phone", value=user.get("phone", ""))
        age = st.number_input("Age", min_value=18, max_value=100, value=int(user.get("age", 35)))
        goal = st.selectbox("Primary Goal", goals, index=goal_index)
        new_password = st.text_input("Change Password", type="password")
        profile_picture = st.file_uploader("Profile Picture", type=["png", "jpg", "jpeg"])
        save = st.form_submit_button("Save Profile")
    if save:
        picture_data = user.get("profile_picture", "")
        if profile_picture is not None:
            picture_data = file_to_data_url(profile_picture)
        db.update_user_profile(
            user["user_id"],
            {
                "full_name": full_name.strip(),
                "phone": phone.strip(),
                "age": int(age),
                "goal": goal,
                "new_password": new_password,
                "profile_picture": picture_data,
            },
        )
        st.session_state.user = db.get_user(user["user_id"])
        st.success("Profile updated successfully.")
        st.rerun()
    close_panel()


def collect_assessment_inputs(prefill: dict) -> tuple[dict, dict]:
    open_panel()
    section_header("Clinical and Lifestyle Inputs", "Blend medical observations with everyday habits to generate a more realistic personalized report.")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("#### Clinical Factors")
        medical = {
            "age": st.slider("Age", 25, 90, int(prefill.get("age", 52))),
            "sex": st.selectbox("Sex", [0, 1], format_func=lambda v: "Female" if v == 0 else "Male", index=int(prefill.get("sex", 1))),
            "cp": st.selectbox("Chest Pain Type", [0, 1, 2, 3], index=int(prefill.get("cp", 1))),
            "trestbps": st.slider("Resting Blood Pressure", 90, 200, int(prefill.get("trestbps", 130))),
            "chol": st.slider("Cholesterol", 100, 420, int(prefill.get("chol", 220))),
            "fbs": st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1], index=int(prefill.get("fbs", 0))),
            "restecg": st.selectbox("Resting ECG", [0, 1, 2], index=int(prefill.get("restecg", 1))),
            "thalach": st.slider("Maximum Heart Rate", 70, 210, int(prefill.get("thalach", 150))),
            "exang": st.selectbox("Exercise Induced Angina", [0, 1], index=int(prefill.get("exang", 0))),
            "oldpeak": st.slider("ST Depression", 0.0, 6.2, float(prefill.get("oldpeak", 1.0)), step=0.1),
            "slope": st.selectbox("Slope", [0, 1, 2], index=int(prefill.get("slope", 1))),
            "ca": st.selectbox("Major Vessels", [0, 1, 2, 3, 4], index=int(prefill.get("ca", 0))),
            "thal": st.selectbox("Thal", [0, 1, 2, 3], index=int(prefill.get("thal", 2))),
        }
    with col2:
        st.markdown("#### Lifestyle Personalization")
        lifestyle = {
            "smoking_status": st.selectbox("Smoking Status", ["never", "former", "current"]),
            "alcohol_per_week": st.slider("Alcohol Units Per Week", 0, 25, 2),
            "exercise_days": st.slider("Exercise Days Per Week", 0, 7, 3),
            "diet_quality": st.selectbox("Food Habit Quality", ["poor", "average", "good", "excellent"]),
            "fruit_veg_servings": st.slider("Fruit and Vegetable Servings Per Day", 0, 10, 3),
            "sleep_hours": st.slider("Sleep Hours Per Night", 3, 10, 7),
            "stress_level": st.slider("Stress Level", 1, 10, 5),
            "bmi": st.slider("BMI", 15.0, 45.0, 24.0, 0.1),
            "family_history": st.selectbox("Family History of Heart Disease", ["no", "yes"]),
            "water_intake_liters": st.slider("Water Intake (Liters/Day)", 0.5, 5.0, 2.0, 0.1),
            "screen_time_hours": st.slider("Screen Time (Hours/Day)", 1, 16, 6),
            "medication_adherence": st.selectbox("Medication Adherence", ["good", "partial", "poor"]),
        }
    close_panel()
    return medical, lifestyle


def assessment_page(db: DatabaseClient, user: dict) -> None:
    medical, lifestyle = collect_assessment_inputs(st.session_state.prefill_report)
    if st.button("Generate Detailed Assessment", type="primary", use_container_width=True):
        assessment = assess_patient(medical=medical, lifestyle=lifestyle)
        db.add_assessment(user["user_id"], assessment)
        render_metric_row(
            [
                ("Base ML Risk", f"{assessment['base_probability']:.1%}", "Core model output"),
                ("Adjusted Risk", f"{assessment['adjusted_probability']:.1%}", "After lifestyle refinement"),
                ("Risk Level", assessment["risk_level"], "Overall prevention band"),
                ("Lifestyle Score", f"{assessment['lifestyle_score']}/100", "Health-behavior strength"),
            ]
        )
        left, right = st.columns(2, gap="large")
        with left:
            open_panel()
            section_header("Recommendations", "Actionable prevention suggestions generated from medical and habit-related signals.")
            for item in assessment["recommendations"]:
                st.write(f"- {item}")
            st.markdown("#### AI Summary")
            st.write(assessment["summary"])
            close_panel()
        with right:
            open_panel()
            section_header("Risk Drivers", "The main factors currently influencing the result.")
            for driver in assessment["risk_drivers"]:
                st.write(f"- {driver}")
            report_html = build_printable_report(user=user, assessment=assessment)
            st.download_button("Download Printable HTML Report", report_html, file_name=f"heart_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html", mime="text/html", use_container_width=True)
            close_panel()
        st.success("Assessment saved to monthly history.")


def history_page(db: DatabaseClient, user: dict) -> None:
    assessments = db.list_assessments(user["user_id"])
    if not assessments:
        st.info("No assessment history yet. Generate your first report from the AI Risk Assessment page.")
        return
    history_df = build_assessment_dataframe(assessments)
    render_metric_row(
        [
            ("Assessments", str(len(history_df)), "Saved monthly snapshots"),
            ("Latest Risk", f"{history_df.iloc[-1]['adjusted_probability']:.1%}", "Most recent adjusted score"),
            ("Latest BP", str(int(history_df.iloc[-1]['trestbps'])), "Resting blood pressure"),
            ("Latest Cholesterol", str(int(history_df.iloc[-1]['chol'])), "Latest cholesterol input"),
        ]
    )
    left, right = st.columns(2, gap="large")
    with left:
        open_panel()
        section_header("Risk Trend", "Follow how the base and adjusted probabilities change over time.")
        st.line_chart(history_df.set_index("created_at")[["adjusted_probability", "base_probability"]])
        close_panel()
    with right:
        open_panel()
        section_header("Vitals Trend", "See how blood pressure, cholesterol, and max heart rate evolve monthly.")
        st.line_chart(history_df.set_index("created_at")[["trestbps", "chol", "thalach"]])
        close_panel()
    open_panel()
    section_header("Monthly History Table", "A clean table that can also be exported for documentation or doctor review.")
    st.dataframe(history_df.sort_values("created_at", ascending=False), use_container_width=True)
    st.download_button("Download Monthly Report CSV", history_df.to_csv(index=False).encode("utf-8"), file_name="monthly_heart_reports.csv", mime="text/csv")
    close_panel()


def upload_page() -> None:
    open_panel()
    section_header("Upload Old Report", "Upload a photo, scan, or PDF summary to prefill useful factors for a more detailed assessment.")
    uploaded = st.file_uploader("Upload image or PDF", type=["png", "jpg", "jpeg", "pdf"])
    if uploaded is None:
        close_panel()
        return
    result = parse_uploaded_report(uploaded)
    if result["ok"]:
        st.success(result["message"])
        st.text_area("Extracted Text", result["text"], height=220)
        st.json(result["fields"])
        if st.button("Use Parsed Values in Assessment"):
            st.session_state.prefill_report = result["fields"]
            st.success("Parsed values loaded. Open the AI Risk Assessment page.")
    else:
        st.error(result["message"])
        if result.get("text"):
            st.text_area("Recovered Text", result["text"], height=220)
    close_panel()


def build_reminder_message(user: dict, reminder: dict) -> str:
    return (
        f"Hello {user['full_name']},\n\n"
        f"This is your monthly heart-health follow-up reminder from Intellico Care.\n"
        f"Recommended checkup date: {reminder['recommended_date']}\n\n"
        "Please review your blood pressure, cholesterol, sleep, food habits, exercise routine, and medicine schedule.\n"
        "Reply after your checkup so we can keep your monthly trend updated."
    )


def notifications_page(db: DatabaseClient, user: dict) -> None:
    reminder = db.get_due_reminder(user["user_id"])
    generated_message = build_reminder_message(user, reminder)
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        open_panel()
        section_header("Reminder Center", "Create a realistic patient-facing follow-up experience with reminder previews and saved logs.")
        if reminder["due"]:
            st.warning(reminder["message"])
        else:
            st.success(reminder["message"])
        st.text_area("Editable Reminder Message", generated_message, height=180, key="reminder_message")
        if st.button("Save Reminder Message"):
            db.save_message(user["user_id"], st.session_state.reminder_message)
            st.success("Reminder message saved in the log.")
        close_panel()
    with right:
        open_panel()
        section_header("Reminder Preview", "A polished message-card preview for presentation and user experience.")
        st.markdown(
            f"""
            <div class="wa-shell">
                <div class="wa-bubble">{st.session_state.get('reminder_message', generated_message)}</div>
                <div class="wa-meta">Intellico Care | now</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        close_panel()
    messages = db.list_messages(user["user_id"])
    if messages:
        open_panel()
        section_header("Message History", "Previously saved monthly reminder messages.")
        st.dataframe(pd.DataFrame(messages), use_container_width=True)
        close_panel()


def dashboard(db: DatabaseClient, user: dict) -> None:
    artifacts = load_or_train_model()
    st.markdown(
        f"<div class='hero-card'><div class='hero-title'>Welcome, {user.get('full_name', 'User')}</div><p class='hero-subtitle'>Track risk over time, refine prevention strategies, upload older reports, and manage follow-up reminders from one polished workspace.</p></div>",
        unsafe_allow_html=True,
    )
    reminder_banner(db, user)
    render_sidebar_identity(user)
    render_metric_row(
        [
            ("Model Accuracy", str(artifacts.metrics["accuracy"]), "Current prediction model"),
            ("ROC-AUC", str(artifacts.metrics["roc_auc"]), "Ranking performance"),
            ("Data Mode", "Real CSV" if "Loaded real dataset" in artifacts.dataset_note else "Demo Data", "Training source"),
            ("Storage", db.storage_mode, "Persistence backend"),
        ]
    )
    st.caption(artifacts.dataset_note)
    page = st.sidebar.radio("Control Center", ["Overview", "AI Risk Assessment", "History and Charts", "Upload Old Report", "Notifications", "Profile"])
    if st.sidebar.button("Logout", use_container_width=True):
        st.session_state.user = None
        st.rerun()
    if page == "Overview":
        assessments = db.list_assessments(user["user_id"])
        open_panel()
        section_header("Platform Highlights", "Designed to feel like a real patient-care dashboard rather than a plain machine-learning demo.")
        st.write("- AI prediction using structured health data")
        st.write("- Lifestyle-aware personalization for food, stress, exercise, and sleep")
        st.write("- Monthly report tracking through charts")
        st.write("- Upload and parse older reports from images or PDFs")
        st.write("- Reminder system for monthly checkups and message history")
        st.write("- Login, signup, profile, and Mongo-backed storage")
        close_panel()
        if assessments:
            history_df = build_assessment_dataframe(assessments)
            open_panel()
            section_header("Trend Snapshot", "A quick elevated view of risk and lifestyle progress.")
            st.area_chart(history_df.set_index("created_at")[["adjusted_probability", "lifestyle_score"]])
            close_panel()
    elif page == "AI Risk Assessment":
        assessment_page(db, user)
    elif page == "History and Charts":
        history_page(db, user)
    elif page == "Upload Old Report":
        upload_page()
    elif page == "Notifications":
        notifications_page(db, user)
    else:
        profile_page(db, user)


def main() -> None:
    inject_styles()
    init_state()
    user = st.session_state.user
    db = st.session_state.db
    if user is None:
        auth_screen(db)
        return
    refreshed_user = db.get_user(user["user_id"])
    if refreshed_user is None:
        st.session_state.user = None
        st.rerun()
        return
    st.session_state.user = refreshed_user
    dashboard(db, refreshed_user)


if __name__ == "__main__":
    main()
