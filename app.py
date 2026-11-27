


import streamlit as st
import pandas as pd
import joblib
import sqlite3
import plotly.express as px

from datetime import datetime
from pathlib import Path
from io import BytesIO

# PDF GENERATION IMPORTS
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.barcharts import HorizontalBarChart


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "student_performance_model.pkl"

DB_NAME = BASE_DIR / "student_predictions.db"


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
}

.main-title {
    font-size: 36px;
    font-weight: bold;
    color: #60A5FA;
}

.subtitle {
    font-size: 16px;
    color: #AAB4C3;
}

.success-box {
    background-color: #0D3026;
    color: #6EE7B7;
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    model_data = joblib.load(MODEL_PATH)

    if isinstance(model_data, dict):

        model = model_data["model"]

        feature_names = model_data.get(
            "feature_names",
            [
                "Study_hours",
                "Attendance",
                "Previous_marks",
                "Assignment_scores"
            ]
        )

    else:

        model = model_data

        feature_names = [
            "Study_hours",
            "Attendance",
            "Previous_marks",
            "Assignment_scores"
        ]

    return model, feature_names


try:

    model, feature_names = load_model()

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# ==========================================
# 5. DATABASE INITIALIZATION
# ==========================================

def init_db():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS predictions (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            date_time TEXT,

            study_hours REAL,

            attendance REAL,

            previous_marks REAL,

            assignment_scores REAL,

            predicted_marks REAL

        )
    """)

    conn.commit()

    conn.close()


init_db()


# ==========================================
# 6. SAVE PREDICTION FUNCTION
# ==========================================

def save_prediction(
    study_hours,
    attendance,
    previous_marks,
    assignment_scores,
    prediction
):

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO predictions (

            date_time,
            study_hours,
            attendance,
            previous_marks,
            assignment_scores,
            predicted_marks

        )

        VALUES (?, ?, ?, ?, ?, ?)

    """, (

        datetime.now().strftime("%d-%m-%Y %H:%M:%S"),

        study_hours,
        attendance,
        previous_marks,
        assignment_scores,
        float(prediction)

    ))

    conn.commit()

    conn.close()


# ==========================================
# 7. GET PREDICTION HISTORY
# ==========================================

def get_prediction_history():

    conn = sqlite3.connect(DB_NAME)

    history_df = pd.read_sql_query("""

        SELECT

            id AS 'ID',

            date_time AS 'Date & Time',

            study_hours AS 'Study Hours',

            attendance AS 'Attendance',

            previous_marks AS 'Previous Marks',

            assignment_scores AS 'Assignment Scores',

            predicted_marks AS 'Predicted Marks'

        FROM predictions

        ORDER BY id DESC

    """, conn)

    conn.close()

    return history_df


# ==========================================
# 8. PDF REPORT GENERATOR
# ==========================================

def generate_pdf_report(inputs, prediction):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()

    elements = []

    # TITLE

    elements.append(
        Paragraph(
            "STUDENT PERFORMANCE REPORT",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 12))

    elements.append(
        Paragraph(
            "AI-Based Student Academic Performance "
            "Prediction System",
            styles["Heading2"]
        )
    )

    elements.append(Spacer(1, 15))

    # DATE

    elements.append(
        Paragraph(
            "Report Generated: "
            + datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 25))

    # ACADEMIC DETAILS

    elements.append(
        Paragraph(
            "Academic Information",
            styles["Heading2"]
        )
    )

    table_data = [

        ["Academic Indicator", "Value"],

        ["Study Hours Per Day",
         f"{inputs['Study_hours']} hours"],

        ["Attendance",
         f"{inputs['Attendance']}%"],

        ["Previous Marks",
         f"{inputs['Previous_marks']} / 100"],

        ["Assignment Scores",
         f"{inputs['Assignment_scores']} / 100"]

    ]

    academic_table = Table(
        table_data,
        colWidths=[250, 200]
    )

    academic_table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#1E3A8A")),

        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.white),

        ("BACKGROUND", (0, 1), (-1, -1),
         colors.HexColor("#EFF6FF")),

        ("GRID", (0, 0), (-1, -1),
         0.5, colors.grey),

        ("PADDING", (0, 0), (-1, -1), 10),

        ("FONTNAME", (0, 0), (-1, 0),
         "Helvetica-Bold")

    ]))

    elements.append(academic_table)

    elements.append(Spacer(1, 25))

    # PREDICTION RESULT

    elements.append(
        Paragraph(
            "Prediction Results",
            styles["Heading2"]
        )
    )

    result_data = [

        ["Predicted Final Marks"],

        [f"{prediction:.2f} / 100"]

    ]

    result_table = Table(
        result_data,
        colWidths=[450]
    )

    result_table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#1E3A8A")),

        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.white),

        ("BACKGROUND", (0, 1), (-1, 1),
         colors.HexColor("#DBEAFE")),

        ("TEXTCOLOR", (0, 1), (-1, 1),
         colors.HexColor("#1D4ED8")),

        ("ALIGN", (0, 0), (-1, -1), "CENTER"),

        ("FONTSIZE", (0, 1), (-1, 1), 22),

        ("PADDING", (0, 0), (-1, -1), 15)

    ]))

    elements.append(result_table)

    elements.append(Spacer(1, 25))

    # PERFORMANCE CHART

    elements.append(
        Paragraph(
            "Academic Performance Visualization",
            styles["Heading2"]
        )
    )

    drawing = Drawing(450, 170)

    chart = HorizontalBarChart()

    chart.x = 120
    chart.y = 20
    chart.width = 300
    chart.height = 120

    chart.data = [[

        inputs["Attendance"],

        inputs["Previous_marks"],

        inputs["Assignment_scores"],

        prediction

    ]]

    chart.categoryAxis.categoryNames = [

        "Attendance",

        "Previous Marks",

        "Assignment Scores",

        "Predicted Marks"

    ]

    chart.categoryAxis.labels.fontSize = 8

    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 100
    chart.valueAxis.valueStep = 20

    chart.bars[0].fillColor = colors.HexColor("#3B82F6")

    chart.barLabels.fontSize = 8
    chart.barLabels.nudge = 5
    chart.barLabelFormat = "%.1f"

    drawing.add(chart)

    elements.append(drawing)

    elements.append(Spacer(1, 20))

    # DISCLAIMER

    elements.append(
        Paragraph(
            "This prediction is an estimate generated using "
            "a trained Ridge Regression model. Actual academic "
            "results may vary.",
            styles["Italic"]
        )
    )

    # BUILD PDF

    doc.build(elements)

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================
# 9. DASHBOARD HEADER
# ==========================================

st.markdown(
    '<div class="main-title">'
    'Student Performance Dashboard'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Based Student Academic Performance '
    'Prediction System'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 10. SIDEBAR INPUTS
# ==========================================

st.sidebar.title("🎓 Student AI")

st.sidebar.write("Student Information")

st.sidebar.divider()

with st.sidebar.form("student_form"):

    st.subheader("Academic Details")

    study_hours = st.number_input(
        "Study Hours Per Day",
        min_value=0.0,
        max_value=24.0,
        value=2.0,
        step=0.5
    )

    attendance = st.number_input(
        "Attendance (%)",
        min_value=0.0,
        max_value=100.0,
        value=75.0
    )

    previous_marks = st.number_input(
        "Previous Marks",
        min_value=0.0,
        max_value=100.0,
        value=60.0
    )

    assignment_scores = st.number_input(
        "Assignment Scores",
        min_value=0.0,
        max_value=100.0,
        value=70.0
    )

    predict_button = st.form_submit_button(
        "🚀 Predict Final Marks",
        use_container_width=True
    )


# ==========================================
# 11. MODEL METRICS
# ==========================================

st.header("📊 Academic Performance Analysis")

st.write(
    "Enter the student's academic information "
    "in the sidebar to predict their expected final marks."
)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Model", "Ridge")

col2.metric("Features", str(len(feature_names)))

col3.metric("Best Alpha", "1.0")

col4.metric("Test R²", "65.17%")


# ==========================================
# 12. SESSION STATE
# ==========================================

if "latest_prediction" not in st.session_state:

    st.session_state.latest_prediction = None

if "latest_inputs" not in st.session_state:

    st.session_state.latest_inputs = None


# ==========================================
# 13. PREDICTION PROCESS
# ==========================================

if predict_button:

    try:

        input_values = {

            "Study_hours": study_hours,

            "Attendance": attendance,

            "Previous_marks": previous_marks,

            "Assignment_scores": assignment_scores

        }

        input_data = pd.DataFrame(

            [[input_values[name] for name in feature_names]],

            columns=feature_names

        )

        prediction = model.predict(input_data)[0]

        prediction = max(
            0.0,
            min(100.0, float(prediction))
        )

        # SAVE TO DATABASE

        save_prediction(

            study_hours,

            attendance,

            previous_marks,

            assignment_scores,

            prediction

        )

        # SAVE LATEST RESULT

        st.session_state.latest_prediction = prediction

        st.session_state.latest_inputs = input_values

        st.success(
            "Prediction generated and saved successfully!"
        )

    except Exception as e:

        st.error(f"Prediction failed: {e}")


# ==========================================
# 14. DISPLAY PREDICTION
# ==========================================

if st.session_state.latest_prediction is not None:

    prediction = st.session_state.latest_prediction

    inputs = st.session_state.latest_inputs

    st.divider()

    st.header("🎯 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Predicted Final Marks",
            f"{prediction:.2f} / 100"
        )

        st.progress(
            int(max(0, min(100, prediction)))
        )

    with col2:

        st.subheader("📌 Student Input Summary")

        st.write(
            f"📚 Study Hours: {inputs['Study_hours']}"
        )

        st.write(
            f"📅 Attendance: {inputs['Attendance']}%"
        )

        st.write(
            f"📝 Previous Marks: {inputs['Previous_marks']}"
        )

        st.write(
            f"📖 Assignment Scores: "
            f"{inputs['Assignment_scores']}"
        )


    # ======================================
    # 15. PERFORMANCE ANALYTICS
    # ======================================

    st.divider()

    st.header("📊 Student Performance Analytics")

    chart_data = pd.DataFrame({

        "Category": [

            "Attendance",

            "Previous Marks",

            "Assignment Scores",

            "Predicted Marks"

        ],

        "Score": [

            inputs["Attendance"],

            inputs["Previous_marks"],

            inputs["Assignment_scores"],

            prediction

        ]

    })

    fig = px.bar(

        chart_data,

        x="Score",

        y="Category",

        orientation="h",

        text="Score",

        color_discrete_sequence=["#3B82F6"],

        template="plotly_dark",

        title="Academic Performance Overview"

    )

    fig.update_traces(

        texttemplate="%{text:.1f}",

        textposition="outside"

    )

    fig.update_layout(

        xaxis_title="Marks / Percentage",

        yaxis_title="",

        xaxis_range=[0, 110],

        showlegend=False,

        height=400

    )

    st.plotly_chart(

        fig,

        use_container_width=True

    )

    st.metric(
        "Daily Study Hours",
        f"{inputs['Study_hours']} hours"
    )


    # ======================================
    # 16. PDF REPORT DOWNLOAD
    # ======================================

    st.divider()

    st.subheader("📄 Download Student Report")

    pdf_file = generate_pdf_report(
        inputs,
        prediction
    )

    st.download_button(

        label="📥 Download PDF Report",

        data=pdf_file,

        file_name="Student_Performance_Report.pdf",

        mime="application/pdf",

        use_container_width=True

    )


# ==========================================
# 17. PREDICTION HISTORY
# ==========================================

st.divider()

st.header("📜 Prediction History")

history_df = get_prediction_history()

if not history_df.empty:

    st.dataframe(

        history_df,

        use_container_width=True,

        hide_index=True

    )

    csv_data = history_df.to_csv(index=False)

    st.download_button(

        label="📥 Download Prediction History",

        data=csv_data,

        file_name="student_prediction_history.csv",

        mime="text/csv"

    )

    st.caption(
        f"Total predictions recorded: {len(history_df)}"
    )

else:

    st.info(
        "No prediction history available yet."
    )


# ==========================================
# 18. FOOTER
# ==========================================

st.divider()

st.caption(
    "AI-Based Student Performance Predictor | "
    "Python • Pandas • Scikit-learn • Streamlit • "
    "Plotly • SQLite • ReportLab"
)
