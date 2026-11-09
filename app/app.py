

import streamlit as st
import sys
import json
import uuid
import io
from xml.sax.saxutils import escape
from pathlib import Path
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

sys.path.insert(0, str(SRC_DIR))

from gradcam import create_gradcam

from database import (
    initialize_database,
    add_patient,
    get_all_patients,
    get_connection,
    register_doctor,
    login_doctor
)

# PDF imports
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as PDFImage
)

# --------------------------------------------------
# DIRECTORIES
# --------------------------------------------------

IMAGE_DIR = BASE_DIR / "data" / "patient_images"
GRADCAM_DIR = BASE_DIR / "results" / "patient_gradcam"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)
GRADCAM_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# DATABASE INITIALIZATION
# --------------------------------------------------

initialize_database()

# --------------------------------------------------
# STREAMLIT CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RetinaAI - Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide"
)

CLASS_NAMES = [
    "No DR",
    "Mild NPDR",
    "Moderate NPDR",
    "Severe NPDR",
    "Proliferative DR (PDR)"
]

MODEL_PATH = BASE_DIR / "models" / "best_model_finetuned.pth"

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "doctor" not in st.session_state:
    st.session_state.doctor = None


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_patient_details(patient_id):

    patients = get_all_patients()

    for patient in patients:
        if patient[0] == patient_id:
            return patient

    return None


def get_patient_history(patient_id):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT
            examination_id,
            eye_side,
            predicted_grade,
            probabilities,
            examined_at,
            image_path,
            gradcam_path
        FROM examinations
        WHERE patient_id = ?
        ORDER BY examined_at DESC
    """, (patient_id,))

    records = cursor.fetchall()
    conn.close()

    return records


def save_examination(
    patient_id,
    eye_side,
    predicted_grade,
    probabilities,
    image_path,
    gradcam_path
):

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO examinations (
            patient_id,
            predicted_grade,
            probabilities,
            eye_side,
            image_path,
            gradcam_path
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        patient_id,
        predicted_grade,
        json.dumps([
            float(p) for p in probabilities
        ]),
        eye_side,
        str(image_path.relative_to(BASE_DIR)),
        str(gradcam_path.relative_to(BASE_DIR))
    ))

    examination_id = cursor.lastrowid

    conn.commit()
    conn.close()

    return examination_id


def display_probabilities(probabilities):

    st.subheader("Class Probabilities")

    for index, probability in enumerate(probabilities):

        st.write(
            f"{CLASS_NAMES[index]}: "
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))


# --------------------------------------------------
# PDF REPORT GENERATION
# --------------------------------------------------

def generate_examination_pdf(patient, record):

    (
        examination_id,
        eye_side,
        predicted_grade,
        probabilities_json,
        examined_at,
        image_path,
        gradcam_path
    ) = record

    probabilities = json.loads(probabilities_json)

    if not isinstance(probabilities, list) or len(probabilities) != 5:
        raise ValueError("Invalid examination probability data.")

    buffer = io.BytesIO()

    pdf = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        alignment=TA_CENTER,
        textColor=colors.HexColor("#17365D"),
        spaceAfter=15
    )

    story = []

    story.append(
        Paragraph(
            "RetinaAI - Examination Report",
            title_style
        )
    )

    story.append(Spacer(1, 12))

    # Patient information
    story.append(
        Paragraph(
            "Patient Information",
            styles["Heading2"]
        )
    )

    patient_data = [
        ["Patient ID", str(patient[0])],
        ["Patient Name", escape(str(patient[1]))],
        ["Age", str(patient[2])],
        ["Gender", escape(str(patient[3]))],
        [
            "Contact",
            escape(str(patient[4] or "Not provided"))
        ],
        [
            "Diabetes History",
            escape(str(patient[5] or "Not specified"))
        ]
    ]

    patient_table = Table(
        patient_data,
        colWidths=[150, 330]
    )

    patient_table.setStyle(TableStyle([
        (
            "BACKGROUND",
            (0, 0),
            (0, -1),
            colors.HexColor("#EAF0F6")
        ),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(patient_table)
    story.append(Spacer(1, 18))

    # Examination details
    story.append(
        Paragraph(
            "Examination Details",
            styles["Heading2"]
        )
    )

    exam_data = [
        ["Examination ID", str(examination_id)],
        ["Eye Examined", escape(str(eye_side))],
        ["Examination Date", escape(str(examined_at))],
        ["Predicted DR Grade", escape(str(predicted_grade))]
    ]

    exam_table = Table(
        exam_data,
        colWidths=[150, 330]
    )

    exam_table.setStyle(TableStyle([
        (
            "BACKGROUND",
            (0, 0),
            (0, -1),
            colors.HexColor("#EAF0F6")
        ),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(exam_table)
    story.append(Spacer(1, 18))

    # Probability distribution
    story.append(
        Paragraph(
            "Class Probability Distribution",
            styles["Heading2"]
        )
    )

    probability_data = [
        ["DR Grade", "Probability"]
    ]

    for index, probability in enumerate(probabilities):

        probability_data.append([
            CLASS_NAMES[index],
            f"{float(probability) * 100:.2f}%"
        ])

    probability_table = Table(
        probability_data,
        colWidths=[330, 150]
    )

    probability_table.setStyle(TableStyle([
        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            colors.HexColor("#17365D")
        ),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 8)
    ]))

    story.append(probability_table)
    story.append(Spacer(1, 18))

    # Original and Grad-CAM images
    story.append(
        Paragraph(
            "Retinal Image and Grad-CAM",
            styles["Heading2"]
        )
    )

    def add_report_image(relative_path, caption):

        if not relative_path:
            story.append(
                Paragraph(
                    f"{caption}: Image path unavailable.",
                    styles["Normal"]
                )
            )
            return

        file_path = (
            BASE_DIR / relative_path
        ).resolve()

        if not file_path.is_relative_to(BASE_DIR.resolve()):
            story.append(
                Paragraph(
                    f"{caption}: Invalid image path.",
                    styles["Normal"]
                )
            )
            return

        if not file_path.exists():
            story.append(
                Paragraph(
                    f"{caption}: Image file not found.",
                    styles["Normal"]
                )
            )
            return

        try:

            with Image.open(file_path) as img:
                width, height = img.size

            max_width = 3.2 * inch
            max_height = 3.2 * inch

            scale = min(
                max_width / width,
                max_height / height
            )

            report_image = PDFImage(
                str(file_path),
                width=width * scale,
                height=height * scale
            )

            story.append(
                Paragraph(
                    f"<b>{escape(caption)}</b>",
                    styles["Normal"]
                )
            )

            story.append(Spacer(1, 5))
            story.append(report_image)
            story.append(Spacer(1, 12))

        except Exception:

            story.append(
                Paragraph(
                    f"{caption}: Could not load image.",
                    styles["Normal"]
                )
            )

    add_report_image(
        image_path,
        "Original Retinal Image"
    )

    add_report_image(
        gradcam_path,
        "Grad-CAM Visualization"
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "<b>Disclaimer:</b> This report is generated by an "
            "academic research prototype. AI predictions and "
            "Grad-CAM visualizations are experimental and are "
            "not a medical diagnosis. Please consult a qualified "
            "ophthalmologist for clinical assessment.",
            styles["Italic"]
        )
    )

    pdf.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ==================================================
# DOCTOR AUTHENTICATION
# ==================================================

if not st.session_state.logged_in:

    st.title("👁️ RetinaAI - Doctor Portal")

    st.write(
        "Medical Professional Authentication"
    )

    st.info(
        "Please login or register to access the application."
    )

    login_tab, register_tab = st.tabs([
        "Doctor Login",
        "Doctor Registration"
    ])

    # ----------------------------------------------
    # DOCTOR LOGIN
    # ----------------------------------------------

    with login_tab:

        st.subheader("Login to Your Account")

        with st.form("doctor_login_form"):

            email = st.text_input(
                "Email Address"
            )

            password = st.text_input(
                "Password",
                type="password"
            )

            login_submit = st.form_submit_button(
                "Login",
                type="primary"
            )

            if login_submit:

                if not email.strip() or not password:

                    st.error(
                        "Please enter email and password."
                    )

                else:

                    try:

                        doctor = login_doctor(
                            email,
                            password
                        )

                        if doctor is not None:

                            st.session_state.logged_in = True
                            st.session_state.doctor = doctor

                            st.success(
                                "Login successful!"
                            )

                            st.rerun()

                        else:

                            st.error(
                                "Invalid email or password."
                            )

                    except Exception as error:

                        st.error(
                            f"Login failed: {error}"
                        )

    # ----------------------------------------------
    # DOCTOR REGISTRATION
    # ----------------------------------------------

    with register_tab:

        st.subheader("Create Doctor Account")

        with st.form("doctor_registration_form"):

            doctor_name = st.text_input(
                "Full Name"
            )

            doctor_email = st.text_input(
                "Email Address"
            )

            doctor_password = st.text_input(
                "Create Password",
                type="password"
            )

            confirm_password = st.text_input(
                "Confirm Password",
                type="password"
            )

            register_submit = st.form_submit_button(
                "Register",
                type="primary"
            )

            if register_submit:

                if (
                    not doctor_name.strip()
                    or not doctor_email.strip()
                    or not doctor_password
                ):

                    st.error(
                        "Please fill all required fields."
                    )

                elif doctor_password != confirm_password:

                    st.error(
                        "Passwords do not match."
                    )

                else:

                    try:

                        success, message = register_doctor(
                            doctor_name,
                            doctor_email,
                            doctor_password
                        )

                        if success:

                            st.success(message)

                            st.info(
                                "Registration completed. "
                                "Please login using your account."
                            )

                        else:

                            st.error(message)

                    except Exception as error:

                        st.error(
                            f"Registration failed: {error}"
                        )

    st.stop()


# ==================================================
# AUTHENTICATED APPLICATION
# ==================================================

st.title(
    "👁️ RetinaAI - Diabetic Retinopathy Detection"
)

st.write(
    "AI-based retinal image analysis using "
    "MobileViT-S and Grad-CAM."
)

st.info(
    "Educational and research prototype only. "
    "This application is not intended for medical diagnosis."
)

# Sidebar doctor information and logout
with st.sidebar:

    st.success(
        f"Logged in: {st.session_state.doctor['name']}"
    )

    st.caption(
        f"Role: {st.session_state.doctor['role']}"
    )

    st.divider()

    if st.button(
        "Logout",
        use_container_width=True
    ):

        st.session_state.logged_in = False
        st.session_state.doctor = None

        st.rerun()


# ==================================================
# NAVIGATION
# ==================================================

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Patient Registration",
        "Eye Examination",
        "Patient History"
    ]
)


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("Dashboard")

    patients = get_all_patients()

    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute(
        "SELECT COUNT(*) FROM examinations"
    )

    examination_count = cursor.fetchone()[0]

    conn.close()

    col1, col2 = st.columns(2)

    col1.metric(
        "Registered Patients",
        len(patients)
    )

    col2.metric(
        "Total Examinations",
        examination_count
    )

    st.subheader("About the System")

    st.write("""
    This system uses a MobileViT-S deep learning model
    to classify retinal images into five diabetic
    retinopathy severity grades.

    Grad-CAM provides a visualization of image regions
    that influenced the model prediction.
    """)

    st.caption(
        "Model predictions and heatmaps are experimental "
        "and must not be used as a substitute for "
        "professional ophthalmic assessment."
    )


# ==================================================
# PATIENT REGISTRATION
# ==================================================

elif page == "Patient Registration":

    st.header("Patient Registration")

    st.write(
        "Enter patient information below."
    )

    with st.form("patient_registration_form"):

        name = st.text_input(
            "Patient Name"
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=25
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Other"]
        )

        contact = st.text_input(
            "Contact Number"
        )

        diabetes_history = st.selectbox(
            "Diabetes History",
            ["Yes", "No", "Not specified"]
        )

        submitted = st.form_submit_button(
            "Register Patient"
        )

        if submitted:

            if not name.strip():

                st.error(
                    "Please enter the patient name."
                )

            else:

                try:

                    patient_id = add_patient(
                        name.strip(),
                        int(age),
                        gender,
                        contact.strip(),
                        diabetes_history
                    )

                    st.success(
                        f"Patient registered successfully! "
                        f"Patient ID: {patient_id}"
                    )

                except Exception as error:

                    st.error(
                        f"Registration failed: {error}"
                    )


# ==================================================
# EYE EXAMINATION
# ==================================================

elif page == "Eye Examination":

    st.header("Retinal Eye Examination")

    patients = get_all_patients()

    if not patients:

        st.warning(
            "No patients registered. "
            "Please register a patient first."
        )

        st.stop()

    patient_options = {
        patient[0]: patient
        for patient in patients
    }

    selected_patient_id = st.selectbox(
        "Select Patient",
        list(patient_options.keys()),
        format_func=lambda pid: (
            f"ID: {pid} | {patient_options[pid][1]}"
        )
    )

    patient = patient_options[selected_patient_id]

    st.write(
        f"**Patient:** {patient[1]}"
    )

    st.write(
        f"**Age:** {patient[2]}"
    )

    st.write(
        f"**Gender:** {patient[3]}"
    )

    st.divider()

    eye_side = st.radio(
        "Select Eye",
        ["Left Eye", "Right Eye"],
        horizontal=True
    )

    uploaded_file = st.file_uploader(
        f"Upload {eye_side} Retinal Image",
        type=["jpg", "jpeg", "png"],
        key=f"upload_{selected_patient_id}_{eye_side}"
    )

    if uploaded_file is not None:

        try:

            image = Image.open(uploaded_file).convert("RGB")

            st.image(
                image,
                caption=f"Uploaded {eye_side} Image",
                width=400
            )

            if st.button(
                "Analyze Retinal Image",
                type="primary"
            ):

                if not MODEL_PATH.exists():

                    st.error(
                        "Model checkpoint not found!"
                    )

                    st.stop()

                unique_id = uuid.uuid4().hex[:10]

                eye_name = (
                    eye_side.lower().replace(" ", "_")
                )

                image_path = IMAGE_DIR / (
                    f"patient_{selected_patient_id}_"
                    f"{eye_name}_{unique_id}.png"
                )

                gradcam_path = GRADCAM_DIR / (
                    f"patient_{selected_patient_id}_"
                    f"{eye_name}_{unique_id}.png"
                )

                try:

                    image.save(image_path)

                    with st.spinner(
                        "Analyzing retinal image. Please wait..."
                    ):

                        (
                            predicted_class,
                            probabilities,
                            overlay
                        ) = create_gradcam(
                            str(image_path),
                            str(MODEL_PATH)
                        )

                    Image.fromarray(
                        overlay.astype("uint8")
                    ).save(gradcam_path)

                    predicted_grade = CLASS_NAMES[
                        predicted_class
                    ]

                    examination_id = save_examination(
                        selected_patient_id,
                        eye_side,
                        predicted_grade,
                        probabilities,
                        image_path,
                        gradcam_path
                    )

                    st.success(
                        "Examination completed and saved!"
                    )

                    st.subheader(
                        "Prediction Result"
                    )

                    st.write(
                        f"**Patient ID:** {selected_patient_id}"
                    )

                    st.write(
                        f"**Eye:** {eye_side}"
                    )

                    st.write(
                        f"**Predicted DR Grade:** {predicted_grade}"
                    )

                    st.write(
                        f"**Examination ID:** {examination_id}"
                    )

                    display_probabilities(
                        probabilities
                    )

                    st.subheader(
                        "Grad-CAM Visualization"
                    )

                    st.image(
                        overlay,
                        caption=f"{eye_side} Grad-CAM Heatmap",
                        width=450
                    )

                    st.caption(
                        "The heatmap highlights regions that influenced "
                        "the model prediction. It is not lesion segmentation "
                        "or proof of disease."
                    )

                except Exception as error:

                    st.error(
                        f"Analysis failed: {error}"
                    )

                    if image_path.exists():
                        image_path.unlink(missing_ok=True)

                    if gradcam_path.exists():
                        gradcam_path.unlink(missing_ok=True)

        except (UnidentifiedImageError, OSError, ValueError):

            st.error(
                "Unable to read this image. Please upload a valid image."
            )


# ==================================================
# PATIENT HISTORY
# ==================================================

elif page == "Patient History":

    st.header(
        "Patient Examination History"
    )

    patients = get_all_patients()

    if not patients:

        st.warning(
            "No registered patients found."
        )

        st.stop()

    patient_options = {
        patient[0]: patient
        for patient in patients
    }

    selected_patient_id = st.selectbox(
        "Select Patient",
        list(patient_options.keys()),
        format_func=lambda pid: (
            f"ID: {pid} | {patient_options[pid][1]}"
        ),
        key="history_patient"
    )

    patient = patient_options[selected_patient_id]

    st.subheader(
        "Patient Information"
    )

    col1, col2 = st.columns(2)

    col1.write(
        f"**Name:** {patient[1]}"
    )

    col1.write(
        f"**Age:** {patient[2]}"
    )

    col2.write(
        f"**Gender:** {patient[3]}"
    )

    col2.write(
        f"**Contact:** {patient[4]}"
    )

    st.write(
        f"**Diabetes History:** {patient[5]}"
    )

    st.divider()

    records = get_patient_history(
        selected_patient_id
    )

    st.subheader(
        "Previous Examinations"
    )

    if not records:

        st.info(
            "No examinations recorded for this patient yet."
        )

    else:

        st.write(
            f"Total examinations: {len(records)}"
        )

        for record in records:

            (
                examination_id,
                eye_side,
                predicted_grade,
                probabilities_json,
                examined_at,
                image_path,
                gradcam_path
            ) = record

            with st.expander(
                f"Examination #{examination_id} | "
                f"{eye_side} | {predicted_grade} | {examined_at}"
            ):

                st.write(
                    f"**Eye:** {eye_side}"
                )

                st.write(
                    f"**Predicted Grade:** {predicted_grade}"
                )

                st.write(
                    f"**Date:** {examined_at}"
                )

                try:

                    probabilities = json.loads(
                        probabilities_json
                    )

                    display_probabilities(
                        probabilities
                    )

                except (ValueError, TypeError, IndexError):

                    st.warning(
                        "Probability data could not be read."
                    )

                original_path = (
                    BASE_DIR / image_path
                )

                heatmap_path = (
                    BASE_DIR / gradcam_path
                )

                col1, col2 = st.columns(2)

                if original_path.exists():

                    col1.image(
                        str(original_path),
                        caption="Original Retinal Image",
                        width="stretch"
                    )

                if heatmap_path.exists():

                    col2.image(
                        str(heatmap_path),
                        caption="Grad-CAM Visualization",
                        width="stretch"
                    )

                st.divider()

                # PDF DOWNLOAD

                try:

                    pdf_bytes = generate_examination_pdf(
                        patient,
                        record
                    )

                    safe_name = "".join(
                        char if char.isalnum() else "_"
                        for char in str(patient[1])
                    )

                    st.download_button(
                        label="📄 Download PDF Report",
                        data=pdf_bytes,
                        file_name=(
                            f"RetinaAI_Report_{safe_name}_"
                            f"Exam_{examination_id}.pdf"
                        ),
                        mime="application/pdf",
                        key=f"download_pdf_{examination_id}"
                    )

                except Exception as error:

                    st.error(
                        f"PDF generation failed: {error}"
                    )
