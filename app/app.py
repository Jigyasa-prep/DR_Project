import streamlit as st
import sys
import os
import tempfile

from PIL import Image

# Add project src folder to Python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")

sys.path.append(SRC_DIR)

from gradcam import create_gradcam

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="centered"
)

st.title("Diabetic Retinopathy Detection")
st.write("AI-based retinal image analysis using MobileViT and Grad-CAM.")

st.info(
    "Educational and research prototype only. "
    "This application is not intended for medical diagnosis."
)

st.subheader("Upload Retinal Image")

uploaded_file = st.file_uploader(
    "Choose a retinal image",
    type=["jpg", "jpeg", "png"]
)

class_names = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Retinal Image",
        width=400
    )

    if st.button("Analyze Retinal Image"):

        model_path = os.path.join(
            BASE_DIR,
            "models",
            "best_model.pth"
        )

        if not os.path.exists(model_path):
            st.error("Model checkpoint not found!")
            st.stop()

        with tempfile.NamedTemporaryFile(
            suffix=".png",
            delete=False
        ) as temp_file:

            image_path = temp_file.name
            image.save(image_path)

        try:

            with st.spinner("Analyzing retinal image..."):

                predicted_class, probabilities, overlay = create_gradcam(
                    image_path,
                    model_path
                )

            st.success("Analysis completed!")

            st.subheader("Prediction")

            st.write(
                "Predicted DR Grade:",
                class_names[predicted_class]
            )

            st.subheader("Class Probabilities")

            for i, probability in enumerate(probabilities):

                st.write(
                    f"{class_names[i]}: {probability * 100:.2f}%"
                )

                st.progress(float(probability))

            st.subheader("Grad-CAM Visualization")

            st.image(
                overlay,
                caption="Grad-CAM Heatmap Overlay",
                width=400
            )

            st.caption(
                "The heatmap highlights image regions that influenced "
                "the model's prediction. It does not establish medical "
                "diagnostic accuracy or lesion localization."
            )

        except Exception as error:

            st.error(f"Analysis failed: {error}")

        finally:

            if os.path.exists(image_path):
                os.remove(image_path)