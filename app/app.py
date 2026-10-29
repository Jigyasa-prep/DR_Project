
import streamlit as st

st.set_page_config(
    page_title="DR Detection",
    page_icon="👁️",
    layout="centered"
)

st.title("Diabetic Retinopathy Detection")
st.write("Welcome! This is our first project website.")

st.subheader("Upload Retinal Image")

uploaded_file = st.file_uploader(
    "Choose a retinal image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    st.image(
        uploaded_file,
        caption="Uploaded Retinal Image",
        use_container_width=True
    )
    st.success("Image uploaded successfully!")
