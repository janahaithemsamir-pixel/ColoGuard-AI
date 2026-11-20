import json
import tempfile
from pathlib import Path

import streamlit as st

from src.agent.screening_agent import ScreeningAgent


st.set_page_config(
    page_title="ColoVision AI",
    page_icon="🩺",
    layout="wide"
)


@st.cache_resource
def get_agent():
    return ScreeningAgent()


st.title("🩺 ColoVision AI")
st.subheader("AI-Powered Colorectal Screening Support")

st.markdown(
    """
    ColoVision AI combines two deep-learning models with an
    AI agent to analyze selected colorectal medical images.

    Upload an image, select its image type, and request an analysis.
    """
)

st.info(
    "Research and educational prototype only. "
    "This application is not a medical diagnostic device. "
    "All predictions require review by a qualified professional."
)

st.divider()

st.header("1. Select Image Type")

image_type = st.selectbox(
    "Which type of image are you uploading?",
    options=["Colon Tissue (Histopathology)", "Colonoscopy (Endoscopy)"]
)

if image_type == "Colon Tissue (Histopathology)":
    selected_type = "colon"
    model_description = "ColonCare: Benign vs Adenocarcinoma"
else:
    selected_type = "endoscopy"
    model_description = "EndoGuard: Normal vs Polyp"

st.caption(f"Selected model: {model_description}")

st.header("2. Upload Medical Image")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.image(
            uploaded_file,
            caption="Uploaded Image",
            use_container_width=True
        )

    with col2:
        st.write("**File name:**", uploaded_file.name)
        st.write("**File size:**", f"{uploaded_file.size / 1024:.2f} KB")
        st.write("**Image type:**", selected_type)
        st.write("**Model:**", model_description)

    st.divider()

    if st.button("Analyze Image", type="primary", use_container_width=True):

        try:
            with st.spinner("AI Agent is analyzing the image..."):

                agent = get_agent()

                with tempfile.TemporaryDirectory() as temp_dir:

                    image_path = Path(temp_dir) / uploaded_file.name
                    image_path.write_bytes(uploaded_file.getvalue())

                    report = agent.analyze_image(
                        image_path,
                        selected_type
                    )

                    report["image_name"] = uploaded_file.name

            st.success("Analysis completed.")

            st.header("3. Screening Results")

            result_col, confidence_col = st.columns(2)

            with result_col:
                st.metric(
                    "Model Prediction",
                    report["prediction"].replace("_", " ").title()
                )

            with confidence_col:
                st.metric(
                    "Model Confidence",
                    f'{report["confidence_percent"]:.2f}%'
                )

            st.subheader("Class Probabilities")

            for class_name, probability in report[
                "class_probabilities_percent"
            ].items():

                st.write(f"**{class_name.replace('_', ' ').title()}**")
                st.progress(probability / 100)
                st.caption(f"{probability:.2f}%")

            st.divider()

            st.header("4. AI Agent Decision")

            st.write(
                "**Decision:**",
                report["agent_decision"].replace("_", " ").title()
            )

            if report["confidence_status"] == "low_confidence":
                st.warning(report["review_message"])
            else:
                st.info(report["review_message"])

            st.error(
                "Human review is mandatory. "
                "A high model confidence does not establish a medical diagnosis."
            )

            st.subheader("Screening Report")

            st.json(report)

            report_json = json.dumps(
                report,
                indent=4,
                ensure_ascii=False
            )

            st.download_button(
                label="Download Screening Report (JSON)",
                data=report_json,
                file_name="colovision_screening_report.json",
                mime="application/json",
                use_container_width=True
            )

        except Exception as error:
            st.error(f"Analysis failed: {error}")

else:
    st.info("Upload an image to begin the analysis.")

st.divider()

st.caption(
    "ColoVision AI | Educational Research Prototype | "
    "Not intended for clinical diagnosis"
)
