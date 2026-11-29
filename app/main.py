
import json
import tempfile
from pathlib import Path

import streamlit as st

from src.agent.screening_agent import ScreeningAgent


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="ColoVision AI",
    page_icon="🩺",
    layout="wide"
)


# ============================================================
# AI Agent
# ============================================================

@st.cache_resource
def get_agent():
    return ScreeningAgent()


# ============================================================
# Application Header
# ============================================================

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


# ============================================================
# 1. Select Image Type
# ============================================================

st.header("1. Select Image Type")

image_type = st.selectbox(
    "Which type of image are you uploading?",
    options=[
        "Colon Tissue (Histopathology)",
        "Colonoscopy (Endoscopy)"
    ]
)

if image_type == "Colon Tissue (Histopathology)":
    selected_type = "colon"
    model_description = "ColonCare: Benign vs Adenocarcinoma"
else:
    selected_type = "endoscopy"
    model_description = "EndoGuard: Normal vs Polyp"

st.caption(f"Selected model: {model_description}")


# ============================================================
# 2. Upload Medical Image
# ============================================================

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
        st.write(
            "**File size:**",
            f"{uploaded_file.size / 1024:.2f} KB"
        )
        st.write("**Image type:**", selected_type)
        st.write("**Model:**", model_description)

    st.divider()

    # ========================================================
    # Analyze Image
    # ========================================================

    if st.button(
        "Analyze Image",
        type="primary",
        use_container_width=True
    ):

        try:
            with st.spinner("AI Agent is analyzing the image..."):

                agent = get_agent()

                with tempfile.TemporaryDirectory() as temp_dir:

                    image_path = Path(temp_dir) / uploaded_file.name

                    image_path.write_bytes(
                        uploaded_file.getvalue()
                    )

                    report = agent.analyze_image(
                        image_path,
                        selected_type
                    )

                    report["image_name"] = uploaded_file.name

            st.success("Analysis completed.")

            # =================================================
            # 3. Screening Results
            # =================================================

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

                st.write(
                    f"**{class_name.replace('_', ' ').title()}**"
                )

                st.progress(probability / 100)

                st.caption(f"{probability:.2f}%")

            st.divider()

            # =================================================
            # 4. AI Agent Decision
            # =================================================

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
                "Model confidence does not establish a medical diagnosis."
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


# ============================================================
# 5. Experimental Model Comparison
# ============================================================

st.divider()

st.header("5. Experimental Model Comparison")

st.markdown(
    """
    This section compares three approaches:

    - **ResNet18:** Deep Learning.
    - **HOG + Linear SVM:** Traditional Machine Learning.
    - **HOG + Decision Tree:** Traditional Machine Learning.

    All approaches were evaluated using their corresponding
    test datasets.

    The two HOG-based approaches are experimental comparison
    baselines only. They do not influence the AI Agent's
    screening decisions.
    """
)


# ============================================================
# Load Experimental Model Evaluation Reports
# ============================================================

def load_model_results(file_path):
    """Load saved experimental model evaluation results."""

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


try:

    # Load HOG + SVM results
    colon_svm = load_model_results(
        Path("outputs/reports/colon_hog_svm_test_results.json")
    )

    endoscopy_svm = load_model_results(
        Path("outputs/reports/endoscopy_hog_svm_test_results.json")
    )

    # Load HOG + Decision Tree results
    colon_tree = load_model_results(
        Path("outputs/reports/colon_hog_decision_tree_test_results.json")
    )

    endoscopy_tree = load_model_results(
        Path("outputs/reports/endoscopy_hog_decision_tree_test_results.json")
    )

    # Extract test metrics
    colon_svm_metrics = colon_svm["test_metrics"]
    endoscopy_svm_metrics = endoscopy_svm["test_metrics"]

    colon_tree_metrics = colon_tree["test_metrics"]
    endoscopy_tree_metrics = endoscopy_tree["test_metrics"]

    # ResNet18 independent test accuracy
    colon_resnet_accuracy = 98.44
    endoscopy_resnet_accuracy = 97.33

    # ========================================================
    # 5.1 Accuracy Comparison
    # ========================================================

    st.subheader("5.1 Accuracy Comparison")

    comparison_data = [
        {
            "Dataset": "ColonCare",
            "ResNet18": f"{colon_resnet_accuracy:.2f}%",
            "HOG + SVM": (
                f'{colon_svm_metrics["accuracy"] * 100:.2f}%'
            ),
            "HOG + Decision Tree": (
                f'{colon_tree_metrics["accuracy"] * 100:.2f}%'
            ),
            "Test Images": colon_svm["test_images"]
        },
        {
            "Dataset": "EndoGuard",
            "ResNet18": f"{endoscopy_resnet_accuracy:.2f}%",
            "HOG + SVM": (
                f'{endoscopy_svm_metrics["accuracy"] * 100:.2f}%'
            ),
            "HOG + Decision Tree": (
                f'{endoscopy_tree_metrics["accuracy"] * 100:.2f}%'
            ),
            "Test Images": endoscopy_svm["test_images"]
        }
    ]

    st.table(comparison_data)

    # ========================================================
    # 5.2 Visual Accuracy Comparison
    # ========================================================

    st.subheader("5.2 Visual Accuracy Comparison")

    chart_data = {
        "Dataset": [
            "ColonCare",
            "ColonCare",
            "ColonCare",
            "EndoGuard",
            "EndoGuard",
            "EndoGuard"
        ],
        "Model": [
            "ResNet18",
            "HOG + SVM",
            "HOG + Decision Tree",
            "ResNet18",
            "HOG + SVM",
            "HOG + Decision Tree"
        ],
        "Accuracy": [
            colon_resnet_accuracy,
            colon_svm_metrics["accuracy"] * 100,
            colon_tree_metrics["accuracy"] * 100,
            endoscopy_resnet_accuracy,
            endoscopy_svm_metrics["accuracy"] * 100,
            endoscopy_tree_metrics["accuracy"] * 100
        ]
    }

    chart_spec = {
        "mark": {
            "type": "bar"
        },
        "encoding": {
            "x": {
                "field": "Dataset",
                "type": "nominal",
                "axis": {
                    "title": "Dataset"
                }
            },
            "xOffset": {
                "field": "Model"
            },
            "y": {
                "field": "Accuracy",
                "type": "quantitative",
                "scale": {
                    "domain": [0, 100]
                },
                "axis": {
                    "title": "Test Accuracy (%)",
                    "values": [0, 20, 40, 60, 80, 100]
                }
            },
            "color": {
                "field": "Model",
                "type": "nominal",
                "scale": {
                    "domain": [
                        "ResNet18",
                        "HOG + SVM",
                        "HOG + Decision Tree"
                    ]
                },
                "legend": {
                    "title": "Model"
                }
            },
            "tooltip": [
                {
                    "field": "Dataset",
                    "type": "nominal"
                },
                {
                    "field": "Model",
                    "type": "nominal"
                },
                {
                    "field": "Accuracy",
                    "type": "quantitative",
                    "format": ".2f"
                }
            ]
        }
    }

    st.vega_lite_chart(
        chart_data,
        spec=chart_spec,
        use_container_width=True
    )

    # ========================================================
    # 5.3 Confusion Matrices
    # ========================================================

    st.subheader("5.3 Confusion Matrices")

    st.markdown(
        """
        The following confusion matrices show the test predictions
        made by each experimental approach.

        Rows represent actual classes, while columns represent
        predicted classes.
        """
    )

    def display_confusion_matrix(
        title,
        matrix,
        class_names
    ):
        """Display a confusion matrix as a table."""

        st.markdown(f"**{title}**")

        st.table([
            {
                "Actual Class": class_names[0],
                f"Predicted {class_names[0]}": matrix[0][0],
                f"Predicted {class_names[1]}": matrix[0][1]
            },
            {
                "Actual Class": class_names[1],
                f"Predicted {class_names[0]}": matrix[1][0],
                f"Predicted {class_names[1]}": matrix[1][1]
            }
        ])

    # ColonCare confusion matrices
    st.markdown("### ColonCare")

    colon_cm_col1, colon_cm_col2, colon_cm_col3 = st.columns(3)

    with colon_cm_col1:

        display_confusion_matrix(
            "ResNet18",
            [[696, 0], [22, 696]],
            ["Benign", "Adenocarcinoma"]
        )

    with colon_cm_col2:

        display_confusion_matrix(
            "HOG + SVM",
            colon_svm_metrics["confusion_matrix"],
            ["Benign", "Adenocarcinoma"]
        )

    with colon_cm_col3:

        display_confusion_matrix(
            "HOG + Decision Tree",
            colon_tree_metrics["confusion_matrix"],
            ["Benign", "Adenocarcinoma"]
        )

    # EndoGuard confusion matrices
    st.markdown("### EndoGuard")

    endoscopy_cm_col1, endoscopy_cm_col2, endoscopy_cm_col3 = (
        st.columns(3)
    )

    with endoscopy_cm_col1:

        display_confusion_matrix(
            "ResNet18",
            [[145, 5], [7, 293]],
            ["Normal", "Polyp"]
        )

    with endoscopy_cm_col2:

        display_confusion_matrix(
            "HOG + SVM",
            endoscopy_svm_metrics["confusion_matrix"],
            ["Normal", "Polyp"]
        )

    with endoscopy_cm_col3:

        display_confusion_matrix(
            "HOG + Decision Tree",
            endoscopy_tree_metrics["confusion_matrix"],
            ["Normal", "Polyp"]
        )

    # ========================================================
    # 5.4 Experimental Results Interpretation
    # ========================================================

    st.subheader("5.4 Experimental Results Interpretation")

    st.markdown(
        """
        **ColonCare AI**

        - ResNet18 achieved the highest test accuracy at 98.44%.
        - HOG + Decision Tree achieved 56.72%.
        - HOG + SVM achieved 56.58%.
        - The difference between the two traditional approaches
          was very small.

        **EndoGuard AI**

        - ResNet18 achieved the highest test accuracy at 97.33%.
        - HOG + SVM achieved 87.11%.
        - HOG + Decision Tree achieved 80.89%.
        - HOG + SVM outperformed the Decision Tree baseline
          on this dataset.

        **Overall Interpretation**

        ResNet18 outperformed both traditional machine-learning
        baselines on both datasets.

        HOG extracts handcrafted image gradient and shape
        features. SVM and Decision Tree use these extracted
        features for classification.

        In contrast, ResNet18 learns image representations
        through deep neural network layers.

        These results demonstrate the advantage of the tested
        deep-learning approach under the current experimental
        settings and dataset splits.
        """
    )

    st.info(
        "HOG + SVM and HOG + Decision Tree are experimental "
        "comparison baselines only. They are not used to generate "
        "screening predictions or AI Agent decisions. "
        "ResNet18 remains the primary model used by the agent."
    )

except (FileNotFoundError, KeyError, ValueError, TypeError) as error:

    st.error(
        f"Unable to load the model comparison reports: {error}"
    )



# ============================================================
# 6. Model Training & Evaluation
# ============================================================

st.divider()

st.header("6. Model Training & Evaluation")

st.markdown(
    """
    This section presents the training behavior and evaluation
    performance of the ColonCare and EndoGuard ResNet18 models.

    It includes training and validation curves, five-fold
    cross-validation, and independent test-set evaluation.
    """
)


# ============================================================
# Load Evaluation Files
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_evaluation_json(relative_path):
    file_path = PROJECT_ROOT / relative_path

    if not file_path.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


try:

    colon_cv = load_evaluation_json(
        "outputs/cross_validation/colon_5fold_results.json"
    )

    endoscopy_cv = load_evaluation_json(
        "outputs/cross_validation/endoscopy_5fold_results.json"
    )

    colon_test = load_evaluation_json(
        "outputs/reports/colon_grouped_test_results.json"
    )

    endoscopy_test = load_evaluation_json(
        "outputs/reports/endoscopy_test_results.json"
    )

    # ========================================================
    # 6.1 Training and Validation Curves
    # ========================================================

    st.subheader("6.1 Training and Validation Curves")

    st.markdown(
        """
        The following graphs show how training loss, validation
        loss, training accuracy, and validation accuracy changed
        during model training.
        """
    )

    colon_curve_path = (
        PROJECT_ROOT
        / "outputs"
        / "training_curves"
        / "colon_training_curves.png"
    )

    endoscopy_curve_path = (
        PROJECT_ROOT
        / "outputs"
        / "training_curves"
        / "endoscopy_training_curves.png"
    )

    curve_col1, curve_col2 = st.columns(2)

    with curve_col1:

        st.markdown("**ColonCare AI**")

        if colon_curve_path.exists():
            st.image(
                str(colon_curve_path),
                use_container_width=True
            )
        else:
            st.warning("ColonCare training curve not found.")

    with curve_col2:

        st.markdown("**EndoGuard AI**")

        if endoscopy_curve_path.exists():
            st.image(
                str(endoscopy_curve_path),
                use_container_width=True
            )
        else:
            st.warning("EndoGuard training curve not found.")

    st.info(
        "Training accuracy and validation accuracy may differ "
        "because training images use data augmentation, while "
        "validation images are evaluated without augmentation. "
        "Validation fluctuations do not alone prove overfitting."
    )

    # ========================================================
    # 6.2 Five-Fold Cross-Validation
    # ========================================================

    st.divider()

    st.subheader("6.2 Five-Fold Cross-Validation")

    st.markdown(
        """
        Five-fold cross-validation evaluates each model across
        five different training and validation partitions.

        The independent test sets were excluded from this process.
        """
    )

    cv_colon, cv_endoscopy = st.columns(2)

    cv_datasets = [
        ("ColonCare AI", colon_cv, cv_colon),
        ("EndoGuard AI", endoscopy_cv, cv_endoscopy)
    ]

    for dataset_name, cv_data, column in cv_datasets:

        with column:

            st.markdown(f"**{dataset_name}**")

            summary = cv_data["summary"]

            accuracy_mean = summary["accuracy"]["mean"] * 100
            accuracy_std = summary["accuracy"]["std"] * 100

            st.metric(
                "Mean CV Accuracy",
                f"{accuracy_mean:.2f}% ± {accuracy_std:.2f}%"
            )

            st.write(
                f"**Images used:** {cv_data['images_used']:,}"
            )

            st.write(
                f"**Number of folds:** {cv_data['folds']}"
            )

            st.write(
                f"**Grouping column:** `{cv_data['group_column']}`"
            )

            metric_rows = []

            for metric_name, metric_values in summary.items():

                metric_rows.append({
                    "Metric": metric_name.replace(
                        "_", " "
                    ).title(),
                    "Mean (%)": (
                        f"{metric_values['mean'] * 100:.2f}%"
                    ),
                    "Std. Dev. (%)": (
                        f"{metric_values['std'] * 100:.2f}%"
                    )
                })

            st.table(metric_rows)

    # ========================================================
    # Individual Fold Results
    # ========================================================

    st.markdown("**Individual Fold Results**")

    fold_tab1, fold_tab2 = st.tabs(
        ["ColonCare Folds", "EndoGuard Folds"]
    )

    with fold_tab1:

        colon_fold_rows = []

        for fold in colon_cv["fold_results"]:

            colon_fold_rows.append({
                "Fold": fold["fold"],
                "Accuracy": f"{fold['accuracy'] * 100:.2f}%",
                "Macro F1": f"{fold['f1_macro'] * 100:.2f}%",
                "Best Epoch": fold["best_epoch"]
            })

        st.table(colon_fold_rows)

    with fold_tab2:

        endoscopy_fold_rows = []

        for fold in endoscopy_cv["fold_results"]:

            endoscopy_fold_rows.append({
                "Fold": fold["fold"],
                "Accuracy": f"{fold['accuracy'] * 100:.2f}%",
                "Macro F1": f"{fold['f1_macro'] * 100:.2f}%",
                "Best Epoch": fold["best_epoch"]
            })

        st.table(endoscopy_fold_rows)

    # ========================================================
    # 6.3 Independent Test-Set Evaluation
    # ========================================================

    st.divider()

    st.subheader("6.3 Independent Test-Set Evaluation")

    st.markdown(
        """
        After training and cross-validation, the final models
        were evaluated on separate independent test sets.
        These results are reported separately from cross-validation.
        """
    )

    test_colon, test_endoscopy = st.columns(2)

    test_datasets = [
        ("ColonCare AI", colon_test, test_colon),
        ("EndoGuard AI", endoscopy_test, test_endoscopy)
    ]

    for dataset_name, test_data, column in test_datasets:

        with column:

            st.markdown(f"**{dataset_name}**")

            test_accuracy = test_data["test_accuracy"] * 100

            confusion_matrix = test_data["confusion_matrix"]

            test_images = sum(
                sum(row) for row in confusion_matrix
            )

            st.metric(
                "Independent Test Accuracy",
                f"{test_accuracy:.2f}%"
            )

            st.write(
                f"**Test images:** {test_images:,}"
            )

            report = test_data["classification_report"]

            class_rows = []

            for class_name, metrics in report.items():

                if class_name in ("accuracy", "macro avg", "weighted avg"):
                    continue

                class_rows.append({
                    "Class": class_name.replace(
                        "_", " "
                    ).title(),
                    "Precision": (
                        f"{metrics['precision'] * 100:.2f}%"
                    ),
                    "Recall": (
                        f"{metrics['recall'] * 100:.2f}%"
                    ),
                    "F1-Score": (
                        f"{metrics['f1-score'] * 100:.2f}%"
                    )
                })

            st.markdown("**Classification Report**")

            st.table(class_rows)

    # ========================================================
    # 6.4 Evaluation Interpretation and Limitations
    # ========================================================

    st.divider()

    st.subheader("6.4 Evaluation Interpretation")

    st.markdown(
        """
        **ColonCare AI**

        - Achieved 99.45% mean accuracy across five cross-validation
          folds, with a standard deviation of 0.31 percentage points.
        - Achieved 98.44% accuracy on the independent test set.
        - The results indicate consistently strong performance
          under the evaluated data-splitting protocol.

        **EndoGuard AI**

        - Achieved 96.07% mean accuracy across five cross-validation
          folds, with a standard deviation of 1.37 percentage points.
        - Achieved 97.33% accuracy on the independent test set.
        - The fold results show more variation than ColonCare.
        """
    )

    st.subheader("Evaluation Limitations")

    st.warning(
        """
        These results should be interpreted within the limitations
        of the datasets and evaluation protocols.

        - ColonCare grouping uses original tissue-tile groups,
          not patient identifiers. Patient-level independence
          cannot be confirmed because patient IDs are unavailable.

        - EndoGuard grouping prevents the configured groups from
          crossing folds, but does not independently establish
          patient-level or video-level separation.

        - Model performance on these datasets does not establish
          clinical effectiveness or diagnostic reliability.

        - Further external validation and professional clinical
          assessment would be required before any clinical use.
        """
    )

    st.info(
        "All results are from an educational research prototype. "
        "They must not be interpreted as proof of clinical safety "
        "or as a substitute for professional medical assessment."
    )

except (FileNotFoundError, KeyError, ValueError, TypeError) as error:

    st.error(
        f"Unable to load training and evaluation results: {error}"
    )


# ============================================================
# Application Footer
# ============================================================

st.divider()

st.caption(
    "ColoVision AI | Educational Research Prototype | "
    "Not intended for clinical diagnosis"
)
