# ColoVision AI
### An Intelligent AI Agent for Colorectal Screening Support

## 1. Project Overview

ColoVision AI is an educational research prototype that combines Deep Learning models with an intelligent AI Agent to support colorectal screening research.

The system integrates two independent Deep Learning image-classification models. An AI Agent coordinates these models, manages the analysis workflow, evaluates prediction confidence, and generates structured screening-support reports.

The project demonstrates how multiple Deep Learning models can work together through an intelligent agent to address a real-world healthcare-related problem.

## 2. Main Components

### 2.1 ColonCare AI — Histopathology Classification

ColonCare analyzes colorectal histopathology images and classifies them into two categories:

- **Benign**
- **Adenocarcinoma**

- Dataset: LC25000
- Architecture: ResNet18
- Task: Binary image classification

### 2.2 EndoGuard AI — Colonoscopy Image Classification

EndoGuard analyzes colonoscopy images and classifies them into two categories:

- **Normal**
- **Polyp**

- Dataset: Kvasir v2
- Architecture: ResNet18
- Task: Binary image classification

### 2.3 Intelligent AI Agent

The AI Agent coordinates both Deep Learning models and manages the screening workflow.

Its responsibilities include:

1. Receiving the uploaded image and the image type selected by the user.
2. Validating the selected image type.
3. Checking whether the uploaded image exists and can be opened.
4. Routing the image to the appropriate Deep Learning model.
5. Receiving the model prediction and class probabilities.
6. Evaluating the prediction confidence.
7. Flagging low-confidence predictions for additional attention.
8. Generating a structured screening-support report.
9. Requiring professional human review for every prediction.

The system uses a confidence threshold of 70% as an engineering rule. This threshold is not clinically validated.

The AI Agent follows a rule-based decision workflow. It coordinates the selected Deep Learning model, evaluates its confidence score, and determines whether the prediction should be flagged for additional attention. It does not independently diagnose medical conditions.

## 3. AI Agent Workflow

1. The user selects the image type.
2. The user uploads a medical image.
3. The AI Agent validates the input.
4. The Agent routes the image to ColonCare or EndoGuard.
5. The selected Deep Learning model performs image classification.
6. The Agent evaluates the prediction confidence.
7. The Agent determines whether the prediction is ready for review or requires additional attention.
8. The Agent generates a structured screening-support report.
9. The application displays the results and provides a JSON download.

**Important:** The user selects the image type. The system does not automatically recognize whether an image is histopathology or colonoscopy.

## 4. Deep Learning Architecture

Both classification models use the ResNet18 architecture.

The models are trained independently for their respective classification tasks.

Image preprocessing includes:

- Resizing images to 224 × 224 pixels.
- Converting images into tensors.
- Normalizing images using ImageNet statistics.
- Applying data augmentation during training.

## 5. Technologies Used

- Python
- PyTorch
- Torchvision
- ResNet18
- Deep Learning
- Computer Vision
- Streamlit
- Pillow (PIL)
- Scikit-learn
- Matplotlib
- Pytest

## 6. Model Evaluation Results

Both models were evaluated using their respective held-out test splits.

| Metric | ColonCare | EndoGuard |
|---|---:|---:|
| Test Accuracy | 99.79% | 97.33% |
| Test Images | 1,429 | 450 |
| Correct Predictions | 1,426 | 438 |
| Incorrect Predictions | 3 | 12 |

### 6.1 ColonCare Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

| | Predicted Benign | Predicted Adenocarcinoma |
|---|---:|---:|
| Actual Benign | 716 | 0 |
| Actual Adenocarcinoma | 3 | 710 |

### 6.2 EndoGuard Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

| | Predicted Normal | Predicted Polyp |
|---|---:|---:|
| Actual Normal | 145 | 5 |
| Actual Polyp | 7 | 293 |

These results represent performance on the selected test splits only. They do not establish clinical effectiveness or diagnostic reliability.

## 7. Dataset Sources

### 7.1 ColonCare — LC25000

- Dataset: LC25000
- Source: Hugging Face
- Link: https://huggingface.co/datasets/haoling1/LC25000
- Selected data: 10,000 colorectal histopathology images.
- Classes: 5,000 Benign and 5,000 Adenocarcinoma images.

**Dataset limitation:** The selected images include augmented versions derived from a smaller number of original images. Exact duplicates and perceptually similar images were checked during dataset splitting. However, complete source-level and patient-level independence could not be established. This may affect the interpretation of the test results.

### 7.2 EndoGuard — Kvasir v2

- Dataset: Kvasir v2
- Download source: Kaggle
- Kaggle uploader: plhalvorsen
- Kaggle link: https://www.kaggle.com/plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset
- Original dataset publisher: Simula Research Laboratory
- Original dataset website: https://datasets.simula.no/kvasir/

Selected classes:

- Normal (normal-cecum)
- Polyp (polyps and dyed-lifted-polyps)

The selected dataset contained 3,000 images before exact duplicate exclusion. Three exact duplicates were excluded, leaving 2,997 unique images.

**Dataset limitation:** Patient-level or video-level independence between the training, validation, and test images has not been established.

## 8. Application Interface

The application is developed using Streamlit.

Users can:

- Select the medical image type.
- Upload JPG, JPEG, or PNG images.
- Preview the uploaded image.
- Request an AI analysis.
- View the predicted class and confidence.
- Examine class probabilities.
- View the AI Agent's decision.
- Read the screening-support report.
- Download the report in JSON format.

## 9. Software Testing

The project includes automated tests using Pytest.

The test suite contains 19 tests covering:

- Agent initialization and configuration.
- Invalid confidence thresholds.
- Unsupported image types.
- Missing and corrupted image files.
- Confidence threshold boundary conditions.
- Invalid model confidence values.
- Required report fields.
- Correct routing to the selected Deep Learning model.

**All 19 automated tests passed.**

Additional integration checks verified that both trained models could perform inference and that the AI Agent correctly handled low-confidence predictions from both models.

## 10. Running the Application

Activate the project's Python virtual environment, then run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\main.py
```

Open the local address displayed in the terminal. Usually:

```text
http://localhost:8501
```

The trained model checkpoints must be available in the project's `models` directory.

## 11. Project Limitations and Medical Disclaimer

ColoVision AI is an educational research prototype, not a medical diagnostic device.

- The models perform image classification, not complete medical diagnosis.
- The user must select the correct image type.
- High prediction confidence does not guarantee a correct prediction.
- The 70% confidence threshold is an engineering setting, not a clinically validated threshold.
- Dataset limitations may affect the interpretation of evaluation results.
- Patient-level or source-level independence has not been fully established.
- All predictions require review by a qualified healthcare professional.

The system must not be used to make medical decisions or replace professional medical assessment.

## 12. Project Goal

The main goal of ColoVision AI is to demonstrate how multiple Deep Learning models can be coordinated by an intelligent AI Agent to create a structured, confidence-aware screening-support workflow.