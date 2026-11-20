# ColoVision AI
## An Intelligent AI Agent for Colorectal Screening Support

## 1. Project Overview

ColoVision AI is an educational research prototype that combines multiple Deep Learning models with an intelligent AI Agent to support colorectal screening research.

The system integrates two independent Deep Learning image-classification models:

- **ColonCare AI:** Classifies colorectal histopathology images into Benign and Adenocarcinoma.
- **EndoGuard AI:** Classifies colonoscopy images into Normal and Polyp.

An AI Agent coordinates the analysis workflow, validates user input, routes each image to the appropriate model, evaluates prediction confidence, and generates structured screening-support reports.

The project demonstrates how multiple Deep Learning models can be coordinated by an AI Agent to address a real-world healthcare-related problem.

**Important:** ColoVision AI is an educational research prototype, not a medical diagnostic system.

---

## 2. Main Components

### 2.1 ColonCare AI — Histopathology Classification

ColonCare AI analyzes colorectal histopathology images and classifies them into two categories:

- Benign
- Adenocarcinoma

| Property | Description |
|---|---|
| Dataset | LC25000 |
| Architecture | ResNet18 |
| Task | Binary image classification |
| Input | Histopathology image |
| Output | Benign or Adenocarcinoma |

### 2.2 EndoGuard AI — Colonoscopy Image Classification

EndoGuard AI analyzes colonoscopy images and classifies them into two categories:

- Normal
- Polyp

| Property | Description |
|---|---|
| Dataset | Kvasir v2 |
| Architecture | ResNet18 |
| Task | Binary image classification |
| Input | Colonoscopy image |
| Output | Normal or Polyp |

### 2.3 Intelligent AI Agent

The AI Agent coordinates both Deep Learning models and manages the screening-support workflow.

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

The Agent uses a **70% confidence threshold** as an engineering rule:

- Confidence below 70%: The prediction is flagged as low-confidence and requires additional attention.
- Confidence of 70% or higher: The prediction is generated and presented for professional review.

This threshold is not clinically validated.

The AI Agent follows a rule-based decision workflow. It coordinates the selected Deep Learning model, evaluates its confidence score, and determines the appropriate next action.

It does not independently diagnose medical conditions.

---

## 3. AI Agent Workflow and System Architecture

The system follows this workflow:

1. The user selects the medical image type.
2. The user uploads an image.
3. The AI Agent validates the input.
4. The Agent routes the image to the selected model.
5. The selected Deep Learning model performs image classification.
6. The Agent receives the prediction and class probabilities.
7. The Agent evaluates the prediction confidence.
8. The Agent determines whether the prediction should be flagged for additional attention.
9. The Agent generates a structured screening-support report.
10. The application displays the results and provides a JSON download.

### Architecture Diagram

```mermaid
flowchart TD
    A[User: Select Image Type and Upload Image] --> B[AI Agent]
    B --> C[Input Validation]
    C --> D{Selected Image Type}
    D -->|Histopathology| E[ColonCare AI]
    D -->|Colonoscopy| F[EndoGuard AI]
    E --> G[ResNet18 Classification]
    F --> H[ResNet18 Classification]
    G --> I[Prediction and Class Probabilities]
    H --> I
    I --> J[AI Agent Confidence Evaluation]
    J --> K{Confidence Below 70%?}
    K -->|Yes| L[Flag for Additional Attention]
    K -->|No| M[Prediction Ready for Review]
    L --> N[Structured Screening-Support Report]
    M --> N
    N --> O[Display Results and JSON Download]
    O --> P[Professional Human Review Required]
```

**Important:** The user selects the image type. The system does not automatically recognize whether an image is histopathology or colonoscopy.

Only the selected model processes each uploaded image. The two models are independently trained and are not automatically run together on the same image.

---

## 4. Deep Learning Architecture

Both classification models use the **ResNet18** convolutional neural network architecture.

The models are trained independently for their respective classification tasks.

### Image Preprocessing

The preprocessing pipeline includes:

- Resizing images to 224 × 224 pixels.
- Converting images into PyTorch tensors.
- Normalizing images using ImageNet statistics.
- Applying data augmentation during training.

### Model Training

| Property | ColonCare | EndoGuard |
|---|---|---|
| Architecture | ResNet18 | ResNet18 |
| Number of classes | 2 | 2 |
| Training epochs | 15 | 9 |
| Best validation loss epoch | 13 | 5 |
| Model checkpoint | `models/colon/best_model.pth` | `models/endoscopy/best_model.pth` |

Both trained models are saved as PyTorch checkpoint files and loaded by the AI Agent during application execution.

---

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning framework |
| Torchvision | Image transformations and model utilities |
| ResNet18 | Image classification architecture |
| Computer Vision | Medical image analysis |
| Streamlit | Web application interface |
| Pillow (PIL) | Image loading and validation |
| Scikit-learn | Evaluation and machine learning utilities |
| Matplotlib | Data visualization |
| Pytest | Automated software testing |

---

## 6. Model Evaluation Results

Both models were evaluated using their respective held-out test splits.

### 6.1 Overall Performance

| Metric | ColonCare | EndoGuard |
|---|---:|---:|
| Test Accuracy | 99.79% | 97.33% |
| Test Images | 1,429 | 450 |
| Correct Predictions | 1,426 | 438 |
| Incorrect Predictions | 3 | 12 |

### 6.2 ColonCare Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

| Actual / Predicted | Benign | Adenocarcinoma |
|---|---:|---:|
| Benign | 716 | 0 |
| Adenocarcinoma | 3 | 710 |

**Error analysis:**

- All three incorrect predictions were Adenocarcinoma images classified as Benign.
- No Benign images were classified as Adenocarcinoma in this test split.
- The three incorrect predictions had confidence scores of 57.65%, 53.57%, and 59.59%.

These errors are particularly important because a malignant image classified as benign could be misleading in a screening-support context.

### 6.3 EndoGuard Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

| Actual / Predicted | Normal | Polyp |
|---|---:|---:|
| Normal | 145 | 5 |
| Polyp | 7 | 293 |

**Error analysis:**

- Five Normal images were classified as Polyp.
- Seven Polyp images were classified as Normal.
- Some incorrect predictions had high confidence, demonstrating that prediction confidence does not guarantee correctness.

### 6.4 Evaluation Limitations

These results represent performance on the selected test splits only.

They do not establish clinical effectiveness or diagnostic reliability.

Potential dataset-related limitations, including source-level and patient-level dependence, must be considered when interpreting the reported accuracy.

---

## 7. Dataset Sources and Preparation

### 7.1 ColonCare — LC25000

**Dataset:** LC25000

**Source:** Hugging Face

**Dataset link:**  
https://huggingface.co/datasets/haoling1/LC25000

Selected data:

- 10,000 colorectal histopathology images.
- 5,000 Benign images.
- 5,000 Adenocarcinoma images.
- Image resolution: 768 × 768 pixels.

**Dataset limitation:**

The selected images include augmented versions derived from a smaller number of original images.

Exact duplicates and perceptually similar images were checked during dataset splitting, and perceptual-hash groups were kept within individual splits.

However, complete source-level and patient-level independence could not be established. This may affect the interpretation of the evaluation results.

### 7.2 EndoGuard — Kvasir v2

**Dataset:** Kvasir v2

**Download source:** Kaggle

**Kaggle uploader:** plhalvorsen

**Kaggle link:**  
https://www.kaggle.com/plhalvorsen/kvasir-v2-a-gastrointestinal-tract-dataset

**Original dataset publisher:** Simula Research Laboratory

**Original dataset website:**  
https://datasets.simula.no/kvasir/

Selected classes:

- Normal: `normal-cecum`
- Polyp: `polyps` and `dyed-lifted-polyps`

Dataset preparation:

- 3,000 selected images before exact duplicate exclusion.
- 3 exact duplicates excluded.
- 2,997 unique images retained.

**Dataset limitation:**

Patient-level or video-level independence between training, validation, and test images has not been established.

### 7.3 Dataset Splitting and Integrity Checks

Both datasets were prepared using a class-aware splitting strategy with a target distribution of:

- 70% Training
- 15% Validation
- 15% Testing

The splitting process used:

- Random seed 42.
- Exact duplicate detection using SHA-256 hashes.
- Perceptual duplicate detection using image hashes.
- Group-aware splitting to keep identified perceptually similar images within the same split.
- Checks for missing image files and duplicate hashes across splits.

The resulting split files are available in:

```text
outputs/splits/
    colon_split.csv
    endoscopy_split.csv
    excluded_exact_duplicates.csv
```

These checks improve split integrity but do not prove patient-level or complete source-level independence.

---

## 8. Application Interface

The application is developed using Streamlit.

Users can:

1. Select the medical image type.
2. Upload JPG, JPEG, or PNG images.
3. Preview the uploaded image.
4. Request an AI analysis.
5. View the predicted class and confidence score.
6. Examine class probabilities.
7. View the AI Agent's decision.
8. Read the screening-support report.
9. Download the report in JSON format.

The application provides two analysis options based on the selected image type:

- ColonCare AI — Histopathology analysis.
- EndoGuard AI — Colonoscopy analysis.

---

## 9. Software Testing

The project includes automated software tests using Pytest.

The test suite contains **19 automated tests** covering:

- Agent initialization and configuration.
- Invalid confidence thresholds.
- Unsupported image types.
- Missing image files.
- Corrupted image files.
- Confidence threshold boundary conditions.
- Invalid model confidence values.
- Required screening-report fields.
- Correct routing to the selected Deep Learning model.

**Test result: 19 passed.**

Additional integration checks verified that:

- Both trained models could load and perform inference.
- The application correctly handled predictions from both models.
- Low-confidence predictions from both models were flagged by the AI Agent.
- Human review remained required for every prediction.

Run the automated tests using:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 10. Development Environment

The project was developed and tested in the following environment:

| Component | Specification |
|---|---|
| Operating System | Windows |
| Python | 3.12.10 |
| PyTorch | 2.15.0+cu132 |
| Torchvision | 0.29.2+cu132 |
| Streamlit | 1.67.0 |
| GPU | NVIDIA Quadro T2000 |
| GPU Memory | 4 GB |
| CPU | Intel Core i7-10850H |
| RAM | 16 GB |

The project uses CUDA-enabled PyTorch in the development environment.

Installing the exact CUDA-enabled PyTorch build on another computer may require a compatible PyTorch installation configuration.

---

## 11. Running the Application

### Prerequisites

- Python installed.
- Project dependencies installed.
- Trained model checkpoints available in the `models` directory.

### Run the Application

From the project root directory, activate the virtual environment if necessary, then execute:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app\main.py
```

Open the local address displayed in the terminal.

Usually:

http://localhost:8501

### Run the Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

**Note:** The trained model checkpoints must be present at:

```text
models/colon/best_model.pth
models/endoscopy/best_model.pth
```

The datasets are not included in the GitHub repository. They must be obtained separately if model training or dataset preparation is required.

---

## 12. Project Limitations and Medical Disclaimer

ColoVision AI is an educational research prototype, not a medical diagnostic device.

The following limitations apply:

- The models perform image classification, not complete medical diagnosis.
- The user must select the correct image type.
- High prediction confidence does not guarantee a correct prediction.
- The 70% confidence threshold is an engineering setting, not a clinically validated threshold.
- Dataset limitations may affect the interpretation of evaluation results.
- Patient-level and complete source-level independence have not been established.
- The reported test accuracy does not demonstrate clinical effectiveness.
- All predictions require review by a qualified healthcare professional.

The system must not be used to make medical decisions or replace professional medical assessment.

---

## 13. Project Goal

The main goal of ColoVision AI is to demonstrate how multiple independently trained Deep Learning models can be coordinated by an intelligent AI Agent to create a structured, confidence-aware screening-support workflow.

By integrating histopathology classification, colonoscopy image classification, confidence evaluation, automated reporting, and human review requirements, the project demonstrates a practical application of Artificial Intelligence and Deep Learning in healthcare-related research.

**ColoVision AI — Combining Deep Learning and Intelligent Agents for Colorectal Screening Support.**