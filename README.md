# ColoVision AI
## An Intelligent AI Agent for Colorectal Screening Support

## 1. Project Overview

ColoVision AI is an educational research prototype that combines multiple Deep Learning models with an intelligent AI Agent to support colorectal screening research.

The system integrates two independently trained Deep Learning image-classification models:

- **ColonCare AI:** Classifies colorectal histopathology images into Benign and Adenocarcinoma.
- **EndoGuard AI:** Classifies colonoscopy images into Normal and Polyp.

A programmed AI Agent coordinates the analysis workflow. It validates user input, routes each image to the selected model, evaluates prediction confidence, flags uncertain predictions, and generates structured screening-support reports.

The project also includes an experimental comparison between ResNet18 and two traditional Machine Learning approaches using Histogram of Oriented Gradients (HOG) feature extraction with Linear Support Vector Machine (SVM) and Decision Tree classifiers.

**Important:** ColoVision AI is an educational research prototype, not a medical diagnostic system or clinically validated medical device.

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
| Active checkpoint | `models/colon/best_model_grouped.pth` |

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
| Active checkpoint | `models/endoscopy/best_model.pth` |

### 2.3 Intelligent AI Agent

The AI Agent coordinates the two Deep Learning models and manages the screening-support workflow.

Its responsibilities include:

1. Receiving the uploaded image and the image type selected by the user.
2. Validating the selected image type.
3. Checking whether the uploaded image exists and can be opened.
4. Routing the image to the appropriate Deep Learning model.
5. Receiving the model prediction and class probabilities.
6. Evaluating the prediction confidence.
7. Flagging low-confidence predictions for additional attention.
8. Generating a structured screening-support report.
9. Requiring human review for every prediction.

The Agent uses a **70% confidence threshold** as an engineering rule:

- **Confidence below 70%:** The prediction is flagged as low-confidence and requires additional attention.
- **Confidence of 70% or higher:** The prediction is presented as ready for professional review.

This threshold is not clinically validated.

The AI Agent uses programmed, rule-based decision logic. It coordinates the selected Deep Learning model, evaluates its confidence score, and determines the appropriate next action. It is not a separately trained neural network or Machine Learning model.

The Agent does not independently diagnose medical conditions.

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
    O --> P[Human Review Required]
```

**Important design details:**

- The user selects the image type. The system does not automatically recognize whether an image is histopathology or colonoscopy.
- Only the selected model processes the uploaded image.
- The two models are independently trained and are not automatically run together on the same image.
- Human review remains required regardless of the prediction confidence.

---

## 4. Deep Learning Architecture and Model Training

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
| Active checkpoint | `best_model_grouped.pth` | `best_model.pth` |

Both trained models are saved as PyTorch checkpoint files and loaded by the AI Agent during application execution.

### Training Curves

Training and validation loss and accuracy curves are generated from the recorded training histories.

The graphs are available at:

```text
outputs/training_curves/
    colon_training_curves.png
    endoscopy_training_curves.png
```

These curves help illustrate the training process and model performance across epochs.

---

## 5. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| PyTorch | Deep Learning framework |
| Torchvision | Image transformations and model utilities |
| ResNet18 | Deep Learning image-classification architecture |
| Scikit-learn | Traditional Machine Learning and evaluation utilities |
| Scikit-image | HOG feature extraction |
| Joblib | Saving experimental HOG + SVM and HOG + Decision Tree models |
| Streamlit | Web application interface |
| Pillow (PIL) | Image loading and validation |
| NumPy | Numerical operations |
| Pandas | Dataset and evaluation data handling |
| Matplotlib | Data visualization |
| Pytest | Automated software testing |

---

## 6. Model Evaluation and Experimental Comparison

Both ResNet18 models were evaluated using their respective held-out test splits.

### 6.1 ResNet18 Independent Test Results

| Metric | ColonCare | EndoGuard |
|---|---:|---:|
| Test Accuracy | **98.44%** | **97.33%** |
| Test Images | 1,414 | 450 |
| Correct Predictions | 1,392 | 438 |
| Incorrect Predictions | 22 | 12 |

### 6.2 ColonCare Confusion Matrix

Rows represent actual classes, and columns represent predicted classes.

| Actual / Predicted | Benign | Adenocarcinoma |
|---|---:|---:|
| Benign | 696 | 0 |
| Adenocarcinoma | 22 | 696 |

**Error analysis:**

- All 22 incorrect predictions were Adenocarcinoma images classified as Benign.
- No Benign images were classified as Adenocarcinoma in this test split.
- Adenocarcinoma recall was approximately 96.94%.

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

### 6.4 Experimental Traditional Machine Learning Comparison

To compare Deep Learning with traditional Machine Learning approaches, two HOG-based classification pipelines were implemented:

1. HOG + Linear Support Vector Machine (SVM).
2. HOG + Decision Tree.

Both approaches use handcrafted image features extracted using Histogram of Oriented Gradients (HOG).

#### HOG Feature Extraction

The shared feature extraction pipeline consists of:

1. Resizing the image to 128 × 128 pixels.
2. Converting the image to grayscale.
3. Extracting Histogram of Oriented Gradients (HOG) features.

The HOG feature configuration uses:

- Orientations: 9
- Pixels per cell: 16 × 16
- Cells per block: 2 × 2
- Block normalization: L2-Hys
- Feature vector length: 1,764

#### HOG + Linear SVM

The HOG + SVM pipeline consists of:

1. HOG feature extraction.
2. Feature standardization using StandardScaler.
3. Classification using a Linear Support Vector Machine (LinearSVC).

The SVM regularization parameter was selected using validation data from the values:

`C = {0.01, 0.1, 1.0, 10.0}`

The selected model was refitted using the training and validation data before evaluation on the held-out test set.

#### HOG + Decision Tree

The HOG + Decision Tree pipeline uses the same extracted HOG features but classifies them using a Decision Tree classifier.

Unlike the SVM pipeline, feature standardization is not required for the Decision Tree.

Hyperparameter selection was performed using validation data. The evaluated configurations included:

- Criterion: Gini and Entropy.
- Maximum depth: 5, 10, 20, and None.
- Minimum samples split: 2, 5, and 10.
- Minimum samples leaf: 1, 2, and 5.

The selected Decision Tree model was refitted using the training and validation data before evaluation on the held-out test set.

#### Experimental Test Accuracy Comparison

| Dataset | ResNet18 | HOG + SVM | HOG + Decision Tree |
|---|---:|---:|---:|
| ColonCare | **98.44%** | 56.58% | 56.72% |
| EndoGuard | **97.33%** | 87.11% | 80.89% |

All three approaches were evaluated on the corresponding held-out test datasets.

#### Experimental Results Interpretation

**ColonCare:**

- ResNet18 achieved the highest test accuracy at 98.44%.
- HOG + Decision Tree achieved 56.72%.
- HOG + SVM achieved 56.58%.
- The difference between the two traditional approaches was very small.

**EndoGuard:**

- ResNet18 achieved the highest test accuracy at 97.33%.
- HOG + SVM achieved 87.11%.
- HOG + Decision Tree achieved 80.89%.
- HOG + SVM outperformed the Decision Tree baseline on this dataset.

**Overall interpretation:**

ResNet18 outperformed both traditional Machine Learning baselines on both datasets under the evaluated experimental settings.

HOG extracts handcrafted image gradient and shape features. SVM and Decision Tree use these extracted features for classification.

In contrast, ResNet18 learns image representations through deep neural network layers.

These results demonstrate the advantage of the tested Deep Learning approach on the selected datasets and evaluation splits. They do not establish general clinical performance.

Both HOG-based approaches are experimental comparison baselines only. They are not used to generate screening predictions or AI Agent decisions. ResNet18 remains the primary model used by the Agent.

---

### 6.5 Five-Fold Group-Aware Cross-Validation

Five-fold cross-validation was performed using `StratifiedGroupKFold`.

The purpose was to evaluate model performance across multiple group-aware validation folds while keeping identified groups together within each fold.

This evaluation is separate from the fixed independent test split and does not establish patient-level independence.

| Metric | ColonCare | EndoGuard |
|---|---:|---:|
| Cross-validation folds | 5 | 5 |
| Images used | 8,111 | 2,547 |
| Mean Accuracy | **99.45%** | **96.07%** |
| Accuracy Standard Deviation | ±0.31 percentage points | ±1.37 percentage points |
| Mean Macro F1 | 99.45% | 95.60% |

The cross-validation results are separate from the independent test results reported in Section 6.1. They must not be substituted for, or combined with, the held-out test accuracy.

### 6.6 Evaluation Limitations

These results represent performance on the selected datasets and evaluation splits only.

They do not establish clinical effectiveness or diagnostic reliability.

In particular:

- ColonCare's group-aware split prevents identified original tissue tile groups from crossing the train, validation, and test sets. However, these groups are not patient IDs, and patient-level independence cannot be established from the available LC25000 data.
- EndoGuard's group-aware cross-validation keeps identified image groups together, but the available local data does not establish patient-level or video-level independence.
- High accuracy on these datasets does not guarantee performance on images from other hospitals, devices, populations, or clinical environments.

---

## 7. Dataset Sources and Preparation

### 7.1 ColonCare — LC25000

**Dataset:** LC25000

**Source:** Hugging Face

**Dataset link:**  
https://huggingface.co/datasets/haoling1/LC25000

Selected categories:

- Benign
- Adenocarcinoma

The original dataset contains colorectal histopathology images with augmented versions derived from a smaller number of original tissue images.

For the final group-aware ColonCare split:

- Total images used: 9,525.
- Training images: 6,678.
- Validation images: 1,433.
- Test images: 1,414.
- Original tissue tile groups: 506.

The group distribution is:

| Split | Images | Original Tissue Tile Groups |
|---|---:|---:|
| Training | 6,678 | 352 |
| Validation | 1,433 | 77 |
| Testing | 1,414 | 77 |
| **Total** | **9,525** | **506** |

The group-aware split keeps images belonging to the same identified original tissue tile group within one split.

**Dataset limitation:** These group identifiers represent original tissue tile groups, not patient identifiers. Patient-level independence cannot be established because patient IDs are not available in the dataset used for this project.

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

- 1,000 Normal images.
- 2,000 Polyp images before exact duplicate exclusion.
- 3,000 selected images before duplicate removal.
- 3 exact duplicates excluded.
- 2,997 unique images retained.

The fixed dataset split contains:

| Split | Images |
|---|---:|
| Training | 2,097 |
| Validation | 450 |
| Testing | 450 |
| **Total** | **2,997** |

**Dataset limitation:** Patient-level or video-level independence between the fixed training, validation, and test splits has not been established from the available local dataset information.

### 7.3 Dataset Splitting and Integrity Checks

The dataset preparation process includes:

- Random seed 42.
- Exact duplicate detection using SHA-256 hashes.
- Perceptual duplicate analysis.
- Group-aware splitting to keep identified original tissue tile groups within the same split for ColonCare.
- Checks for missing image files and duplicate hashes across splits.

The final ColonCare split is group-aware to prevent identified original tissue tile groups from crossing splits.

The EndoGuard fixed split uses the prepared class distribution described above. Group-aware cross-validation is performed separately for its cross-validation evaluation.

The resulting split and preparation files include:

```text
outputs/splits/
    colon_split_grouped.csv
    endoscopy_split.csv
    excluded_exact_duplicates.csv
```

The ColonCare group mapping file is:

```text
lc25000_image_groups.csv
```

These files support reproducibility of the dataset preparation and evaluation process.

Dataset files themselves are not included in the GitHub repository and must be obtained separately.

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

- **ColonCare AI** — Histopathology analysis.
- **EndoGuard AI** — Colonoscopy analysis.

The application also includes:

- Experimental ResNet18, HOG + SVM, and HOG + Decision Tree comparison.
- Accuracy comparison tables and visualization.
- Confusion matrices for the experimental approaches.
- Training and validation curves.
- Five-fold cross-validation results.
- Independent test evaluation summaries.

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
- Representative predictions from both models were displayed correctly.
- Human review remained required for every prediction.

Run the automated tests using:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

The tests verify software behavior and selected model-integration paths. They do not establish clinical safety or diagnostic effectiveness.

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
| Scikit-learn | 1.9.1 |
| Scikit-image | 0.26.0 |
| Joblib | 1.6.0 |
| Pandas | 3.1.1 |
| Matplotlib | 3.11.2 |
| GPU | NVIDIA Quadro T2000 |
| GPU Memory | 4 GB |
| CPU | Intel Core i7-10850H |
| RAM | 16 GB |

The development environment uses CUDA-enabled PyTorch.

The pinned PyTorch and Torchvision versions in `requirements.txt` are specific to the development setup. Installing the project on another computer may require installing a compatible PyTorch and Torchvision build for that computer's operating system and hardware.

---

## 11. Running the Application

### Prerequisites

- Python installed.
- Project dependencies installed.
- Trained model checkpoints available in the `models` directory.
- Required evaluation JSON files and training curve images available in the `outputs` directory.

### Install Dependencies

Create and activate a virtual environment if necessary:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install a PyTorch and Torchvision build compatible with the target computer using the official PyTorch installation instructions.

The current `requirements.txt` contains the CUDA-enabled versions used in the development environment. If using a different hardware configuration, adjust the PyTorch and Torchvision entries in `requirements.txt` to match the installed versions before installing the remaining dependencies.

Then install the project requirements:

```powershell
pip install -r requirements.txt
```

### Run the Application

From the project root directory:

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

### Required Application Files

The application requires the active ResNet18 checkpoints:

```text
models/
    colon/
        best_model_grouped.pth
    endoscopy/
        best_model.pth
```

It also reads saved evaluation and visualization artifacts:

```text
outputs/
    cross_validation/
        colon_5fold_results.json
        endoscopy_5fold_results.json

    reports/
        colon_grouped_test_results.json
        endoscopy_test_results.json
        colon_hog_svm_test_results.json
        endoscopy_hog_svm_test_results.json
        colon_hog_decision_tree_test_results.json
        endoscopy_hog_decision_tree_test_results.json

    training_curves/
        colon_training_curves.png
        endoscopy_training_curves.png
```

The HOG-based `.joblib` files are saved experimental model artifacts:

```text
models/
    hog_svm/
        colon_hog_svm.joblib
        endoscopy_hog_svm.joblib

    hog_decision_tree/
        colon_hog_decision_tree.joblib
        endoscopy_hog_decision_tree.joblib
```

The Streamlit application uses the saved HOG evaluation JSON files for its comparison section. It does not load the HOG `.joblib` models during normal inference.

### Dataset and Reproduction Files

The datasets are not included in the GitHub repository and must be obtained separately for dataset preparation or model training.

The following files are needed to reproduce the final ColonCare group-aware split and its training/evaluation workflow:

```text
lc25000_image_groups.csv
outputs/splits/colon_split_grouped.csv
```

The grouped split manifest and mapping file contain dataset metadata rather than the original image data. They should be included in the repository if the project is intended to be reproducible from its documented scripts.

---

## 12. Project Limitations and Medical Disclaimer

ColoVision AI is an educational research prototype, not a medical diagnostic device.

The following limitations apply:

- The models perform image classification, not complete medical diagnosis.
- The user must select the correct image type.
- High prediction confidence does not guarantee a correct prediction.
- The 70% confidence threshold is an engineering setting, not a clinically validated threshold.
- Model confidence scores are not necessarily calibrated probabilities or measures of clinical certainty.
- Dataset limitations may affect the interpretation of evaluation results.
- ColonCare group identifiers represent original tissue tile groups, not patient IDs.
- Patient-level independence has not been established for either dataset.
- The reported test accuracy and cross-validation results do not demonstrate clinical effectiveness.
- HOG + SVM and HOG + Decision Tree are experimental baselines and are not used by the screening Agent.
- All predictions require review by a qualified healthcare professional.

The system must not be used to make medical decisions, replace professional medical assessment, or determine patient treatment.

---

## 13. Project Goal

The main goal of ColoVision AI is to demonstrate how multiple independently trained Deep Learning models can be coordinated by an intelligent AI Agent to create a structured, confidence-aware screening-support workflow.

By integrating histopathology classification, colonoscopy image classification, confidence evaluation, automated reporting, traditional Machine Learning comparison, cross-validation, and human review requirements, the project demonstrates a practical application of Artificial Intelligence and Deep Learning in healthcare-related research.

**ColoVision AI — Combining Deep Learning and Intelligent Agents for Colorectal Screening Support.**