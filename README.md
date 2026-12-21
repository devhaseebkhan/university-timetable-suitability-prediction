# University Timetable Suitability Prediction

**An AI-powered university timetable suitability classification system using a Dual-Branch Attention Residual Neural Network.**

This project uses deep learning to predict whether a university timetable allocation is **Suitable** or **Unsuitable**, based on timetable scheduling features such as starting slot, duration, room capacity, class size, and scheduling constraints.

The project includes:
- Deep learning model development and training.
- Data preprocessing and feature engineering.
- Baseline model comparison.
- Model evaluation and ablation studies.
- Trained model and preprocessing artifacts.
- Flask REST API.
- Web-based timetable selection and prediction interface.

---

## 1. Project Overview

University timetable scheduling involves assigning courses and classes to appropriate rooms and time slots while considering resource availability and scheduling constraints.

This project approaches timetable suitability as a binary classification problem.

The system predicts:

| Label | Prediction |
|---|---|
| 0 | Unsuitable |
| 1 | Suitable |

The proposed model learns patterns from engineered timetable features and estimates the suitability of a candidate allocation.

## 2. Proposed Deep Learning Model

The proposed architecture is a **Dual-Branch Attention Residual Network**, implemented using PyTorch.

| Property | Configuration |
|---|---|
| Model name | Dual-Branch Attention Residual Network |
| Architecture class | `ProposedTimetableNet` |
| Selected variant | `D_standard_bce` |
| Framework | PyTorch |
| Loss function | BCEWithLogitsLoss |
| Parameters | 32,505 |
| Input features | 13 |
| Best epoch | 27 |
| Random seed | 42 |
| Decision threshold | 0.5 |

The trained checkpoint is stored at:

` saved_models/proposed/best_model.pt `

The model uses a saved StandardScaler and a fixed feature order during inference. These artifacts must remain consistent with the trained checkpoint.

## 3. Model Performance

The following results are taken from the project's `results/lab4/master_comparison.csv`.

| Model | Accuracy | Macro F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| Standard MLP | 90.08% | 90.05% | 0.9411 | 0.9494 |
| Residual MLP | 91.57% | 91.57% | 0.9603 | 0.9491 |
| 1D-CNN | 89.36% | 89.31% | 0.9452 | 0.9546 |
| TabNet | 89.81% | 89.76% | 0.9551 | 0.9400 |
| **Proposed Model** | **91.92%** | **91.91%** | **0.9692** | **0.9678** |

Evaluation details:
- Test samples: 3,749.
- Evaluation device: CPU.
- Decision threshold: 0.5.
- Reported latency: median batch-one model forward latency, excluding preprocessing.

The proposed model achieved the highest accuracy, macro-F1, ROC-AUC, and PR-AUC among the five models in this comparison.

**Research note:** The separate ablation results are retained in `results/lab4/lab4_ablation_table.csv`. Their evaluation values should be interpreted separately from the master model comparison.

## 4. Input Features

The model expects exactly 13 input features in the following order:

1. `start_slot`
2. `duration`
3. `class_limit`
4. `room_capacity`
5. `time_penalty`
6. `room_penalty`
7. `day_0`
8. `day_1`
9. `day_2`
10. `day_3`
11. `day_4`
12. `day_5`
13. `day_6`

The weekday features are encoded as day indicators.

**Important:** Do not change the feature order, scaler, model architecture, or decision threshold when using the saved checkpoint.

## 5. Project Structure

```text
university-timetable-suitability-prediction/
│
├── checkpoints/
│   ├── cnn1d_best.pth
│   ├── residual_mlp_best.pth
│   ├── standard_mlp_best.pth
│   └── tabnet_model.zip
│
├── datasets/
│   ├── combined_candidates_engineered.csv
│   ├── combined_candidates_labeled.csv
│   ├── dataset_metadata.json
│   └── feature_config.json
│
├── demo/
│   ├── app.py
│   └── templates/
│       └── index.html
│
├── experiments/
│
├── itc2019_raw/
│
├── preprocessing/
│
├── results/
│   ├── figures/
│   └── lab4/
│
├── saved_models/
│   ├── ablations/
│   ├── preprocessors/
│   └── proposed/
│       └── best_model.pt
│
├── splits/
│
├── src/
│   ├── data_pipeline.py
│   ├── evaluation.py
│   ├── inference.py
│   ├── metrics.py
│   ├── models.py
│   ├── proposed_model.py
│   ├── train_proposed.py
│   ├── training.py
│   ├── unified_evaluation.py
│   ├── ablation_study.py
│   └── xml_catalog.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 6. Prerequisites

Install the following software before running the project:

- Python 3.10 or later (Python 3.11 is a suitable choice).
- Git.
- VS Code or another Python IDE.
- Internet connection for initial package installation.

The Flask application and saved model can run on a CPU. An NVIDIA GPU is not required for inference.

## 7. Clone the GitHub Repository

Open a terminal, Command Prompt, or VS Code terminal.

Clone the repository:

```bash
git clone https://github.com/devhaseebkhan/university-timetable-suitability-prediction.git
```

Navigate into the project directory:

```bash
cd university-timetable-suitability-prediction
```

You now have a local copy of the project.

## 8. Create a Python Virtual Environment

It is recommended to use a virtual environment to keep project dependencies separate from other Python applications.

### Windows

Create the environment:

```bash
python -m venv venv
```

Activate it:

```bash
venv\Scripts\activate
```

### Linux / macOS

Create the environment:

```bash
python3 -m venv venv
```

Activate it:

```bash
source venv/bin/activate
```

After activation, your terminal should show `(venv)`.

## 9. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
pip install -r requirements.txt
```

The main dependencies include:

| Package | Purpose |
|---|---|
| PyTorch | Deep learning and model inference |
| NumPy | Numerical operations |
| Pandas | Dataset processing |
| Scikit-learn | Preprocessing and evaluation |
| Joblib | Loading saved preprocessing artifacts |
| Matplotlib | Evaluation visualizations |
| Flask | Backend web application |

For GPU-based training, install a PyTorch build compatible with your CUDA environment using the official PyTorch installation instructions.

## 10. Run the Web Application

Make sure your terminal is currently inside the project root directory:

```text
university-timetable-suitability-prediction/
```

Start the Flask application:

```bash
python demo/app.py
```

If the application starts successfully, Flask will display a local address in the terminal.

Open the address shown by Flask in your browser. The usual development address is:

```text
http://127.0.0.1:5000/
```

The application provides a web interface for selecting timetable instances, courses, classes, rooms, and time options, then generating suitability predictions.

**Keep the terminal running while using the application.** Stop the development server with `Ctrl + C`.

## 11. Application Workflow

The application follows this general workflow:

1. Start the Flask application.
2. Load available timetable instances.
3. Select a timetable instance.
4. Select a course.
5. Select a class.
6. Select an available room and time option.
7. Submit the selected allocation.
8. The backend extracts the corresponding features.
9. The saved scaler preprocesses the input.
10. The trained PyTorch model generates a prediction.
11. The application displays the suitability result and probabilities.

## 12. API Endpoints

The Flask backend provides the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check application health |
| GET | `/api/instances` | Retrieve available timetable instances |
| GET | `/api/catalog/courses` | Retrieve courses |
| GET | `/api/catalog/classes` | Retrieve classes |
| GET | `/api/catalog/options` | Retrieve room and time options |
| POST | `/api/predict` | Generate a prediction |
| POST | `/api/predict-selected` | Predict a selected timetable allocation |

### Example Prediction Request

Endpoint:

```text
POST /api/predict-selected
```

Example JSON:

```json
{
  "instance_id": "lums-sum17",
  "course_id": "1",
  "class_id": "1",
  "room_id": "1",
  "time_option_id": 0
}
```

The response contains the prediction, suitability probabilities, and selection information.

The identifiers above are illustrative; valid values depend on the selected timetable instance and its XML catalog.

## 13. Saved Model and Inference Artifacts

The main trained model is stored at:

```text
saved_models/proposed/best_model.pt
```

Supporting files:

```text
saved_models/
├── proposed/
│   └── best_model.pt
│
├── preprocessors/
│   ├── standard_scaler.pkl
│   ├── inference_config.json
│   └── shap_background_scaled.npy
│
├── selected_model_config.json
└── weights_manifest.json
```

The inference configuration contains the expected feature order, target labels, and decision threshold.

The saved checkpoint can be used for inference without retraining.

## 14. Training and Evaluation Code

The source code for model development is available in `src/`.

Important files:

| File | Responsibility |
|---|---|
| `proposed_model.py` | Proposed neural network architecture |
| `models.py` | Baseline model architectures |
| `data_pipeline.py` | Data loading and preprocessing pipeline |
| `training.py` | Training utilities |
| `train_proposed.py` | Proposed model training |
| `evaluation.py` | Model evaluation |
| `metrics.py` | Evaluation metrics |
| `unified_evaluation.py` | Model comparison |
| `ablation_study.py` | Ablation experiments |
| `inference.py` | Saved model prediction |
| `xml_catalog.py` | Timetable XML catalog processing |

Training and evaluation scripts are provided for experimentation. Running them may create or overwrite experiment artifacts, so preserve the existing trained checkpoint before starting a new training run.

## 15. Dataset Information

The project contains engineered and labeled timetable candidate datasets, along with timetable XML instances.

Important files include:

```text
datasets/
├── combined_candidates_engineered.csv
├── combined_candidates_labeled.csv
├── lums_candidates_labeled.csv
├── wbg_candidates_labeled.csv
├── dataset_metadata.json
└── feature_config.json
```

The XML catalog is used by the web application to retrieve timetable instances, courses, classes, rooms, and time options.

**Dataset attribution and redistribution:** Verify the applicable ITC dataset terms and permissions before redistributing original XML files or other third-party data. If redistribution is not permitted, obtain the original data from its authorized source and follow the project setup requirements.

## 16. Troubleshooting

### Problem: ModuleNotFoundError

Example:

```text
ModuleNotFoundError: No module named 'torch'
```

Solution:

```bash
pip install -r requirements.txt
```

Ensure the virtual environment is activated.

### Problem: Model checkpoint not found

Check that the following file exists:

```text
saved_models/proposed/best_model.pt
```

Also verify that you are running the application from the project root directory.

### Problem: StandardScaler not found

Check:

```text
saved_models/preprocessors/standard_scaler.pkl
```

The trained model requires its corresponding preprocessing artifact.

### Problem: XML files not found

Check that the required XML instance files are present under:

```text
itc2019_raw/instances/
```

### Problem: Flask application is not accessible

Verify that the terminal reports a successful Flask startup and that the displayed port is not already in use.

## 17. Research and Reproducibility

This repository preserves the project's source code, saved model artifacts, preprocessing configuration, dataset split information, evaluation results, and experiment outputs.

The trained checkpoint and its matching scaler and configuration are intended to be used together.

For reproducible inference, retain:

- The same model architecture.
- The same checkpoint.
- The same feature order.
- The same preprocessing scaler.
- The same decision threshold.

## 18. Author

**Haseeb**

Computer Science Student | Developer | AI & Deep Learning Project

GitHub: https://github.com/devhaseebkhan

Project Repository:

https://github.com/devhaseebkhan/university-timetable-suitability-prediction

---

**Note:** This is an academic and research-oriented timetable suitability prediction system. Its predictions estimate suitability based on the features and patterns learned from the available dataset. They do not guarantee globally optimal timetables or replace all institutional scheduling constraints.
