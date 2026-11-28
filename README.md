# Network Intrusion Detection Using Deep Learning

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://network-intrusion-detection-osama.streamlit.app/)

**Live Demo:** [Network Intrusion Detection App](https://network-intrusion-detection-osama.streamlit.app/)

A binary network intrusion detection system built with **PyTorch** and **Artificial Neural Networks (ANNs)**. The project analyzes network traffic features to classify network flows as either **BENIGN** or **ATTACK** using the CIC-IDS2017 dataset.

## Project Overview

This project uses a fully connected neural network to identify malicious network traffic.

The system includes:
- Data cleaning and preprocessing.
- Handling missing and infinite values.
- Feature scaling and train/test splitting.
- Handling class imbalance using weighted loss.
- Neural network training using PyTorch.
- Model evaluation and decision threshold analysis.
- Saving and loading trained models.
- Predicting network traffic using unseen samples.
- Interactive web interface for uploading and analyzing network traffic CSV files.

## Dataset

**CIC-IDS2017**

The CIC-IDS2017 dataset contains benign network traffic and several types of cyberattacks, including:

- DDoS
- DoS
- PortScan
- Bot
- FTP-Patator
- SSH-Patator
- Web Attacks
- Infiltration

For this project, all non-BENIGN labels are combined into a single **ATTACK** class, making it a binary classification problem.

The original dataset is not included in this repository.

## Model Architecture

The project uses a Fully Connected Neural Network:

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 77 | - |
| Hidden Layer 1 | 128 | ReLU |
| Hidden Layer 2 | 64 | ReLU |
| Hidden Layer 3 | 32 | ReLU |
| Output | 1 | Logit |

The output logit is converted into an attack probability using the sigmoid function during prediction.

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | BCEWithLogitsLoss |
| Batch Size | 2048 |
| Epochs | 5 |
| Train/Test Split | 80/20 |
| Validation Split | 15% of training data |
| Random State | 42 |
| Decision Threshold | 0.7 |
| Device | CUDA (when available) |

Class imbalance is handled using the `pos_weight` parameter in `BCEWithLogitsLoss`.

## Results

Final evaluation on the held-out test set:

| Metric | Score |
|---|---:|
| Accuracy | 98.23% |
| Precision | 91.84% |
| Recall | 98.23% |
| F1 Score | 94.93% |

### Confusion Matrix

| Actual / Predicted | BENIGN | ATTACK |
|---|---:|---:|
| BENIGN | 411,579 | 7,433 |
| ATTACK | 1,507 | 83,641 |

The model achieved a **98.23% attack detection recall**, successfully identifying most malicious network flows in the test set.

The decision threshold was selected through validation threshold analysis.

## Streamlit Web App

The project includes an interactive web interface built with **Streamlit**.

Users can upload network traffic CSV files and analyze them using the trained model without retraining.

### Features

- Upload network traffic CSV files.
- Analyze large CSV files in chunks to reduce memory usage.
- Display total analyzed flows.
- Show detected attacks and benign traffic.
- Calculate the attack rate.
- Visualize prediction statistics using charts.
- View detected attacks sorted by attack probability.
- Filter predictions by BENIGN or ATTACK.
- Display attack probability for each network flow.
- Download the complete prediction results as a CSV file.

### Run the Web App Locally

After installing the dependencies and placing the trained model files inside the `models/` directory, run:

```bash
streamlit run app.py
```

## Project Structure

```text
Network_Intrusion_Detection/
│
├── data/
│   ├── raw/
│   └── README.md
│
├── models/
│   ├── intrusion_detection_model.pth
│   └── preprocessing_artifacts.joblib
│
├── results/
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── main.py
├── app.py
├── test_prediction.py
├── requirements.txt
├── README.md
└── .gitignore
```

The original dataset and generated evaluation results are not included in the repository.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/osamaelsayed102006-cloud/Network_Intrusion_Detection.git
cd Network_Intrusion_Detection
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU support, install the PyTorch version compatible with your CUDA environment using the official PyTorch installation instructions.

## Dataset Setup

Download the CIC-IDS2017 dataset and place its eight CSV files inside:

```text
data/raw/
```

The preprocessing module automatically loads the CSV files from this directory.

## Training and Evaluation

Run the complete pipeline:

```bash
python main.py
```

This will:

1. Load and preprocess the dataset.
2. Train the neural network.
3. Evaluate the trained model.
4. Save the trained model.
5. Save preprocessing artifacts and evaluation results.

## Prediction

To test the saved model on unseen samples, run:

```bash
python test_prediction.py
```

The prediction pipeline loads the trained model and preprocessing artifacts without retraining.

Predictions include:

- Attack probability.
- Binary prediction.
- Predicted class (`BENIGN` or `ATTACK`).

## Saved Outputs

### Models

- `intrusion_detection_model.pth`
- `preprocessing_artifacts.joblib`

### Results

- `confusion_matrix.png`
- `evaluation_results.csv`
- `false_negatives.csv`
- `false_positives.csv`

## Technologies Used

- Python
- PyTorch
- Artificial Neural Networks (ANN)
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit
- Plotly

## Author

**Osama Elsayed**

AI/ML Engineering Student

GitHub: [osamaelsayed102006-cloud](https://github.com/osamaelsayed102006-cloud)