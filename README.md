# Network Intrusion Detection Using Deep Learning

A binary network intrusion detection system built with PyTorch and Artificial Neural Networks (ANNs). The project analyzes network traffic features to classify network flows as either **BENIGN** or **ATTACK** using the CIC-IDS2017 dataset.

## Project Overview

This project uses a fully connected neural network to detect malicious network traffic.

The system includes:
- Data cleaning and preprocessing.
- Handling missing and infinite values.
- Feature scaling and train/test splitting.
- Handling class imbalance using weighted loss.
- Neural network training using PyTorch.
- Model evaluation and threshold analysis.
- Saving and loading trained models.
- Predicting network traffic using unseen samples.

## Dataset

**CIC-IDS2017**

The dataset contains benign traffic and multiple attack types, including:

- DDoS
- DoS
- PortScan
- Bot
- FTP-Patator
- SSH-Patator
- Web Attacks
- Infiltration

All non-BENIGN labels are combined into a single ATTACK class.

The original dataset is not included in this repository.

## Model Architecture

The project uses a Fully Connected Neural Network:

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 77 | - |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 64 | ReLU |
| Hidden 3 | 32 | ReLU |
| Output | 1 | Sigmoid during prediction |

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

Class imbalance is handled using `pos_weight` in `BCEWithLogitsLoss`.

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

The model achieved a high attack detection recall, identifying 98.23% of attacks in the test set.

The decision threshold was selected through validation threshold analysis.

## Project Structure

```text
Network_Intrusion_Detection/
│
├── data/
│   └── raw/
│
├── models/
│
├── notebooks/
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
├── test_prediction.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd Network_Intrusion_Detection
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For GPU support, install the PyTorch build compatible with your CUDA environment using the official PyTorch installation instructions.

## Dataset Setup

Place the eight CIC-IDS2017 CSV files inside:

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

To test the saved model:

```bash
python test_prediction.py
```

The prediction module loads the trained model and preprocessing artifacts without retraining.

Predictions include:
- Probability
- Binary prediction
- Predicted class (BENIGN / ATTACK)

## Saved Outputs

The project generates:

**models/**
- `intrusion_detection_model.pth`
- `preprocessing_artifacts.joblib`

**results/**
- `confusion_matrix.png`
- `evaluation_results.csv`
- `false_negatives.csv`
- `false_positives.csv`

## Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib

## Author

**Osama Elsayed**

AI/ML Engineering Student