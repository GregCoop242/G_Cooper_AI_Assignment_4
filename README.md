# G_Cooper_AI_Assignment_4

# Fraud Detection with PyOD AutoEncoder

This project trains an unsupervised AutoEncoder (via [PyOD](https://pyod.readthedocs.io/))
to detect fraudulent credit card transactions by reconstruction error.

## Files

- `fraud_detection_autoencoder.py` – main script: loads data, preprocesses it,
  builds/trains the AutoEncoder, evaluates it, and saves plots
- `requirements.txt` – manifest of pinned Python dependencies
- `output/` – generated after running: anomaly score distribution and
  confusion matrix plots

## Dataset

Download the Kaggle "Credit Card Fraud Detection" dataset:
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place `creditcard.csv` in this same folder (or update `DATA_PATH` in the
script) before running.

## Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python fraud_detection_autoencoder.py
```

The script prints dataset stats, training progress, ROC AUC, a classification
report, and a confusion matrix to the console, and saves two plots to
`output/`:

- `anomaly_score_distribution.png` – histogram of reconstruction error for
  normal vs. fraudulent transactions
- `confusion_matrix.png` – confusion matrix at the model's chosen threshold

## How it works

1. **Preprocessing** – `Amount` and `Time` are standardized (the `V1`-`V28`
   columns are already PCA-transformed by the dataset authors and don't need
   rescaling). Data is split into train/test sets, stratified by class.
2. **Model** – A PyOD `AutoEncoder` with a symmetric hidden-layer structure
   (`[n_features, 16, 8, 16, n_features]`) is trained only to reconstruct its
   input. Because fraud is rare, the network mostly learns what "normal"
   transactions look like.
3. **Scoring** – For each test transaction, the reconstruction error becomes
   its anomaly score. Transactions the model reconstructs poorly (high error)
   are flagged as likely fraud. The `contamination` parameter tells PyOD what
   fraction of the data to treat as anomalies when converting scores into
   hard 0/1 labels.
4. **Evaluation** – ROC AUC, precision/recall/F1, and a confusion matrix
   summarize how well the anomaly scores separate fraud from normal activity.
