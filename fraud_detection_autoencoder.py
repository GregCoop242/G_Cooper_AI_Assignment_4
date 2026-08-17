"""
Fraud Detection using PyOD AutoEncoder
========================================

This script builds and trains an unsupervised deep learning model (AutoEncoder,
via the PyOD library) to detect fraudulent credit card transactions.

The AutoEncoder learns to compress and reconstruct "normal" transaction
patterns. When it is later asked to reconstruct a transaction that looks
very different from what it learned, the reconstruction error is high.
That reconstruction error is used as the anomaly score: the higher the
error, the more likely the transaction is fraudulent.

Dataset
-------
This script is written for the Kaggle "Credit Card Fraud Detection" dataset:
    https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Download creditcard.csv from Kaggle and place it in the same folder as this
script (or update DATA_PATH below) before running.

The dataset contains 284,807 transactions made by European cardholders in
September 2013, with 492 frauds. Features V1-V28 are the result of a PCA
transformation done by the dataset authors to protect confidentiality;
Time and Amount are the only two features not transformed. Class is the
target: 1 = fraud, 0 = normal transaction.

Author: Gregory
Course: MSCS - Deep Learning / Fraud Detection Assignment
"""

import os
import time as timer

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from pyod.models.auto_encoder import AutoEncoder

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_PATH = "creditcard.csv"      # Path to the Kaggle dataset
CONTAMINATION = 0.0017            # Roughly the known fraud rate in this dataset (~0.17%)
RANDOM_STATE = 42
TEST_SIZE = 0.3
OUTPUT_DIR = "output"


def load_data(path: str) -> pd.DataFrame:
    """Load the credit card transactions dataset from a CSV file."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find '{path}'. Download creditcard.csv from Kaggle "
            "(https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and "
            "place it in this folder, or update DATA_PATH."
        )
    df = pd.read_csv(path)
    print(f"Loaded dataset with shape: {df.shape}")
    print(f"Fraud cases: {df['Class'].sum()} "
          f"({df['Class'].mean() * 100:.3f}% of all transactions)")
    return df


def preprocess_data(df: pd.DataFrame):
    """
    Scale the Amount and Time columns and split the data into train/test sets.

    The V1-V28 columns are already PCA-transformed and roughly on the same
    scale, so only Amount and Time need explicit scaling before they are fed
    into the neural network.
    """
    df = df.copy()

    scaler = StandardScaler()
    df["scaled_amount"] = scaler.fit_transform(df["Amount"].values.reshape(-1, 1))
    df["scaled_time"] = scaler.fit_transform(df["Time"].values.reshape(-1, 1))
    df = df.drop(["Amount", "Time"], axis=1)

    X = df.drop("Class", axis=1)
    y = df["Class"]

    # Stratify keeps the fraud/normal ratio consistent across train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    print(f"Training set: {X_train.shape[0]} transactions "
          f"({y_train.sum()} fraud)")
    print(f"Test set: {X_test.shape[0]} transactions "
          f"({y_test.sum()} fraud)")

    return X_train, X_test, y_train, y_test


def build_and_train_model(X_train: pd.DataFrame) -> AutoEncoder:
    """
    Build and train a PyOD AutoEncoder.

    The encoder compresses the input down through progressively smaller
    hidden layers, and the decoder mirrors that structure back up to the
    original input size. Training minimizes reconstruction error on the
    (mostly normal) training data, so the model becomes good at
    reconstructing normal transactions and comparatively bad at
    reconstructing fraudulent ones.
    """
    n_features = X_train.shape[1]

    model = AutoEncoder(
        hidden_neuron_list=[n_features, 16, 8, 16, n_features],
        contamination=CONTAMINATION,
        epoch_num=30,
        batch_size=64,
        lr=1e-3,
        random_state=RANDOM_STATE,
    )

    print("\nTraining AutoEncoder...")
    start = timer.time()
    model.fit(X_train)
    elapsed = timer.time() - start
    print(f"Training complete in {elapsed:.1f} seconds")

    return model


def evaluate_model(model: AutoEncoder, X_test: pd.DataFrame, y_test: pd.Series):
    """
    Score the test set and report standard anomaly-detection metrics.

    decision_function() returns the reconstruction-error-based anomaly
    score for each transaction; predict() applies the model's learned
    threshold (based on `contamination`) to output 0/1 labels.
    """
    y_scores = model.decision_function(X_test)
    y_pred = model.predict(X_test)

    auc = roc_auc_score(y_test, y_scores)
    print(f"\nROC AUC score: {auc:.4f}")

    print("\nClassification report:")
    print(classification_report(
        y_test, y_pred, target_names=["Normal", "Fraud"], zero_division=0
    ))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:")
    print(cm)

    return y_scores, y_pred, cm


def plot_results(y_test, y_scores, y_pred, cm, output_dir: str):
    """Generate and save plots that summarize model performance."""
    os.makedirs(output_dir, exist_ok=True)

    # Reconstruction error / anomaly score distribution, normal vs fraud
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(y_scores[y_test == 0], bins=50, alpha=0.6, label="Normal", density=True)
    ax.hist(y_scores[y_test == 1], bins=50, alpha=0.6, label="Fraud", density=True)
    ax.set_xlabel("Anomaly score (reconstruction error)")
    ax.set_ylabel("Density")
    ax.set_title("AutoEncoder Anomaly Score Distribution")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "anomaly_score_distribution.png"), dpi=150)
    plt.close(fig)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(5, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Fraud"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    print(f"\nPlots saved to '{output_dir}/'")


def main():
    print("=" * 70)
    print("Fraud Detection using PyOD AutoEncoder")
    print("=" * 70)

    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test = preprocess_data(df)
    model = build_and_train_model(X_train)
    y_scores, y_pred, cm = evaluate_model(model, X_test, y_test)
    plot_results(y_test, y_scores, y_pred, cm, OUTPUT_DIR)

    print("\nDone.")


if __name__ == "__main__":
    main()
