import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ======================================================
# PATHS
# ======================================================

DATASET_FOLDER = "dataset"
MODEL_FOLDER = "models"

os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)


# ======================================================
# LOAD DATASET
# ======================================================

X = []
y = []

print("======================================")
print("        CODA DATASET LOADING")
print("======================================")

for file in sorted(
    os.listdir(DATASET_FOLDER)
):

    if not file.endswith(".csv"):
        continue

    label = file.replace(
        ".csv",
        ""
    )

    csv_path = os.path.join(
        DATASET_FOLDER,
        file
    )

    df = pd.read_csv(
        csv_path,
        header=None
    )

    print(
        f"{label:<10} {len(df)} samples"
    )

    X.extend(
        df.values.tolist()
    )

    y.extend(
        [label] * len(df)
    )


# ======================================================
# DATASET SUMMARY
# ======================================================

print("\n======================================")
print("Dataset Loaded")
print("======================================")

print(
    "Total Samples :",
    len(X)
)

print(
    "Classes       :",
    len(set(y))
)


# ======================================================
# TRAIN / TEST SPLIT
# ======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ======================================================
# TRAIN RANDOM FOREST
# ======================================================

print("\n======================================")
print("Training Random Forest...")
print("======================================")

model = RandomForestClassifier(
    n_estimators=500,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

model.fit(
    X_train,
    y_train
)


# ======================================================
# PREDICTIONS
# ======================================================

predictions = model.predict(
    X_test
)


# ======================================================
# OVERALL ACCURACY
# ======================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n======================================")
print("Overall Accuracy")
print("======================================")

print(
    f"{accuracy * 100:.2f}%"
)


# ======================================================
# CLASSIFICATION REPORT
# ======================================================

print("\n======================================")
print("Per-Letter Performance")
print("======================================")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


# ======================================================
# CONFUSION MATRIX
# ======================================================

classes = sorted(
    set(y)
)

matrix = confusion_matrix(
    y_test,
    predictions,
    labels=classes
)

print("\n======================================")
print("Confusion Matrix")
print("======================================")

print(
    "Classes:"
)

print(
    classes
)

print()

print(
    matrix
)


# ======================================================
# SPECIFIC M / N / T / S CHECK
# ======================================================

print("\n======================================")
print("M / N / T / S CHECK")
print("======================================")

for letter in ["M", "N", "S", "T"]:

    if letter not in classes:
        continue

    index = classes.index(
        letter
    )

    total = matrix[index].sum()

    correct = matrix[index][index]

    if total > 0:

        letter_accuracy = (
            correct / total
        ) * 100

        print(
            f"{letter}: "
            f"{letter_accuracy:.2f}%"
        )


# ======================================================
# SAVE MODEL
# ======================================================

model_path = os.path.join(
    MODEL_FOLDER,
    "coda_model.pkl"
)

joblib.dump(
    model,
    model_path
)

print("\n======================================")
print("Model Saved")
print("======================================")

print(
    model_path
)