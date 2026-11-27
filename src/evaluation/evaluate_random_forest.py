
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

print("\nRANDOM FOREST MODEL EVALUATION")

# LOAD TESTING DATA
X_test = pd.read_csv(
    "dataset/processed/X_test.csv"
)

y_test = pd.read_csv(
    "dataset/processed/y_test.csv"
)["label"]

print("\nTESTING DATA LOADED")
print("Testing records:", len(X_test))

# LOAD TRAINED MODEL
model = joblib.load(
    "models/random_forest_model.pkl"
)

print("\nRANDOM FOREST MODEL LOADED SUCCESSFULLY")

# GENERATE PREDICTIONS
predictions = model.predict(X_test)

print("\nPREDICTIONS GENERATED SUCCESSFULLY")

# CALCULATE ACCURACY
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL ACCURACY")
print(f"Accuracy: {accuracy * 100:.2f}%")

# GENERATE CLASSIFICATION REPORT
encoder = joblib.load(
    "dataset/processed/label_encoder.pkl"
)

crop_names = encoder.classes_

report = classification_report(
    y_test,
    predictions,
    labels=range(len(crop_names)),
    target_names=crop_names,
    zero_division=0
)

print("\nCLASSIFICATION REPORT")
print(report)

# GENERATE CONFUSION MATRIX
matrix = confusion_matrix(
    y_test,
    predictions,
    labels=range(len(crop_names))
)

print("\nCONFUSION MATRIX")
print(matrix)

# SAVE CONFUSION MATRIX
matrix_df = pd.DataFrame(
    matrix,
    index=crop_names,
    columns=crop_names
)

matrix_df.to_csv(
    "reports/confusion_matrix.csv"
)

# SAVE CLASSIFICATION REPORT
with open(
    "reports/classification_report.txt",
    "w"
) as file:
    file.write(f"Accuracy: {accuracy * 100:.2f}%\n\n")
    file.write(report)

print("\nEVALUATION RESULTS SAVED SUCCESSFULLY")
