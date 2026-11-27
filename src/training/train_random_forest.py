
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

print("\nRANDOM FOREST MODEL TRAINING")

# LOAD TRAINING DATA
X_train = pd.read_csv(
    "dataset/processed/X_train.csv"
)

y_train = pd.read_csv(
    "dataset/processed/y_train.csv"
)

y_train = y_train["label"]

print("\nTRAINING DATA LOADED")
print("Training records:", len(X_train))
print("Number of features:", X_train.shape[1])

# CREATE RANDOM FOREST MODEL
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

print("\nTRAINING RANDOM FOREST MODEL...")

# TRAIN MODEL
model.fit(X_train, y_train)

train_predictions = model.predict(X_train)

train_accuracy = accuracy_score(y_train, train_predictions)

print("\nTRAINING ACCURACY")
print(f"Accuracy: {train_accuracy * 100:.2f}%")

print("\nMODEL TRAINING COMPLETED")

# SAVE TRAINED MODEL
joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\nMODEL SAVED SUCCESSFULLY")
print("Location: models/random_forest_model.pkl")
