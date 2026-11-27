
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

print("\nRANDOM FOREST 5-FOLD CROSS-VALIDATION")

# Load training data
X_train = pd.read_csv("dataset/processed/X_train.csv")
y_train = pd.read_csv("dataset/processed/y_train.csv")["label"]

print("\nTRAINING DATA LOADED")
print(f"Training records: {len(X_train)}")

# Configure Random Forest
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Configure 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Perform cross-validation
print("\nPERFORMING CROSS-VALIDATION...")

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1
)

# Display results
print("\nCROSS-VALIDATION RESULTS")

for i, score in enumerate(scores, start=1):
    print(f"Fold {i}: {score * 100:.2f}%")

print("\nAVERAGE ACCURACY")
print(f"{scores.mean() * 100:.2f}%")

print("\nSTANDARD DEVIATION")
print(f"{scores.std() * 100:.2f}%")

print("\nCROSS-VALIDATION COMPLETED")
