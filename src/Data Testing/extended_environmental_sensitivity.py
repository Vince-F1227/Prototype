
import pandas as pd
import joblib

print("\nEXTENDED ENVIRONMENTAL SENSITIVITY ANALYSIS")

# Load datasets
X_train = pd.read_csv("dataset/processed/X_train.csv")
X_test = pd.read_csv("dataset/processed/X_test.csv")
y_test = pd.read_csv("dataset/processed/y_test.csv")["label"]

# Load trained model
model = joblib.load("models/random_forest_model.pkl")

# Generate original predictions
original_predictions = model.predict(X_test)

# Identify which original predictions were correct
original_correct = original_predictions == y_test.to_numpy()

features = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

change_sizes = [0.01, 0.05, 0.10, 0.15]

results = []

print("\nDATA AND MODEL LOADED SUCCESSFULLY")
print(f"Testing records: {len(X_test)}")

print("\nRUNNING SENSITIVITY EXPERIMENTS...")

for feature in features:

    feature_range = (
        X_train[feature].max() - X_train[feature].min()
    )

    for change_size in change_sizes:

        change = feature_range * change_size

        for direction in ["increase", "decrease"]:

            modified_data = X_test.copy()

            if direction == "increase":
                modified_data[feature] += change
            else:
                modified_data[feature] -= change

            # Keep values within the training-data range
            modified_data[feature] = modified_data[feature].clip(
                lower=X_train[feature].min(),
                upper=X_train[feature].max()
            )

            new_predictions = model.predict(modified_data)

            changed = (
                original_predictions != new_predictions
            )

            # Compare changed predictions against actual labels
            changed_correct_to_wrong = (
                original_correct & changed &
                (new_predictions != y_test.to_numpy())
            )

            changed_wrong_to_correct = (
                (~original_correct) & changed &
                (new_predictions == y_test.to_numpy())
            )

            results.append({
                "Feature": feature,
                "Change Size": f"{change_size * 100:.0f}%",
                "Direction": direction,
                "Changed Predictions": int(changed.sum()),
                "Percentage Changed": round(
                    changed.mean() * 100, 2
                ),
                "Correct to Incorrect": int(
                    changed_correct_to_wrong.sum()
                ),
                "Incorrect to Correct": int(
                    changed_wrong_to_correct.sum()
                )
            })

# Display results
results_df = pd.DataFrame(results)

print("\nEXTENDED SENSITIVITY RESULTS")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "reports/extended_environmental_sensitivity.csv",
    index=False
)

print("\nRESULTS SAVED SUCCESSFULLY")
print("Location: reports/extended_environmental_sensitivity.csv")
