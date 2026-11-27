
import pandas as pd
import joblib

print("\nENVIRONMENTAL SENSITIVITY ANALYSIS")

# Load the testing and training data
X_test = pd.read_csv("dataset/processed/X_test.csv")
X_train = pd.read_csv("dataset/processed/X_train.csv")

# Load the trained Random Forest model
model = joblib.load("models/random_forest_model.pkl")

print("\nDATA AND MODEL LOADED SUCCESSFULLY")
print(f"Testing records: {len(X_test)}")

# Generate original predictions
original_predictions = model.predict(X_test)

# Environmental features to investigate
features = [
    "N",
    "P",
    "K",
    "temperature",
    "humidity",
    "ph",
    "rainfall"
]

# Store sensitivity results
results = []

# Test each environmental feature individually
for feature in features:

    # Calculate the feature's training-data range
    feature_range = (
        X_train[feature].max() - X_train[feature].min()
    )

    # Calculate the size of the change
    change = feature_range * 0.05

    for direction in ["increase", "decrease"]:

        modified_data = X_test.copy()

        if direction == "increase":
            modified_data[feature] = (
                modified_data[feature] + change
            )
        else:
            modified_data[feature] = (
                modified_data[feature] - change
            )

        # Keep modified values within the training-data range
        modified_data[feature] = modified_data[feature].clip(
            lower=X_train[feature].min(),
            upper=X_train[feature].max()
        )

        # Generate new predictions
        new_predictions = model.predict(modified_data)

        # Count changed predictions
        changed = (
            original_predictions != new_predictions
        ).sum()

        percentage = (changed / len(X_test)) * 100

        results.append({
            "Feature": feature,
            "Direction": direction,
            "Changed Predictions": changed,
            "Total Records": len(X_test),
            "Percentage Changed": round(percentage, 2)
        })

        print(f"\n{feature.upper()} - {direction.upper()}")
        print(f"Changed predictions: {changed}")
        print(f"Percentage changed: {percentage:.2f}%")

# Create results table
results_df = pd.DataFrame(results)

print("\nSENSITIVITY ANALYSIS SUMMARY")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "reports/environmental_sensitivity_results.csv",
    index=False
)

print("\nRESULTS SAVED SUCCESSFULLY")
