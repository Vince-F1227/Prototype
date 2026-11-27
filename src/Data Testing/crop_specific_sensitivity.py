
import pandas as pd
import numpy as np
import joblib

print("\nCROP-SPECIFIC ENVIRONMENTAL SENSITIVITY ANALYSIS")

# LOAD DATA
print("\nLoading datasets and model...")

X_train = pd.read_csv(
    "dataset/processed/X_train.csv"
)

X_test = pd.read_csv(
    "dataset/processed/X_test.csv"
)

model = joblib.load("models/random_forest_model.pkl")

encoder = joblib.load(
    "dataset/processed/label_encoder.pkl"
)

print("Data and model loaded successfully.")

# ORIGINAL PREDICTIONS
original_predictions = model.predict(X_test)

crop_names = encoder.inverse_transform(
    original_predictions.astype(int)
)

# EXPERIMENT SETTINGS
change_sizes = [1, 5, 10, 15]

features = X_test.columns

summary_results = []
transition_results = []

# ANALYSE EACH ENVIRONMENTAL FEATURE
for feature in features:

    feature_min = X_train[feature].min()
    feature_max = X_train[feature].max()
    feature_range = feature_max - feature_min

    for change_size in change_sizes:

        for direction in ["increase", "decrease"]:

            modified_data = X_test.copy()

            change_amount = (
                feature_range * (change_size / 100)
            )

            if direction == "increase":
                modified_data[feature] += change_amount
            else:
                modified_data[feature] -= change_amount

            modified_data[feature] = modified_data[
                feature
            ].clip(feature_min, feature_max)

            new_predictions = model.predict(modified_data)

            new_crop_names = encoder.inverse_transform(
                new_predictions.astype(int)
            )

            # COMPARE ORIGINAL AND NEW PREDICTIONS
            results = pd.DataFrame({
                "Original Crop": crop_names,
                "New Crop": new_crop_names
            })

            results["Changed"] = (
                results["Original Crop"] != results["New Crop"]
            )

            # GROUP RESULTS BY ORIGINAL CROP
            for crop in sorted(results["Original Crop"].unique()):

                crop_records = results[
                    results["Original Crop"] == crop
                ]

                total_records = len(crop_records)

                changed_records = crop_records[
                    crop_records["Changed"]
                ]

                changed_count = len(changed_records)

                percentage_changed = (
                    changed_count / total_records
                ) * 100

                summary_results.append({
                    "Feature": feature,
                    "Change Size": f"{change_size}%",
                    "Direction": direction,
                    "Original Crop": crop,
                    "Total Records": total_records,
                    "Changed Predictions": changed_count,
                    "Percentage Changed": round(
                        percentage_changed, 2
                    )
                })

                # RECORD WHICH ALTERNATIVE CROPS WERE PREDICTED
                if not changed_records.empty:

                    transitions = (
                        changed_records.groupby(
                            ["Original Crop", "New Crop"]
                        )
                        .size()
                        .reset_index(name="Number of Records")
                    )

                    for _, row in transitions.iterrows():

                        transition_results.append({
                            "Feature": feature,
                            "Change Size": f"{change_size}%",
                            "Direction": direction,
                            "Original Crop": row["Original Crop"],
                            "New Crop": row["New Crop"],
                            "Number of Records": row[
                                "Number of Records"
                            ]
                        })


# SAVE RESULTS
summary_df = pd.DataFrame(summary_results)
transitions_df = pd.DataFrame(transition_results)

summary_df.to_csv(
    "reports/crop_specific_sensitivity.csv",
    index=False
)

transitions_df.to_csv(
    "reports/crop_prediction_transitions.csv",
    index=False
)

print("\nANALYSIS COMPLETED")

print("\nCROP-SPECIFIC RESULTS SAVED:")
print("reports/crop_specific_sensitivity.csv")
print("reports/crop_prediction_transitions.csv")

# DISPLAY MOST SENSITIVE CROPS
print("\nTOP 10 MOST SENSITIVE CROP SCENARIOS")

top_results = summary_df.sort_values(
    "Percentage Changed",
    ascending=False
).head(10)

print(top_results.to_string(index=False))

print("\nCROP-SPECIFIC ANALYSIS COMPLETED SUCCESSFULLY.")
