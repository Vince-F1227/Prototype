
import pandas as pd

print("\nPOTENTIAL ENVIRONMENTAL FAILURE-RISK ESTIMATION")

# LOAD CROP-SPECIFIC SENSITIVITY RESULTS
print("\nLoading sensitivity results...")

sensitivity = pd.read_csv(
    "reports/crop_specific_sensitivity.csv"
)

transitions = pd.read_csv(
    "reports/crop_prediction_transitions.csv"
)

print("Sensitivity results loaded successfully.")

# CHECK REQUIRED COLUMNS
required_columns = [
    "Feature",
    "Change Size",
    "Direction",
    "Original Crop",
    "Total Records",
    "Changed Predictions",
    "Percentage Changed"
]

for column in required_columns:
    if column not in sensitivity.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

# CALCULATE RISK INDICATORS FOR EACH CROP
risk_results = []

for crop in sorted(sensitivity["Original Crop"].unique()):

    crop_data = sensitivity[
        sensitivity["Original Crop"] == crop
    ]

    average_sensitivity = (
        crop_data["Percentage Changed"].mean()
    )

    maximum_sensitivity = (
        crop_data["Percentage Changed"].max()
    )

    affected_scenarios = (
        crop_data["Changed Predictions"] > 0
    ).sum()

    total_scenarios = len(crop_data)

    # ASSIGN PROVISIONAL RISK CATEGORY
    if average_sensitivity < 5:
        risk_category = "Low"

    elif average_sensitivity < 15:
        risk_category = "Moderate"

    else:
        risk_category = "High"

    risk_results.append({
        "Crop": crop,
        "Average Sensitivity Score (%)": round(
            average_sensitivity, 2
        ),
        "Maximum Sensitivity (%)": round(
            maximum_sensitivity, 2
        ),
        "Affected Scenarios": affected_scenarios,
        "Total Scenarios": total_scenarios,
        "Risk Category": risk_category
    })

# CREATE FINAL RISK TABLE
risk_df = pd.DataFrame(risk_results)

risk_df = risk_df.sort_values(
    "Average Sensitivity Score (%)",
    ascending=False
)

# SAVE RESULTS
risk_df.to_csv(
    "reports/potential_failure_risk.csv",
    index=False
)

# CALCULATE SENSITIVITY AT EACH CHANGE SIZE
change_size_summary = (
    sensitivity.groupby(
        ["Original Crop", "Change Size"]
    )["Percentage Changed"]
    .mean()
    .reset_index()
)

change_size_summary = change_size_summary.rename(
    columns={
        "Original Crop": "Crop",
        "Percentage Changed": "Average Sensitivity (%)"
    }
)

change_size_summary.to_csv(
    "reports/risk_by_change_size.csv",
    index=False
)

# DISPLAY RESULTS
print("\nCROP-SPECIFIC RISK ESTIMATION RESULTS")

print(risk_df.to_string(index=False))

print("\nRESULTS SAVED:")
print("reports/potential_failure_risk.csv")
print("reports/risk_by_change_size.csv")

print("\nRISK ESTIMATION COMPLETED SUCCESSFULLY.")

print(
    "\nNOTE: Risk categories represent model prediction "
    "sensitivity, not actual crop-failure probabilities."
)
