
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

print("\nRANDOM FOREST SHAP ANALYSIS")

# LOAD DATASETS
print("\nLoading datasets...")

X_train = pd.read_csv(
    "dataset/processed/X_train.csv"
)

X_test = pd.read_csv(
    "dataset/processed/X_test.csv"
)

# LOAD MODEL
print("\nLoading Random Forest model...")

model = joblib.load(
    "models/random_forest_model.pkl"
)

print("Model and datasets loaded successfully.")

# CREATE SHAP EXPLAINER
print("\nCreating SHAP explainer...")

explainer = shap.TreeExplainer(model)

# SELECT TEST RECORDS
sample_data = X_test.sample(
    n=min(100, len(X_test)),
    random_state=42
)

# CALCULATE SHAP VALUES
print("\nCalculating SHAP values...")

shap_values = explainer.shap_values(sample_data)

print("SHAP values calculated successfully.")

# HANDLE MULTI-CLASS OUTPUT
if isinstance(shap_values, list):

    shap_values_array = np.stack(
        shap_values,
        axis=-1
    )

else:

    shap_values_array = np.asarray(shap_values)

print("\nSHAP OUTPUT CHECK ")

print("SHAP version:", shap.__version__)
print("SHAP values shape:", shap_values_array.shape)
print("Sample data shape:", sample_data.shape)

# Check the SHAP values for blackgram
encoder = joblib.load("dataset/processed/label_encoder.pkl")
blackgram_index = int(encoder.transform(["blackgram"])[0])

blackgram_shap = shap_values_array[:, :, blackgram_index]

print("\nBLACKGRAM SHAP VALUES (FIRST 5 RECORDS)")

shap_output = pd.DataFrame(
    blackgram_shap[:5],
    columns=sample_data.columns
)

print(shap_output.to_string(index=False))

print("\nFEATURE VALUES (FIRST 5 RECORDS)")
print(sample_data.head().to_string(index=False))

print("\nEND OF SHAP OUTPUT CHECK")

# CALCULATE FEATURE IMPORTANCE
mean_shap_values = np.abs(
    shap_values_array
).mean(axis=(0, 2))

feature_importance = pd.DataFrame({
    "Feature": sample_data.columns,
    "Mean Absolute SHAP Value": mean_shap_values
})

feature_importance = feature_importance.sort_values(
    "Mean Absolute SHAP Value",
    ascending=False
)

# SAVE FEATURE IMPORTANCE
feature_importance.to_csv(
    "reports/shap_feature_importance.csv",
    index=False
)

print("\nSHAP FEATURE IMPORTANCE")
print(feature_importance.to_string(index=False))

# GENERATE FEATURE IMPORTANCE GRAPH
plt.figure(figsize=(10, 6))

plt.barh(
    feature_importance["Feature"],
    feature_importance["Mean Absolute SHAP Value"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Environmental Features")
plt.title("Random Forest SHAP Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    "reports/shap_feature_importance.png",
    dpi=300
)

plt.show()

# GENERATE SHAP BEESWARM PLOT
print("\nGenerating SHAP beeswarm plot...")

# MULTI-CLASS EXPLANATION:
# Average absolute SHAP values across crop classes
# to show overall feature impact.

# BLACKGRAM SHAP BEESWARM

blackgram_index = int(encoder.transform(["blackgram"])[0])

blackgram_shap_values = shap_values_array[:, :, blackgram_index]

plt.figure()

shap.summary_plot(
    blackgram_shap_values,
    sample_data,
    feature_names=sample_data.columns,
    show=False
)

plt.title("SHAP Beeswarm Plot - Blackgram")
plt.tight_layout()

plt.savefig(
    "reports/shap_beeswarm_blackgram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nBlackgram SHAP beeswarm saved successfully.")