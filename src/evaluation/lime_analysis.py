import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

print("\nRANDOM FOREST LIME ANALYSIS")

# Load datasets
print("\nLoading datasets...")

X_train = pd.read_csv("dataset/processed/X_train.csv")
X_test = pd.read_csv("dataset/processed/X_test.csv")

y_test = pd.read_csv(
    "dataset/processed/y_test.csv"
).values.ravel()

# Load model and label encoder
print("\nLoading Random Forest model...")

model = joblib.load("models/random_forest_model.pkl")
encoder = joblib.load("dataset/processed/label_encoder.pkl")

print("Model and datasets loaded successfully.")

# Create LIME explainer
print("\nCreating LIME explainer...")

explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=X_train.columns.tolist(),
    class_names=encoder.classes_.tolist(),
    mode="classification",
    discretize_continuous=True,
    random_state=42
)

# Select one unseen test record
sample_index = 0
sample = X_test.iloc[sample_index].values

# Generate prediction
prediction = model.predict([sample])[0]
actual = y_test[sample_index]

predicted_crop = encoder.inverse_transform([prediction])[0]
actual_crop = encoder.inverse_transform([actual])[0]

print("\nSELECTED TEST RECORD ")
print("Record number:", sample_index)
print("Actual crop:", actual_crop)
print("Predicted crop:", predicted_crop)

# Generate LIME explanation
print("\nGenerating LIME explanation...")

explanation = explainer.explain_instance(
    data_row=sample,
    predict_fn=model.predict_proba,
    num_features=7,
    top_labels=1
)

# Display explanation
print("\nLIME FEATURE CONTRIBUTIONS")

for feature, contribution in explanation.as_list(
    label=prediction
):
    print(f"{feature}: {contribution:.4f}")

# Save explanation as HTML
explanation.save_to_file(
    "reports/lime_explanation.html"
)

# Save explanation as PNG
fig = explanation.as_pyplot_figure(
    label=prediction
)

fig.tight_layout()

fig.savefig(
    "reports/lime_explanation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# Save numerical results
lime_results = pd.DataFrame(
    explanation.as_list(label=prediction),
    columns=["Feature", "LIME Contribution"]
)

lime_results.to_csv(
    "reports/lime_explanation.csv",
    index=False
)

print("\nLIME ANALYSIS COMPLETED SUCCESSFULLY.")

print("\nReports saved:")
print("reports/lime_explanation.html")
print("reports/lime_explanation.png")
print("reports/lime_explanation.csv")
