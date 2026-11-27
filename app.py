
import streamlit as st
import pandas as pd
import joblib
import shap
from lime.lime_tabular import LimeTabularExplainer

# Page configuration
st.set_page_config(
    page_title="Prototype",
    layout="centered"
)

# Load models
@st.cache_resource
def load_model():
    model = joblib.load("models/random_forest_model.pkl")
    encoder = joblib.load("dataset/processed/label_encoder.pkl")
    X_train = pd.read_csv("dataset/processed/X_train.csv")
    explainer = shap.TreeExplainer(model)

    return model, encoder, X_train, explainer

model, encoder, X_train, explainer = load_model()

# Application title
st.title("Crop Suitability Predictor Prototype")

st.write(
    "Enter your environmental conditions below to receive a crop prediction from the Random Forest model."
)






# Input form
with st.form("crop_input_form"):

    st.subheader("Environmental Conditions")

    col1, col2 = st.columns(2)

    with col1:
        nitrogen = st.number_input(
            "Nitrogen (N)",
            min_value=0.0,
            value=90.0
        )

        phosphorus = st.number_input(
            "Phosphorus (P)",
            min_value=0.0,
            value=42.0
        )

        potassium = st.number_input(
            "Potassium (K)",
            min_value=0.0,
            value=43.0
        )

        temperature = st.number_input(
            "Temperature (°C)",
            value=25.0
        )

    with col2:
        humidity = st.number_input(
            "Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=80.0
        )

        ph = st.number_input(
            "Soil pH",
            min_value=0.0,
            max_value=14.0,
            value=6.5
        )

        rainfall = st.number_input(
            "Rainfall (mm)",
            min_value=0.0,
            value=180.0
        )

    predict_button = st.form_submit_button(
        "Predict Suitable Crop"
    )






# Prediction
if predict_button:
    input_data = pd.DataFrame(
        [[
            nitrogen,
            phosphorus,
            potassium,
            temperature,
            humidity,
            ph,
            rainfall
        ]],
        columns=[
            "N",
            "P",
            "K",
            "temperature",
            "humidity",
            "ph",
            "rainfall"
        ]
    )

    prediction = model.predict(input_data)[0]

    predicted_crop = encoder.inverse_transform(
        [prediction]
    )[0]

    
    st.success("Prediction completed!")






    # RESULTS LAYOUT
    result_col1, result_col2 = st.columns(2)

    # PREDICTED CROP
    with result_col1:
        st.subheader("Predicted Crop")
        st.markdown(
            f"## 🌾 {predicted_crop.capitalize()}"
        )






    # ENVIRONMENTAL SENSITIVITY ANALYSIS
    original_input = input_data.copy()

    feature_min = X_train.min()
    feature_max = X_train.max()

    outside_range = []

    for feature in X_train.columns:
        value = original_input.iloc[0][feature]

        if value < feature_min[feature] or value > feature_max[feature]:
            outside_range.append(feature)

    # Sensitivity experiment settings
    change_sizes = [1, 5, 10, 15]
    directions = [1, -1]

    total_experiments = 0
    changed_predictions = 0

    for feature in X_train.columns:

        feature_range = (
            feature_max[feature] - feature_min[feature]
        )

        for change_size in change_sizes:

            adjustment = feature_range * (change_size / 100)

            for direction in directions:

                modified_input = original_input.copy()

                new_value = (
                    original_input.iloc[0][feature]
                    + (adjustment * direction)
                )

                new_value = max(
                    feature_min[feature],
                    min(new_value, feature_max[feature])
                )

                modified_input.loc[0, feature] = new_value

                modified_prediction = model.predict(
                    modified_input
                )[0]

                total_experiments += 1

                if modified_prediction != prediction:
                    changed_predictions += 1

    sensitivity_score = (
        changed_predictions / total_experiments
    ) * 100

    # Determine sensitivity category
    if sensitivity_score < 5:
        category = "Lower sensitivity"
        description = (
            "The prediction changed relatively infrequently under the tested environmental adjustments."
        )

    elif sensitivity_score < 15:
        category = "Moderate sensitivity"
        description = (
            "The prediction changed in a noticeable proportion of the tested environmental adjustments."
        )

    else:
        category = "Higher sensitivity"
        description = (
            "The prediction changed frequently under the tested environmental adjustments."
        )

    # ENVIRONMENTAL SENSITIVITY
    with result_col2:
        st.subheader("Environmental Sensitivity")
        st.markdown(
            f"## {sensitivity_score:.2f}%"
        )
        st.write(category)

    # COMBINED EXPLANATION UNDERNEATH
    st.divider()
    st.subheader("Prediction Summary")

    st.write(
        f"The Random Forest model predicts "
        f"**{predicted_crop.capitalize()}** as the suitable crop "
        f"for the environmental conditions provided. "
        f"The environmental sensitivity score is "
        f"**{sensitivity_score:.2f}%**, meaning that the model "
        f"changed its original prediction in "
        f"**{changed_predictions} out of {total_experiments}** "
        f"tested environmental adjustment scenarios. "
        f"This indicates {category.lower()}."
    )

    if outside_range:
        st.warning(
            "Some entered values are outside the ranges seen during model training: "
            + ", ".join(outside_range)
            + ". The prediction and sensitivity estimate may be less reliable."
        )






    # SHAP EXPLANATION
    st.divider()
    st.subheader("SHAP Explanation")

    # Calculate SHAP values for the user's input
    shap_values = explainer.shap_values(input_data)

    # Get the predicted crop's class index
    predicted_class_index = int(prediction)

    # Extract SHAP values for the predicted crop
    crop_shap_values = shap_values[
        0, :, predicted_class_index
    ]

    # Create a DataFrame for feature contributions
    shap_results = pd.DataFrame({
        "Environmental Feature": input_data.columns,
        "SHAP Contribution": crop_shap_values
    })

    # Sort features by their contribution
    shap_results["Absolute Contribution"] = (
        shap_results["SHAP Contribution"].abs()
    )

    shap_results = shap_results.sort_values(
        by="Absolute Contribution",
        ascending=False
    )

    # Display feature contributions
    st.bar_chart(
        shap_results.set_index(
            "Environmental Feature"
        )["SHAP Contribution"]
    )






    # LIME EXPLANATION
    st.divider()
    st.subheader("LIME Explanation")

    # Create LIME explainer
    lime_explainer = LimeTabularExplainer(
        training_data=X_train.values,
        feature_names=X_train.columns.tolist(),
        class_names=encoder.classes_.tolist(),
        mode="classification",
        discretize_continuous=True
    )

    # Generate explanation for the user's input
    lime_explanation = lime_explainer.explain_instance(
        data_row=input_data.iloc[0].values,
        predict_fn=lambda x: model.predict_proba(
            pd.DataFrame(x, columns=X_train.columns)
        ),
        num_features=7,
        top_labels=1
    )

    # Extract explanation for the predicted crop
    lime_results = lime_explanation.as_list(
        label=predicted_class_index
    )

    # Convert results into a DataFrame
    lime_df = pd.DataFrame(
        lime_results,
        columns=["Environmental Condition", "Contribution"]
    )

    # Sort by contribution strength
    lime_df["Absolute Contribution"] = (
        lime_df["Contribution"].abs()
    )

    lime_df = lime_df.sort_values(
        by="Absolute Contribution",
        ascending=False
    )

    # Display LIME results
    st.bar_chart(
        lime_df.set_index(
            "Environmental Condition"
        )["Contribution"]
    )

