
# ==========================================
# SMARTFERMENT
# INTERACTIVE BIOMASS PREDICTION APP
# ==========================================

import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# 1. PROJECT PATHS

project_folder = Path(__file__).parent

data_path = project_folder / "data" / "fermentation_data.csv"

model_path = project_folder / "models" / "best_model.pkl"


# 2. APPLICATION CONFIGURATION

st.set_page_config(
    page_title="SmartFerment",
    page_icon="🧬",
    layout="wide"
)


# 3. APPLICATION TITLE

st.title("🧬 SmartFerment")

st.subheader(
    "Machine Learning-Based Fermentation Analysis"
)

st.write(
    "Enter fermentation conditions to estimate "
    "microbial biomass production."
)

st.divider()


# 4. LOAD DATASET AND MODEL

@st.cache_data
def load_data():
    return pd.read_csv(data_path)


@st.cache_resource
def load_model():
    return joblib.load(model_path)


try:
    data = load_data()
    model = load_model()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# 5. PREPARE INPUT FEATURES

target = "Biomass (g/L)"

if target not in data.columns:
    st.error(f"Target column '{target}' was not found.")
    st.stop()

data[target] = pd.to_numeric(
    data[target],
    errors="coerce"
)

numeric_data = data.select_dtypes(include="number")

feature_data = numeric_data.drop(
    columns=[target]
)

feature_names = feature_data.columns.tolist()

if not feature_names:
    st.error("No numerical input features were found.")
    st.stop()


# Check that app inputs match model inputs

if hasattr(model, "feature_names_in_"):
    model_features = list(model.feature_names_in_)

    if model_features != feature_names:
        st.error(
            "Input features do not match the trained model. "
            "Please retrain the model using the current dataset."
        )
        st.stop()


# 6. USER INPUT SECTION

st.header("Fermentation Parameters")

st.write(
    "Enter the conditions for which you want "
    "to estimate biomass."
)

user_inputs = {}

columns = st.columns(2)

for index, feature in enumerate(feature_names):

    values = pd.to_numeric(
        feature_data[feature],
        errors="coerce"
    ).dropna()

    if values.empty:
        st.error(f"No valid values for {feature}.")
        st.stop()

    minimum = float(values.min())
    maximum = float(values.max())
    median = float(values.median())

    with columns[index % 2]:

        user_inputs[feature] = st.number_input(
            label=feature,
            value=median,
            format="%.3f",
            key=f"input_{index}"
        )


st.divider()


# 7. PREDICTION BUTTON

if st.button(
    "Predict Biomass",
    type="primary",
    use_container_width=True
):

    input_df = pd.DataFrame(
        [user_inputs],
        columns=feature_names
    )

    # 8. CHECK INPUT RANGES

    warnings = []

    for feature in feature_names:

        values = pd.to_numeric(
            feature_data[feature],
            errors="coerce"
        ).dropna()

        minimum = float(values.min())
        maximum = float(values.max())

        entered_value = user_inputs[feature]

        if entered_value < minimum or entered_value > maximum:

            warnings.append(
                f"{feature}: entered value is outside "
                f"the observed dataset range "
                f"({minimum:.3f} to {maximum:.3f})."
            )

    for warning in warnings:
        st.warning(warning)

    # 9. PREDICT BIOMASS

    try:

        prediction = model.predict(input_df)[0]

        st.success("Prediction completed!")

        st.metric(
            label="Predicted Biomass",
            value=f"{prediction:.3f} g/L"
        )

        st.caption(
            "This is a model-based estimate, "
            "not an experimentally measured value."
        )

    except Exception as error:

        st.error(f"Prediction failed: {error}")


# 10. ABOUT SECTION

st.divider()

st.subheader("About SmartFerment")

st.write(
    """
    SmartFerment uses historical fermentation data
    and a trained machine learning model to estimate
    biomass production from numerical process parameters.

    This prototype does not currently use live sensors
    or control an actual bioreactor.
    """
)

st.info(
    "Predictions should be interpreted within the "
    "limitations of the training dataset."
)
