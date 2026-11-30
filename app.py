from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Bike Rental Demand Prediction",
    page_icon="🚲",
    layout="centered"
)

st.title("🚲 Bike Rental Demand Prediction")
st.write(
    "Enter the time, weather and calendar details to estimate the number "
    "of bikes required."
)

MODEL_PATH = Path(__file__).parent / "bike_rental_model.pkl"


@st.cache_resource
def load_model_bundle(path):
    bundle = joblib.load(path)
    required_keys = {"model", "encoder", "feature_columns", "categorical_columns"}
    missing = required_keys.difference(bundle.keys())
    if missing:
        raise ValueError(f"The saved model file is missing these keys: {sorted(missing)}")
    return bundle


if not MODEL_PATH.exists():
    st.error(
        "Model file not found. Put bike_rental_model.pkl in the same folder "
        "as app.py. Create it by running the final save-model cell in your "
        "training notebook."
    )
    st.stop()

try:
    saved = load_model_bundle(MODEL_PATH)
    model = saved["model"]
    encoder = saved["encoder"]
    feature_columns = saved["feature_columns"]
    cat_col = saved["categorical_columns"]
except Exception as exc:
    st.error(f"Could not load the saved model: {exc}")
    st.stop()

# The model was trained with normalized Bike Sharing dataset values:
# temperature / 41, humidity / 100, and windspeed / 67.
st.subheader("Enter prediction details")

with st.form("bike_prediction_form"):
    year_label = st.selectbox(
        "Dataset year",
        options=["2011", "2012"],
        index=1,
        help="The training dataset encodes 2011 as 0 and 2012 as 1."
    )
    col1, col2 = st.columns(2)
    with col1:
        month = st.selectbox("Month", list(range(1, 13)), index=7)
        hour = st.selectbox("Hour (24-hour format)", list(range(24)), index=11)
        weekday = st.selectbox(
            "Weekday (dataset code)",
            list(range(7)),
            index=4,
            help="Choose the dataset weekday code from 0 to 6."
        )
    with col2:
        temperature_c = st.number_input(
            "Temperature (°C)", min_value=0.0, max_value=41.0,
            value=20.5, step=0.5
        )
        humidity_percent = st.number_input(
            "Humidity (%)", min_value=0.0, max_value=100.0,
            value=53.0, step=1.0
        )
        windspeed_kmh = st.number_input(
            "Windspeed (km/h)", min_value=0.0, max_value=67.0,
            value=21.4, step=0.5
        )

    # Use categories from the fitted encoder, so text values match training.
    season = st.selectbox("Season", options=encoder.categories_[0].tolist())
    holiday = st.selectbox("Holiday", options=encoder.categories_[1].tolist())
    workingday = st.selectbox(
        "Working day", options=encoder.categories_[2].tolist()
    )
    weathersit = st.selectbox(
        "Weather situation", options=encoder.categories_[3].tolist()
    )

    submitted = st.form_submit_button(
        "Predict Bike Rentals",
        type="primary",
        use_container_width=True
    )

if submitted:
    # Convert real-world units back to the normalized values used in training.
    user_data = pd.DataFrame([{
        "year": 0 if year_label == "2011" else 1,
        "month": month,
        "hour": hour,
        "weekday": weekday,
        "temp": temperature_c / 41.0,
        "humidity": humidity_percent / 100.0,
        "windspeed": windspeed_kmh / 67.0,
        "season": season,
        "holiday": holiday,
        "workingday": workingday,
        "weathersit": weathersit
    }])

    try:
        encoded = encoder.transform(user_data[cat_col])
        if hasattr(encoded, "toarray"):
            encoded = encoded.toarray()

        encoded_df = pd.DataFrame(
            encoded,
            columns=encoder.get_feature_names_out(cat_col),
            index=user_data.index
        )

        input_data = user_data.drop(columns=cat_col).join(encoded_df)
        input_data = input_data.reindex(columns=feature_columns)

        if input_data.isnull().any().any():
            missing_features = input_data.columns[input_data.isnull().any()].tolist()
            raise ValueError(
                "Some model features could not be prepared: "
                + ", ".join(missing_features)
            )

        input_data = input_data.apply(pd.to_numeric)
        prediction = max(0, int(round(float(model.predict(input_data)[0]))))

        st.success("Prediction completed!")
        st.metric("Estimated bike rentals", f"{prediction:,} bikes")
        st.caption(
            "This is a machine-learning estimate based on the patterns in "
            "the historical training dataset, not a guaranteed count."
        )
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with st.expander("About this model"):
    st.write(
        "The app loads the trained model and its fitted One-Hot Encoder from "
        "`bike_rental_model.pkl`. It does not train the model again."
    )
    st.write("Expected model input columns:")
    st.code("\n".join(feature_columns))
