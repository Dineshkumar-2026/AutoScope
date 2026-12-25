"""
AutoScope - Car Price Prediction Engine

XGBoost prediction with trained categorical
feature alignment and input validation.
"""

import numpy as np
import pandas as pd

from src.model_loader import (
    load_xgboost_model,
    load_xgboost_metadata,
    load_feature_config
)


# ==================================================
# REQUIRED FEATURES
# ==================================================

REQUIRED_FEATURES = [
    "brand",
    "model",
    "year",
    "transmission",
    "mileage",
    "fuelType",
    "tax",
    "mpg",
    "engineSize"
]

NUMERIC_FEATURES = [
    "year",
    "mileage",
    "tax",
    "mpg",
    "engineSize"
]

CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "transmission",
    "fuelType"
]


# ==================================================
# CATEGORICAL FEATURE ALIGNMENT
# ==================================================

def align_categorical_features(input_df):

    input_df = input_df.copy()

    model = load_xgboost_model()

    encoder = (
        model.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["encoder"]
    )

    for feature, categories in zip(
        encoder.feature_names_in_,
        encoder.categories_
    ):

        value = str(input_df[feature].iloc[0])

        # Preserve exact trained category

        if value in categories:
            continue

        # Match normalized category

        matches = [
            category
            for category in categories
            if str(category).strip().casefold()
            == value.strip().casefold()
        ]

        if len(matches) == 1:

            input_df.loc[
                input_df.index[0], feature
            ] = matches[0]

        elif len(matches) > 1:

            raise ValueError(
                f"Ambiguous category for "
                f"{feature}: {value}"
            )

        else:

            raise ValueError(
                f"Unknown category for "
                f"{feature}: {value}"
            )

    return input_df


# ==================================================
# INPUT VALIDATION
# ==================================================

def validate_vehicle_input(vehicle_data):

    missing_features = [
        feature
        for feature in REQUIRED_FEATURES
        if feature not in vehicle_data
    ]

    if missing_features:

        raise ValueError(
            f"Missing required features: "
            f"{missing_features}"
        )

    input_df = pd.DataFrame(
        [vehicle_data]
    )[REQUIRED_FEATURES].copy()

    for feature in CATEGORICAL_FEATURES:

        if input_df[feature].isna().any():

            raise ValueError(
                f"{feature} cannot be empty."
            )

        input_df[feature] = (
            input_df[feature].astype(str)
        )

        if input_df[feature].str.strip().eq("").any():

            raise ValueError(
                f"{feature} cannot be empty."
            )

    for feature in NUMERIC_FEATURES:

        input_df[feature] = pd.to_numeric(
            input_df[feature],
            errors="raise"
        )

    if not np.isfinite(
        input_df[NUMERIC_FEATURES]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Numerical features must contain "
            "finite values."
        )

    reference_year = int(
        load_feature_config()["reference_year"]
    )

    year = float(
        input_df["year"].iloc[0]
    )

    if not year.is_integer():

        raise ValueError(
            "Vehicle year must be a whole number."
        )

    if not 1970 <= year <= reference_year:

        raise ValueError(
            f"Vehicle year must be between "
            f"1970 and {reference_year}."
        )

    input_df["year"] = (
        input_df["year"].astype(int)
    )

    for feature in [
        "mileage",
        "tax",
        "engineSize"
    ]:

        if input_df[feature].iloc[0] < 0:

            raise ValueError(
                f"{feature} cannot be negative."
            )

    if input_df["mpg"].iloc[0] <= 0:

        raise ValueError(
            "MPG must be greater than zero."
        )

    # Align with trained encoder categories

    input_df = align_categorical_features(
        input_df
    )

    return input_df


# ==================================================
# FEATURE ENGINEERING
# ==================================================

def prepare_vehicle_features(vehicle_data):

    input_df = validate_vehicle_input(
        vehicle_data
    )

    reference_year = int(
        load_feature_config()["reference_year"]
    )

    input_df["car_age"] = (
        reference_year - input_df["year"]
    )

    input_df["mileage_per_year"] = (
        input_df["mileage"] /
        input_df["car_age"].clip(lower=1)
    ).round(2)

    return input_df


# ==================================================
# XGBOOST INPUT PREPARATION
# ==================================================

def prepare_xgboost_input(vehicle_data):

    input_df = prepare_vehicle_features(
        vehicle_data
    )

    model = load_xgboost_model()

    metadata = load_xgboost_metadata()

    if hasattr(model, "feature_names_in_"):

        expected_features = list(
            model.feature_names_in_
        )

    else:

        expected_features = list(
            metadata["raw_features"]
        )

    missing_features = [
        feature
        for feature in expected_features
        if feature not in input_df.columns
    ]

    if missing_features:

        raise ValueError(
            f"Missing model features: "
            f"{missing_features}"
        )

    return input_df[
        expected_features
    ].copy()


# ==================================================
# CAR PRICE PREDICTION
# ==================================================

def predict_car_price(vehicle_data):

    input_df = prepare_xgboost_input(
        vehicle_data
    )

    model = load_xgboost_model()

    metadata = load_xgboost_metadata()

    predicted_price = float(
        model.predict(input_df)[0]
    )

    if not np.isfinite(predicted_price):

        raise ValueError(
            "Model returned an invalid prediction."
        )

    if predicted_price <= 0:

        raise ValueError(
            "Model returned a non-positive price."
        )

    return {

        "predicted_price": round(
            predicted_price, 2
        ),

        "car_age": int(
            input_df["car_age"].iloc[0]
        ),

        "mileage_per_year": float(
            input_df["mileage_per_year"].iloc[0]
        ),

        "model_name": metadata["model_name"],

        "currency": "GBP"
    }