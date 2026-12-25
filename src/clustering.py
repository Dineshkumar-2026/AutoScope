"""
AutoScope - Market Segmentation Engine

Handles vehicle validation, feature transformations,
K-Means cluster prediction and PCA projection.
"""

import numpy as np
import pandas as pd

from src.model_loader import (
    load_clustering_model,
    load_clustering_scaler,
    load_clustering_config,
    load_cluster_mapping,
    load_pca_model
)


# ==================================================
# REQUIRED INPUT FEATURES
# ==================================================

REQUIRED_FEATURES = [
    "price",
    "year",
    "mileage",
    "tax",
    "mpg",
    "engineSize"
]


# ==================================================
# INPUT VALIDATION
# ==================================================

def validate_clustering_input(vehicle_data):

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

    # Convert all features to numeric

    for feature in REQUIRED_FEATURES:

        input_df[feature] = pd.to_numeric(
            input_df[feature],
            errors="raise"
        )

    # Check missing and infinite values

    if not np.isfinite(
        input_df.to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "All input values must be finite."
        )

    # Load historical reference year

    config = load_clustering_config()

    reference_year = int(
        config["reference_year"]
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

    # Validate vehicle price

    if input_df["price"].iloc[0] <= 0:

        raise ValueError(
            "Vehicle price must be greater than zero."
        )

    # Validate mileage

    if input_df["mileage"].iloc[0] < 0:

        raise ValueError(
            "Mileage cannot be negative."
        )

    # Validate road tax

    if input_df["tax"].iloc[0] < 0:

        raise ValueError(
            "Road tax cannot be negative."
        )

    # Validate fuel efficiency

    if input_df["mpg"].iloc[0] <= 0:

        raise ValueError(
            "MPG must be greater than zero."
        )

    # Validate engine size

    if input_df["engineSize"].iloc[0] < 0:

        raise ValueError(
            "Engine size cannot be negative."
        )

    return input_df


# ==================================================
# FEATURE ENGINEERING
# ==================================================

def prepare_clustering_features(vehicle_data):

    input_df = validate_clustering_input(
        vehicle_data
    )

    config = load_clustering_config()

    reference_year = int(
        config["reference_year"]
    )

    # Calculate vehicle age

    input_df["car_age"] = (
        reference_year - input_df["year"]
    )

    # Select features in training order

    features = input_df[
        config["features"]
    ].copy().astype(float)

    # Apply original training transformations

    for feature, transformation in (
        config["transformations"].items()
    ):

        if transformation == "log1p":

            features[feature] = np.log1p(
                features[feature]
            )

        elif transformation == "cbrt":

            features[feature] = np.cbrt(
                features[feature]
            )

        elif transformation == "identity":

            pass

        else:

            raise ValueError(
                f"Unsupported transformation: "
                f"{transformation}"
            )

    # Validate transformed features

    if not np.isfinite(
        features.to_numpy()
    ).all():

        raise ValueError(
            "Invalid transformed feature values."
        )

    # Apply saved StandardScaler

    scaler = load_clustering_scaler()

    scaled_features = scaler.transform(
        features
    )

    return input_df, scaled_features


# ==================================================
# MARKET SEGMENT PREDICTION
# ==================================================

def predict_vehicle_segment(vehicle_data):

    # Prepare vehicle features

    input_df, scaled_features = (
        prepare_clustering_features(
            vehicle_data
        )
    )

    # Load trained artifacts

    model = load_clustering_model()

    mapping = load_cluster_mapping()

    pca_model = load_pca_model()

    # Predict cluster

    cluster_id = int(
        model.predict(scaled_features)[0]
    )

    # Retrieve market segment name

    if cluster_id not in mapping:

        raise ValueError(
            f"Unknown cluster ID: {cluster_id}"
        )

    segment_name = mapping[cluster_id]

    # Generate PCA coordinates

    pca_coordinates = pca_model.transform(
        scaled_features
    )

    # Calculate distance from cluster centroid

    centroid_distance = float(
        model.transform(
            scaled_features
        )[0, cluster_id]
    )

    # Return prediction results

    return {

        "cluster_id": cluster_id,

        "market_segment": segment_name,

        "car_age": int(
            input_df["car_age"].iloc[0]
        ),

        "price": float(
            input_df["price"].iloc[0]
        ),

        "PC1": float(
            pca_coordinates[0, 0]
        ),

        "PC2": float(
            pca_coordinates[0, 1]
        ),

        "PC3": float(
            pca_coordinates[0, 2]
        ),

        "centroid_distance": round(
            centroid_distance, 4
        ),

        "model_name": "K-Means"
    }