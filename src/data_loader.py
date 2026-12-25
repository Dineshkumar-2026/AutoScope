"""
AutoScope - Data Loading Module

Handles dataset loading, report loading,
advanced clustering visualization,
validation, and Streamlit caching.
"""

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    FINAL_DATA_PATH,
    CLUSTERED_DATA_PATH,
    CLUSTERING_VISUALIZATION_PATH,
    REPORTS_DIR
)


# ==================================================
# DATASET VALIDATION
# ==================================================

def validate_dataset(df, required_columns):

    if df.empty:
        raise ValueError("Dataset is empty.")

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return df


# ==================================================
# LOAD FINAL CLEANED DATASET
# ==================================================

@st.cache_data(show_spinner=False)
def load_final_dataset():

    if not FINAL_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {FINAL_DATA_PATH}"
        )

    df = pd.read_csv(FINAL_DATA_PATH)

    required_columns = [
        "brand",
        "model",
        "year",
        "price",
        "transmission",
        "mileage",
        "fuelType",
        "tax",
        "mpg",
        "engineSize"
    ]

    return validate_dataset(
        df,
        required_columns
    )


# ==================================================
# LOAD CLUSTERED DATASET
# ==================================================

@st.cache_data(show_spinner=False)
def load_clustered_dataset():

    if not CLUSTERED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Clustered dataset not found: "
            f"{CLUSTERED_DATA_PATH}"
        )

    df = pd.read_csv(CLUSTERED_DATA_PATH)

    required_columns = [
        "brand",
        "model",
        "year",
        "price",
        "mileage",
        "car_age",
        "final_cluster",
        "market_segment",
        "PC1",
        "PC2",
        "PC3"
    ]

    return validate_dataset(
        df,
        required_columns
    )


# ==================================================
# LOAD ADVANCED VISUALIZATION DATASET
# ==================================================

@st.cache_data(show_spinner=False)
def load_visualization_dataset():

    if not CLUSTERING_VISUALIZATION_PATH.exists():

        raise FileNotFoundError(
            f"Visualization dataset not found: "
            f"{CLUSTERING_VISUALIZATION_PATH}"
        )

    df = pd.read_csv(
        CLUSTERING_VISUALIZATION_PATH
    )

    required_columns = [
        "brand",
        "model",
        "year",
        "price",
        "transmission",
        "mileage",
        "fuelType",
        "tax",
        "mpg",
        "engineSize",
        "car_age",
        "final_cluster",
        "market_segment",
        "Original_Row_ID",
        "PC1",
        "PC2",
        "PC3",
        "TSNE1",
        "TSNE2",
        "KMeans_Cluster",
        "Hierarchical_Cluster",
        "DBSCAN_Cluster",
        "DBSCAN_Label"
    ]

    df = validate_dataset(
        df,
        required_columns
    )

    # Validate missing values

    if df[required_columns].isna().any().any():

        raise ValueError(
            "Visualization dataset contains "
            "missing values."
        )

    # Validate PCA and t-SNE coordinates

    coordinate_columns = [
        "PC1",
        "PC2",
        "PC3",
        "TSNE1",
        "TSNE2"
    ]

    if not np.isfinite(
        df[coordinate_columns]
        .to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Visualization coordinates contain "
            "invalid numerical values."
        )

    # Validate clustering labels

    cluster_columns = [
        "KMeans_Cluster",
        "Hierarchical_Cluster",
        "DBSCAN_Cluster"
    ]

    for column in cluster_columns:

        labels = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if not np.isfinite(labels).all():

            raise ValueError(
                f"Invalid cluster labels: {column}"
            )

        if not (labels % 1 == 0).all():

            raise ValueError(
                f"Non-integer cluster labels: {column}"
            )

        minimum_label = (
            -1 if column == "DBSCAN_Cluster"
            else 0
        )

        if (labels < minimum_label).any():

            raise ValueError(
                f"Invalid negative labels: {column}"
            )

        df[column] = labels.astype(int)

    # Validate unique sample records

    if df["Original_Row_ID"].duplicated().any():

        raise ValueError(
            "Duplicate original row IDs found "
            "in visualization dataset."
        )

    return df


# ==================================================
# LOAD BUSINESS AND MODEL REPORTS
# ==================================================

@st.cache_data(show_spinner=False)
def load_report(filename):

    report_path = REPORTS_DIR / filename

    if not report_path.exists():
        raise FileNotFoundError(
            f"Report not found: {report_path}"
        )

    return pd.read_csv(report_path)


# ==================================================
# DATASET SUMMARY
# ==================================================

def get_dataset_summary(df):

    return {
        "total_vehicles": len(df),

        "total_brands": df["brand"].nunique(),

        "total_models": df["model"].nunique(),

        "average_price": float(
            df["price"].mean()
        ),

        "median_price": float(
            df["price"].median()
        ),

        "average_mileage": float(
            df["mileage"].mean()
        ),

        "minimum_year": int(
            df["year"].min()
        ),

        "maximum_year": int(
            df["year"].max()
        ),

        "missing_values": int(
            df.isnull().sum().sum()
        ),

        "duplicate_records": int(
            df.duplicated().sum()
        )
    }