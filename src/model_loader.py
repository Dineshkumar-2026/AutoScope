
"""
AutoScope - Model Loading Module

Handles trained machine learning models,
preprocessing artifacts, metadata,
and Streamlit resource caching.
"""

import joblib
import numpy as np
import streamlit as st

from src.config import (
    REGRESSION_MODEL_PATH,
    REGRESSION_METADATA_PATH,
    FEATURE_CONFIG_PATH,
    PREPROCESSOR_PATH,
    FEATURE_NAMES_PATH,
    CLUSTERING_MODEL_PATH,
    CLUSTERING_SCALER_PATH,
    CLUSTERING_CONFIG_PATH,
    CLUSTERING_METADATA_PATH,
    CLUSTER_MAPPING_PATH,
    PCA_MODEL_PATH,
    XGBOOST_MODEL_PATH,
    XGBOOST_METADATA_PATH,
    SHAP_METADATA_PATH,
    TSNE_METADATA_PATH,
    HIERARCHICAL_LINKAGE_PATH
)


# ==================================================
# GENERAL ARTIFACT LOADER
# ==================================================

def load_artifact(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {path}"
        )

    return joblib.load(path)


# ==================================================
# RANDOM FOREST REGRESSION MODEL
# ==================================================

@st.cache_resource(show_spinner=False)
def load_regression_model():

    return load_artifact(REGRESSION_MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_regression_metadata():

    return load_artifact(REGRESSION_METADATA_PATH)


# ==================================================
# XGBOOST REGRESSION MODEL
# ==================================================

@st.cache_resource(show_spinner=False)
def load_xgboost_model():

    return load_artifact(XGBOOST_MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_xgboost_metadata():

    return load_artifact(XGBOOST_METADATA_PATH)


# ==================================================
# REGRESSION PREPROCESSING
# ==================================================

@st.cache_resource(show_spinner=False)
def load_feature_config():

    return load_artifact(FEATURE_CONFIG_PATH)


@st.cache_resource(show_spinner=False)
def load_preprocessor():

    return load_artifact(PREPROCESSOR_PATH)


@st.cache_resource(show_spinner=False)
def load_feature_names():

    return load_artifact(FEATURE_NAMES_PATH)


# ==================================================
# SHAP EXPLAINABILITY
# ==================================================

@st.cache_resource(show_spinner=False)
def load_shap_metadata():

    return load_artifact(SHAP_METADATA_PATH)


# ==================================================
# CLUSTERING MODEL
# ==================================================

@st.cache_resource(show_spinner=False)
def load_clustering_model():

    return load_artifact(CLUSTERING_MODEL_PATH)


@st.cache_resource(show_spinner=False)
def load_clustering_scaler():

    return load_artifact(CLUSTERING_SCALER_PATH)


@st.cache_resource(show_spinner=False)
def load_clustering_config():

    return load_artifact(CLUSTERING_CONFIG_PATH)


@st.cache_resource(show_spinner=False)
def load_clustering_metadata():

    return load_artifact(CLUSTERING_METADATA_PATH)


# ==================================================
# MARKET SEGMENT MAPPING
# ==================================================

@st.cache_resource(show_spinner=False)
def load_cluster_mapping():

    return load_artifact(CLUSTER_MAPPING_PATH)


# ==================================================
# PCA MODEL
# ==================================================

@st.cache_resource(show_spinner=False)
def load_pca_model():

    return load_artifact(PCA_MODEL_PATH)


# ==================================================
# T-SNE METADATA
# ==================================================

@st.cache_resource(show_spinner=False)
def load_tsne_metadata():

    return load_artifact(TSNE_METADATA_PATH)


# ==================================================
# HIERARCHICAL LINKAGE MATRIX
# ==================================================

@st.cache_resource(show_spinner=False)
def load_hierarchical_linkage():

    if not HIERARCHICAL_LINKAGE_PATH.exists():
        raise FileNotFoundError(
            f"Linkage matrix not found: "
            f"{HIERARCHICAL_LINKAGE_PATH}"
        )

    return np.load(
        HIERARCHICAL_LINKAGE_PATH,
        allow_pickle=False
    )


# ==================================================
# ORIGINAL REGRESSION ARTIFACT COLLECTION
# ==================================================

def load_regression_artifacts():

    return {
        "model": load_regression_model(),
        "metadata": load_regression_metadata(),
        "feature_config": load_feature_config(),
        "preprocessor": load_preprocessor(),
        "feature_names": load_feature_names()
    }


# ==================================================
# ADVANCED REGRESSION ARTIFACT COLLECTION
# ==================================================

def load_xgboost_artifacts():

    model = load_xgboost_model()

    return {
        "model": model,
        "metadata": load_xgboost_metadata(),
        "feature_config": load_feature_config(),
        "preprocessor": model.named_steps["preprocessor"],
        "regressor": model.named_steps["regressor"],
        "feature_names": (
            model.named_steps["preprocessor"]
            .get_feature_names_out()
        ),
        "shap_metadata": load_shap_metadata()
    }


# ==================================================
# CLUSTERING ARTIFACT COLLECTION
# ==================================================

def load_clustering_artifacts():

    return {
        "model": load_clustering_model(),
        "scaler": load_clustering_scaler(),
        "config": load_clustering_config(),
        "metadata": load_clustering_metadata(),
        "mapping": load_cluster_mapping(),
        "pca": load_pca_model()
    }


# ==================================================
# ADVANCED CLUSTERING ARTIFACT COLLECTION
# ==================================================

def load_advanced_clustering_artifacts():

    return {
        "tsne_metadata": load_tsne_metadata(),
        "linkage_matrix": load_hierarchical_linkage()
    }
