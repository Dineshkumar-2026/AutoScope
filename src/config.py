
"""
AutoScope - Central Application Configuration
"""

from pathlib import Path


# ==================================================
# PROJECT INFORMATION
# ==================================================

APP_NAME = "AutoScope"
APP_SUBTITLE = "Intelligent Used Car Market Analytics"
APP_VERSION = "2.0.0"
REFERENCE_YEAR = 2020
RANDOM_STATE = 42
CURRENCY = "\u00A3"


# ==================================================
# PROJECT DIRECTORIES
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]
APP_DIR = BASE_DIR / "app"
ASSETS_DIR = APP_DIR / "assets"
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"


# ==================================================
# DATASET PATHS
# ==================================================

FINAL_DATA_PATH = (
    PROCESSED_DIR / "uk_used_cars_final.csv"
)

CLUSTERED_DATA_PATH = (
    PROCESSED_DIR / "uk_used_cars_clustered.csv"
)


# ==================================================
# REGRESSION MODEL PATHS
# ==================================================

REGRESSION_MODEL_PATH = (
    MODELS_DIR / "car_price_prediction_model.pkl"
)

REGRESSION_METADATA_PATH = (
    MODELS_DIR / "regression_metadata.pkl"
)

FEATURE_CONFIG_PATH = (
    MODELS_DIR / "feature_config.pkl"
)

PREPROCESSOR_PATH = (
    MODELS_DIR / "preprocessor.pkl"
)

FEATURE_NAMES_PATH = (
    MODELS_DIR / "feature_names.pkl"
)


# ==================================================
# CLUSTERING MODEL PATHS
# ==================================================

CLUSTERING_MODEL_PATH = (
    MODELS_DIR / "clustering_model.pkl"
)

CLUSTERING_SCALER_PATH = (
    MODELS_DIR / "clustering_scaler.pkl"
)

CLUSTERING_CONFIG_PATH = (
    MODELS_DIR / "clustering_config.pkl"
)

CLUSTERING_METADATA_PATH = (
    MODELS_DIR / "clustering_metadata.pkl"
)

CLUSTER_MAPPING_PATH = (
    MODELS_DIR / "cluster_name_mapping.pkl"
)

PCA_MODEL_PATH = (
    MODELS_DIR / "pca_model.pkl"
)


# ==================================================
# APPLICATION COLOURS
# ==================================================

COLORS = {
    "primary": "#38BDF8",
    "background": "#0B1120",
    "secondary": "#111827",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "success": "#22C55E",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "accent": "#8B5CF6"
}


# ==================================================
# CLUSTER COLOURS
# ==================================================

CLUSTER_COLORS = {
    0: "#38BDF8",
    1: "#A78BFA",
    2: "#22C55E",
    3: "#F59E0B",
    4: "#F87171",
    5: "#2DD4BF"
}


# ==================================================
# VISUALIZATION SETTINGS
# ==================================================

PLOTLY_TEMPLATE = "plotly_dark"
VISUALIZATION_SAMPLE_SIZE = 15000


# ==================================================
# ADVANCED REGRESSION MODEL PATHS
# ==================================================

XGBOOST_MODEL_PATH = (
    MODELS_DIR / "xgboost_price_prediction_model.pkl"
)

XGBOOST_METADATA_PATH = (
    MODELS_DIR / "xgboost_regression_metadata.pkl"
)

SHAP_METADATA_PATH = (
    MODELS_DIR / "shap_metadata.pkl"
)


# ==================================================
# ADVANCED CLUSTERING ARTIFACT PATHS
# ==================================================

CLUSTERING_VISUALIZATION_PATH = (
    PROCESSED_DIR / "clustering_visualization_sample.csv"
)

TSNE_METADATA_PATH = (
    MODELS_DIR / "tsne_metadata.pkl"
)

HIERARCHICAL_LINKAGE_PATH = (
    MODELS_DIR / "hierarchical_linkage_matrix.npy"
)


# ==================================================
# ADVANCED REGRESSION REPORT PATHS
# ==================================================

ADVANCED_REGRESSION_COMPARISON_PATH = (
    REPORTS_DIR / "advanced_regression_comparison.csv"
)

XGBOOST_EVALUATION_PATH = (
    REPORTS_DIR / "xgboost_final_evaluation.csv"
)

ADVANCED_MODEL_TEST_COMPARISON_PATH = (
    REPORTS_DIR / "advanced_model_test_comparison.csv"
)


# ==================================================
# SHAP REPORT PATHS
# ==================================================

SHAP_ORIGINAL_IMPORTANCE_PATH = (
    REPORTS_DIR / "shap_original_feature_importance.csv"
)

SHAP_TRANSFORMED_IMPORTANCE_PATH = (
    REPORTS_DIR / "shap_transformed_feature_importance.csv"
)

SHAP_INDIVIDUAL_EXPLANATION_PATH = (
    REPORTS_DIR / "shap_individual_explanation.csv"
)


# ==================================================
# ADVANCED CLUSTERING REPORT PATHS
# ==================================================

ADVANCED_CLUSTERING_COMPARISON_PATH = (
    REPORTS_DIR / "advanced_clustering_comparison.csv"
)

ADVANCED_CLUSTERING_FAIR_COMPARISON_PATH = (
    REPORTS_DIR / "advanced_clustering_fair_comparison.csv"
)


# ==================================================
# ADVANCED APPLICATION SETTINGS
# ==================================================

ACTIVE_REGRESSION_MODEL = "Tuned XGBoost Regressor"
ACTIVE_CLUSTERING_MODEL = "K-Means"

TSNE_SAMPLE_SIZE = 5000
TSNE_PERPLEXITY = 30
SHAP_SAMPLE_SIZE = 500
