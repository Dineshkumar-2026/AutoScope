"""
AutoScope - SHAP Explainable AI Engine

Provides global feature importance and
individual vehicle price explanations.
"""

import numpy as np
import pandas as pd
import xgboost as xgb

from src.model_loader import (
    load_xgboost_model,
    load_shap_metadata
)

from src.prediction import prepare_xgboost_input

from src.data_loader import load_report


# ==================================================
# GLOBAL SHAP FEATURE IMPORTANCE
# ==================================================

def get_global_feature_importance():

    importance_df = load_report(
        "shap_original_feature_importance.csv"
    )

    return importance_df.sort_values(
        "Mean_Absolute_SHAP",
        ascending=False
    ).reset_index(drop=True)


# ==================================================
# INDIVIDUAL VEHICLE EXPLANATION
# ==================================================

def explain_vehicle_prediction(vehicle_data):

    # Load trained artifacts

    model = load_xgboost_model()

    metadata = load_shap_metadata()

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    regressor = model.named_steps[
        "regressor"
    ]

    # Prepare vehicle features

    input_df = prepare_xgboost_input(
        vehicle_data
    )

    # Apply trained preprocessing

    transformed_input = preprocessor.transform(
        input_df
    )

    transformed_features = list(
        preprocessor.get_feature_names_out()
    )

    feature_mapping = metadata[
        "feature_mapping"
    ]

    original_features = metadata[
        "original_features"
    ]

    # Validate feature alignment

    if transformed_features != list(
        metadata["transformed_features"]
    ):

        raise ValueError(
            "SHAP feature names do not match "
            "the trained preprocessing pipeline."
        )

    if len(feature_mapping) != transformed_input.shape[1]:

        raise ValueError(
            "SHAP feature mapping does not match "
            "the transformed input."
        )

    # Preserve the trained sparse representation

    booster = regressor.get_booster()

    dmatrix = xgb.DMatrix(
        transformed_input,
        feature_names=booster.feature_names,
        missing=regressor.missing
    )

    # Calculate exact TreeSHAP contributions

    contributions = booster.predict(
        dmatrix,
        pred_contribs=True,
        approx_contribs=False
    )[0]

    shap_values = np.asarray(
        contributions[:-1],
        dtype=np.float64
    )

    base_value = float(
        contributions[-1]
    )

    if not np.isfinite(contributions).all():

        raise ValueError(
            "Invalid SHAP contribution values."
        )

    # Calculate actual model prediction

    predicted_price = float(
        model.predict(input_df)[0]
    )

    # Aggregate transformed feature contributions

    aggregated_values = {
        feature: 0.0
        for feature in original_features
    }

    for feature, value in zip(
        feature_mapping,
        shap_values
    ):

        aggregated_values[feature] += float(value)

    # Build explanation table

    explanation_rows = []

    for feature in original_features:

        contribution = aggregated_values[feature]

        if contribution > 0:

            impact = "Increases Price"

        elif contribution < 0:

            impact = "Decreases Price"

        else:

            impact = "Neutral"

        explanation_rows.append({

            "Feature": feature,

            "Feature_Value": str(
                input_df[feature].iloc[0]
            ),

            "SHAP_Contribution": contribution,

            "Absolute_Contribution": abs(
                contribution
            ),

            "Price_Impact": impact
        })

    explanation_df = pd.DataFrame(
        explanation_rows
    )

    explanation_df = explanation_df.sort_values(
        "Absolute_Contribution",
        ascending=False
    ).reset_index(drop=True)

    # ==============================================
    # ADDITIVITY VALIDATION
    # ==============================================

    total_contribution = float(
        explanation_df[
            "SHAP_Contribution"
        ].sum()
    )

    reconstructed_price = (
        base_value + total_contribution
    )

    additivity_error = abs(
        predicted_price - reconstructed_price
    )

    additivity_validated = bool(
        np.isclose(
            predicted_price,
            reconstructed_price,
            rtol=1e-5,
            atol=0.1
        )
    )

    if not additivity_validated:

        raise ValueError(
            "SHAP additivity validation failed."
        )

    # ==============================================
    # RETURN EXPLANATION RESULTS
    # ==============================================

    return {

        "model_name": metadata["model_name"],

        "explanation_method": metadata[
            "explanation_method"
        ],

        "base_value": base_value,

        "predicted_price": predicted_price,

        "total_contribution": total_contribution,

        "reconstructed_price": reconstructed_price,

        "additivity_error": additivity_error,

        "additivity_validated": additivity_validated,

        "number_of_features": len(
            original_features
        ),

        "explanation": explanation_df
    }