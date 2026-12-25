"""
AutoScope - Intelligent Vehicle Analysis Page

Integrates XGBoost price prediction,
K-Means market segmentation,
segment profiling and historical comparison.
"""

import streamlit as st
import pandas as pd

from src.data_loader import load_final_dataset
from src.vehicle_analysis import analyze_vehicle
from src.model_loader import load_xgboost_metadata
from src.config import REFERENCE_YEAR
from src.explainability import (
    explain_vehicle_prediction, get_global_feature_importance
)
from src.shap_visualization import (
    create_shap_waterfall, create_global_shap_chart
)


@st.cache_data(show_spinner=False)
def cached_vehicle_explanation(vehicle_data):
    return explain_vehicle_prediction(vehicle_data)


def render_shap_explanation(vehicle_data, predicted_price):
    st.markdown("## Explainable AI - SHAP")
    st.caption("SHAP explains model predictions, not causal effects on market prices.")
    individual, global_tab = st.tabs([
        "Individual Vehicle Explanation", "Global Feature Importance"
    ])
    with individual:
        try:
            with st.spinner("Calculating SHAP contributions..."):
                explanation = cached_vehicle_explanation(vehicle_data)
            if abs(explanation["predicted_price"] - predicted_price) > 0.01:
                raise ValueError("SHAP prediction does not match the displayed price.")
            a, b, c = st.columns(3)
            a.metric("Base Value", f"£{explanation['base_value']:,.2f}")
            b.metric("Net Contribution", f"{explanation['total_contribution']:+,.2f} GBP")
            c.metric("Predicted Price", f"£{predicted_price:,.2f}")
            st.plotly_chart(create_shap_waterfall(explanation), width="stretch", theme=None, key="vehicle_shap_waterfall")
            st.caption("Green increases the prediction; red decreases it. Blue shows the baseline and final prediction.")
            table = explanation["explanation"].copy()
            table["Feature_Value"] = table["Feature_Value"].astype(str).str.strip()
            st.dataframe(table, hide_index=True, width="stretch", column_config={
                "SHAP_Contribution": st.column_config.NumberColumn("SHAP Contribution (£)", format="%.2f"),
                "Absolute_Contribution": st.column_config.NumberColumn("Absolute Contribution (£)", format="%.2f")
            })
            if explanation["additivity_validated"]:
                st.success(f"Additivity validated: reconstruction error £{explanation['additivity_error']:.6f}")
            else:
                st.warning("SHAP additivity validation failed.")
        except Exception as error:
            st.error(f"Individual SHAP explanation failed: {error}")
    with global_tab:
        try:
            importance = get_global_feature_importance()
            st.caption("Global importance is based on 500 sampled test vehicles. Mean absolute grouped SHAP measures contribution magnitude, not direction.")
            st.plotly_chart(create_global_shap_chart(importance), width="stretch", theme=None, key="vehicle_shap_global")
            st.dataframe(importance, hide_index=True, width="stretch")
        except Exception as error:
            st.error(f"Global SHAP explanation failed: {error}")



# ==================================================
# PRICE PREDICTION PAGE
# ==================================================

def render():

    st.title("💰 Intelligent Vehicle Analysis")

    st.markdown(
        "Estimate vehicle prices and identify market "
        "segments using XGBoost and K-Means."
    )

    st.warning(
        "This application uses historical UK used car "
        "data with a 2020 reference year. Predictions "
        "are not current market valuations."
    )

    df = load_final_dataset()

    metadata = load_xgboost_metadata()

    # ==============================================
    # VEHICLE INPUT SECTION
    # ==============================================

    st.markdown("## 🚘 Enter Vehicle Details")

    col1, col2, col3 = st.columns(3)

    with col1:

        brands = sorted(
            df["brand"].unique().tolist()
        )

        brand = st.selectbox(
            "Car Brand",
            options=brands,
            index=brands.index("BMW")
            if "BMW" in brands else 0
        )

    brand_df = df[df["brand"] == brand]

    with col2:

        models = sorted(
            brand_df["model"].unique().tolist()
        )

        model = st.selectbox(
            "Car Model",
            options=models,
            index=models.index("3 Series")
            if "3 Series" in models else 0,
            format_func=lambda value: str(value).strip()
        )

    model_df = brand_df[
        brand_df["model"] == model
    ]

    with col3:

        years = sorted(
            model_df["year"].unique().tolist(),
            reverse=True
        )

        years = [
            int(year)
            for year in years
            if 1970 <= year <= REFERENCE_YEAR
        ]

        year = st.selectbox(
            "Manufacturing Year",
            options=years,
            index=years.index(2018)
            if 2018 in years else 0
        )

    year_df = model_df[
        model_df["year"] == year
    ]

    # ==============================================
    # FUEL AND TRANSMISSION
    # ==============================================

    col4, col5, col6 = st.columns(3)

    with col4:

        fuel_types = sorted(
            year_df["fuelType"].unique().tolist()
        )

        fuel_type = st.selectbox(
            "Fuel Type",
            options=fuel_types,
            index=fuel_types.index("Diesel")
            if "Diesel" in fuel_types else 0
        )

    fuel_df = year_df[
        year_df["fuelType"] == fuel_type
    ]

    with col5:

        transmissions = sorted(
            fuel_df["transmission"].unique().tolist()
        )

        transmission = st.selectbox(
            "Transmission",
            options=transmissions,
            index=transmissions.index("Automatic")
            if "Automatic" in transmissions else 0
        )

    matching_df = fuel_df[
        fuel_df["transmission"] == transmission
    ]

    with col6:

        engine_sizes = sorted(
            matching_df["engineSize"]
            .astype(float)
            .unique()
            .tolist()
        )

        engine_size = st.selectbox(
            "Engine Size (L)",
            options=engine_sizes,
            index=engine_sizes.index(2.0)
            if 2.0 in engine_sizes else 0
        )

    comparable_df = matching_df[
        matching_df["engineSize"] == engine_size
    ]

    # ==============================================
    # NUMERICAL INPUTS
    # ==============================================

    col7, col8, col9 = st.columns(3)

    with col7:

        mileage = st.number_input(
            "Mileage (miles)",
            min_value=0,
            max_value=int(df["mileage"].max()),
            value=25000,
            step=1000
        )

    with col8:

        tax = st.number_input(
            "Annual Road Tax (£)",
            min_value=0,
            max_value=int(df["tax"].max()),
            value=150,
            step=10
        )

    with col9:

        mpg = st.number_input(
            "Fuel Efficiency (MPG)",
            min_value=float(
                df.loc[df["mpg"] > 0, "mpg"].min()
            ),
            max_value=float(df["mpg"].max()),
            value=55.0,
            step=1.0,
            format="%.2f"
        )

    st.caption(
        "Vehicle selection options are based on "
        "combinations available in the historical dataset."
    )

    # ==============================================
    # PREPARE VEHICLE INPUT
    # ==============================================

    vehicle_data = {
        "brand": brand,
        "model": model,
        "year": int(year),
        "transmission": transmission,
        "mileage": int(mileage),
        "fuelType": fuel_type,
        "tax": int(tax),
        "mpg": float(mpg),
        "engineSize": float(engine_size)
    }

    st.divider()

    # ==============================================
    # COMBINED ANALYSIS BUTTON
    # ==============================================

    if st.button(
        "🚀 Analyze Vehicle",
        type="primary",
        width="stretch"
    ):

        st.session_state.pop(
            "vehicle_analysis_result", None
        )

        try:

            with st.spinner(
                "Predicting price and identifying "
                "market segment..."
            ):

                st.session_state[
                    "vehicle_analysis_result"
                ] = analyze_vehicle(vehicle_data)

        except Exception as error:

            st.error(
                f"Vehicle analysis failed: {error}"
            )

    analysis = st.session_state.get(
        "vehicle_analysis_result"
    )

    # Prevent outdated results after input changes

    if analysis is not None:

        if analysis["vehicle"] != vehicle_data:

            st.info(
                "Vehicle details have changed. "
                "Click Analyze Vehicle again."
            )

            analysis = None

    # ==============================================
    # ANALYSIS RESULTS
    # ==============================================

    if analysis is not None:

        result = analysis["price_prediction"]

        segment = analysis["market_segmentation"]

        profile = analysis["segment_profile"]

        predicted_price = result["predicted_price"]

        average_price = float(
            profile["Average_Price"]
        )

        price_difference = (
            predicted_price - average_price
        )

        price_difference_pct = (
            price_difference / average_price
        ) * 100

        st.success(
            "Vehicle analysis completed successfully!"
        )

        # ==========================================
        # ESTIMATED VEHICLE PRICE
        # ==========================================

        st.markdown("## 💷 Estimated Vehicle Price")

        st.html(
            f'<div class="autoscope-hero" '
            f'style="text-align:center;">'
            f'<p style="color:#CBD5E1; font-size:18px;">'
            f'Historical Estimated Price</p>'
            f'<div style="font-size:56px; '
            f'font-weight:800; color:#38BDF8;">'
            f'£{predicted_price:,.2f}</div>'
            f'<p style="color:#94A3B8;">'
            f'Powered by {result["model_name"]}</p>'
            f'</div>'
        )

        p1, p2, p3 = st.columns(3)

        p1.metric(
            "Vehicle Age in 2020",
            f"{result['car_age']} years"
        )

        p2.metric(
            "Mileage Per Year",
            f"{result['mileage_per_year']:,.0f} mi"
        )

        p3.metric(
            "Prediction Model",
            "XGBoost"
        )

        render_shap_explanation(vehicle_data, predicted_price)

        # ==========================================
        # MARKET SEGMENT RESULT
        # ==========================================

        st.markdown("## 🎯 Predicted Market Segment")

        st.html(
            f'<div class="autoscope-hero" '
            f'style="text-align:center;">'
            f'<p style="color:#CBD5E1;">'
            f'Cluster {segment["cluster_id"]}</p>'
            f'<div style="font-size:32px; '
            f'font-weight:800; color:#A78BFA;">'
            f'{segment["market_segment"]}</div>'
            f'<p style="color:#94A3B8;">'
            f'Powered by K-Means Clustering</p>'
            f'</div>'
        )

        st.caption(
            "Market segment assignment uses the "
            "predicted price and vehicle characteristics."
        )

        s1, s2, s3, s4 = st.columns(4)

        s1.metric(
            "Segment Vehicles",
            f"{int(profile['Vehicle_Count']):,}"
        )

        s2.metric(
            "Market Share",
            f"{profile['Market_Share_Percentage']:.2f}%"
        )

        s3.metric(
            "Average Segment Price",
            f"£{average_price:,.2f}"
        )

        s4.metric(
            "Price vs Segment Average",
            f"{price_difference_pct:+.2f}%"
        )

        # ==========================================
        # SEGMENT PROFILE
        # ==========================================

        st.markdown("## 📊 Market Segment Profile")

        a1, a2, a3, a4 = st.columns(4)

        a1.metric(
            "Average Age",
            f"{profile['Average_Age']:.2f} years"
        )

        a2.metric(
            "Average Mileage",
            f"{profile['Average_Mileage']:,.0f} mi"
        )

        a3.metric(
            "Average MPG",
            f"{profile['Average_MPG']:.2f}"
        )

        a4.metric(
            "Average Engine Size",
            f"{profile['Average_Engine_Size']:.2f} L"
        )

        b1, b2, b3, b4 = st.columns(4)

        b1.metric(
            "Dominant Brand",
            str(profile["Dominant_Brand"])
        )

        b2.metric(
            "Dominant Model",
            str(profile["Dominant_Model"]).strip()
        )

        b3.metric(
            "Dominant Fuel",
            str(profile["Dominant_Fuel_Type"])
        )

        b4.metric(
            "Dominant Transmission",
            str(profile["Dominant_Transmission"])
        )

        st.markdown("### Historical Segment Price Range")

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Minimum Price",
            f"£{profile['Minimum_Price']:,.0f}"
        )

        r2.metric(
            "Median Price",
            f"£{profile['Median_Price']:,.0f}"
        )

        r3.metric(
            "Maximum Price",
            f"£{profile['Maximum_Price']:,.0f}"
        )

        st.caption(
            "The price range describes historical "
            "listings within the assigned segment."
        )

        # ==========================================
        # VEHICLE VS SEGMENT COMPARISON
        # ==========================================

        st.markdown("## 📈 Vehicle vs Market Segment")

        comparison_df = pd.DataFrame({

            "Metric": [
                "Price",
                "Vehicle Age",
                "Mileage",
                "Annual Road Tax",
                "Fuel Efficiency",
                "Engine Size"
            ],

            "Your Vehicle": [
                f"£{predicted_price:,.2f}",
                f"{result['car_age']} years",
                f"{mileage:,} miles",
                f"£{tax:,}",
                f"{mpg:.2f} MPG",
                f"{engine_size:.2f} L"
            ],

            "Segment Average": [
                f"£{average_price:,.2f}",
                f"{profile['Average_Age']:.2f} years",
                f"{profile['Average_Mileage']:,.0f} miles",
                f"£{profile['Average_Tax']:,.2f}",
                f"{profile['Average_MPG']:.2f} MPG",
                f"{profile['Average_Engine_Size']:.2f} L"
            ]
        })

        st.dataframe(
            comparison_df,
            hide_index=True,
            width="stretch"
        )

        # ==========================================
        # BUSINESS INSIGHTS
        # ==========================================

        st.markdown("## 💡 Business Insights")

        if price_difference < 0:

            st.info(
                f"The estimated price is "
                f"£{abs(price_difference):,.2f} "
                f"({abs(price_difference_pct):.2f}%) "
                f"below the historical segment average."
            )

        elif price_difference > 0:

            st.info(
                f"The estimated price is "
                f"£{price_difference:,.2f} "
                f"({price_difference_pct:.2f}%) "
                f"above the historical segment average."
            )

        else:

            st.info(
                "The estimated price matches "
                "the historical segment average."
            )

        st.caption(
            "A price below the segment average does "
            "not necessarily indicate a bargain. "
            "Vehicle condition and other factors "
            "must also be considered."
        )

        # ==========================================
        # VEHICLE SPECIFICATION SUMMARY
        # ==========================================

        st.markdown("## 📋 Vehicle Specification Summary")

        specification_df = pd.DataFrame({

            "Specification": [
                "Brand",
                "Model",
                "Manufacturing Year",
                "Fuel Type",
                "Transmission",
                "Engine Size",
                "Mileage",
                "Annual Road Tax",
                "Fuel Efficiency"
            ],

            "Value": [
                str(brand),
                str(model).strip(),
                str(year),
                str(fuel_type),
                str(transmission),
                f"{engine_size:.1f} L",
                f"{mileage:,} miles",
                f"£{tax:,}",
                f"{mpg:.2f} MPG"
            ]
        })

        st.dataframe(
            specification_df,
            hide_index=True,
            width="stretch"
        )

        # ==========================================
        # HISTORICAL MARKET COMPARISON
        # ==========================================

        st.markdown("## 📊 Historical Market Comparison")

        if not comparable_df.empty:

            h1, h2, h3 = st.columns(3)

            h1.metric(
                "Comparable Records",
                f"{len(comparable_df):,}"
            )

            h2.metric(
                "Historical Average Price",
                f"£{comparable_df['price'].mean():,.0f}"
            )

            h3.metric(
                "Historical Median Price",
                f"£{comparable_df['price'].median():,.0f}"
            )

            st.caption(
                "Comparable records match brand, "
                "model, year, fuel type, transmission "
                "and engine size. Mileage, MPG and "
                "road tax may differ."
            )

            st.dataframe(
                comparable_df[
                    [
                        "brand",
                        "model",
                        "year",
                        "mileage",
                        "price",
                        "mpg",
                        "tax"
                    ]
                ].head(10),
                hide_index=True,
                width="stretch"
            )

        # ==========================================
        # PCA AND CLUSTER INFORMATION
        # ==========================================

        with st.expander(
            "Advanced Market Segmentation Details"
        ):

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "PC1",
                f"{segment['PC1']:.4f}"
            )

            c2.metric(
                "PC2",
                f"{segment['PC2']:.4f}"
            )

            c3.metric(
                "PC3",
                f"{segment['PC3']:.4f}"
            )

            c4.metric(
                "Centroid Distance",
                f"{segment['centroid_distance']:.4f}"
            )

            st.caption(
                "Centroid distance measures distance "
                "in transformed feature space. "
                "It is not a prediction probability."
            )

        # ==========================================
        # MODEL LIMITATIONS
        # ==========================================

        st.info(
            "The predicted price is a statistical "
            "estimate, not a guaranteed selling price. "
            "Actual prices depend on vehicle condition, "
            "service history, location and market demand."
        )

    st.divider()

    # ==============================================
    # XGBOOST MODEL PERFORMANCE
    # ==============================================

    st.markdown("## 🤖 Model Performance")

    metrics = metadata["testing_metrics"]

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Test R² Score",
        f"{metrics['R2']:.4f}"
    )

    m2.metric(
        "Test MAE",
        f"£{metrics['MAE']:,.2f}"
    )

    m3.metric(
        "Test RMSE",
        f"£{metrics['RMSE']:,.2f}"
    )

    m4.metric(
        "Training Records",
        f"{metadata['training_records']:,}"
    )

    st.caption(
        "Performance metrics are loaded from the "
        "saved XGBoost model metadata. R² measures "
        "explained variance, not individual "
        "prediction accuracy."
    )

    with st.expander(
        "How does the vehicle analysis work?"
    ):

        st.markdown(
            """
            1. Collect nine original vehicle features.
            2. Validate all input values.
            3. Calculate vehicle age using 2020.
            4. Calculate mileage per year.
            5. Apply the trained preprocessing pipeline.
            6. Predict vehicle price using XGBoost.
            7. Prepare market segmentation features.
            8. Assign a market segment using K-Means.
            9. Retrieve the historical segment profile.
            10. Compare the vehicle with its market segment.
            11. Explain the XGBoost prediction using SHAP.
            """
        )
