"""
AutoScope - Home Page

Project overview, key performance indicators,
market overview, and application features.
"""

import streamlit as st
import plotly.express as px

from src.config import (
    COLORS,
    CLUSTER_COLORS,
    PLOTLY_TEMPLATE
)

from src.data_loader import (
    load_final_dataset,
    load_clustered_dataset,
    get_dataset_summary
)


# ==================================================
# HOME PAGE
# ==================================================

def render():

    # ==============================================
    # HERO SECTION
    # ==============================================

    st.markdown(
        """
        <div class="autoscope-hero">
            <div class="autoscope-title">
                🚘 AutoScope
            </div>
            <div class="autoscope-subtitle">
                Intelligent Used Car Market Analytics
            </div>
            <p style="color:#94A3B8; margin-top:15px;">
                Machine Learning | Predictive Analytics |
                Market Intelligence | Business Insights
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        Welcome to **AutoScope**, a machine learning
        powered analytics platform designed to explore
        the UK used car market, estimate vehicle prices,
        identify market segments, and discover
        actionable business insights.
        """
    )

    st.caption(
        "Historical UK used car dataset covering "
        "vehicle model years 1970–2020. "
        "Predictions are not current market valuations."
    )

    # ==============================================
    # LOAD DATA
    # ==============================================

    with st.spinner("Loading AutoScope analytics..."):

        df = load_final_dataset()

        clustered_df = load_clustered_dataset()

        summary = get_dataset_summary(df)

    # ==============================================
    # KEY PERFORMANCE INDICATORS
    # ==============================================

    st.markdown("## 📊 Market Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Vehicles",
        f"{summary['total_vehicles']:,}"
    )

    col2.metric(
        "Car Brands",
        summary["total_brands"]
    )

    col3.metric(
        "Car Models",
        summary["total_models"]
    )

    col4.metric(
        "Market Segments",
        clustered_df["final_cluster"].nunique()
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Average Price",
        f"£{summary['average_price']:,.0f}"
    )

    col6.metric(
        "Median Price",
        f"£{summary['median_price']:,.0f}"
    )

    col7.metric(
        "Average Mileage",
        f"{summary['average_mileage']:,.0f} mi"
    )

    col8.metric(
        "Vehicle Year Range",
        f"{summary['minimum_year']}–"
        f"{summary['maximum_year']}"
    )

    st.divider()

    # ==============================================
    # MARKET OVERVIEW CHARTS
    # ==============================================

    st.markdown("## 📈 Used Car Market Distribution")

    left_col, right_col = st.columns(2)

    # Brand distribution

    with left_col:

        brand_counts = (
            df["brand"]
            .value_counts()
            .reset_index()
        )

        brand_counts.columns = [
            "Brand",
            "Vehicles"
        ]

        fig_brand = px.bar(
            brand_counts,
            x="Brand",
            y="Vehicles",
            title="Vehicle Distribution by Brand",
            color="Vehicles",
            color_continuous_scale="Blues",
            template=PLOTLY_TEMPLATE
        )

        fig_brand.update_layout(
            coloraxis_showscale=False,
            height=420,
            paper_bgcolor=COLORS["background"],
            plot_bgcolor=COLORS["background"],
            xaxis_title="Car Brand",
            yaxis_title="Number of Vehicles"
        )

        st.plotly_chart(
            fig_brand,
            width="stretch"
        )

    # Market segment distribution

    with right_col:

        segment_counts = (
            clustered_df
            .groupby(
                ["final_cluster", "market_segment"]
            )
            .size()
            .reset_index(name="Vehicles")
        )

        segment_color_map = {
            row["market_segment"]:
                CLUSTER_COLORS[int(row["final_cluster"])]
            for _, row in segment_counts.iterrows()
        }

        fig_segment = px.pie(
            segment_counts,
            names="market_segment",
            values="Vehicles",
            color="market_segment",
            color_discrete_map=segment_color_map,
            hole=0.55,
            title="Market Segment Distribution",
            template=PLOTLY_TEMPLATE
        )

        fig_segment.update_traces(
            textposition="inside",
            textinfo="percent"
        )

        fig_segment.update_layout(
            height=420,
            paper_bgcolor=COLORS["background"],
            legend=dict(
                orientation="h",
                y=-0.15
            )
        )

        st.plotly_chart(
            fig_segment,
            width="stretch"
        )

    st.divider()

    # ==============================================
    # MACHINE LEARNING PERFORMANCE
    # ==============================================

    st.markdown("## 🤖 Machine Learning Performance")

    st.markdown("### Car Price Prediction")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Test R² Score",
        "0.9601"
    )

    m2.metric(
        "Test MAE",
        "£1,084.01"
    )

    m3.metric(
        "Test RMSE",
        "£1,941.62"
    )

    m4.metric(
        "Selected Model",
        "XGBoost"
    )

    st.caption(
        "The regression model explains approximately "
        "96.01% of the price variance in the held-out "
        "test dataset."
    )

    st.markdown("### Market Segmentation")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Selected Model",
        "K-Means"
    )

    c2.metric(
        "Silhouette Score",
        "0.2859"
    )

    c3.metric(
        "PCA 2D Variance",
        "71.27%"
    )

    c4.metric(
        "PCA 3D Variance",
        "86.82%"
    )

    st.caption(
        "Six market segments were identified using "
        "K-Means clustering. The silhouette score "
        "indicates modest cluster separation."
    )

    st.divider()

    # ==============================================
    # APPLICATION FEATURES
    # ==============================================

    st.markdown("## 🚀 Explore AutoScope")

    features = [

        (
            "📊 Market Dashboard",
            "Explore vehicle prices, brands, mileage, "
            "fuel types, and market trends."
        ),

        (
            "💰 Price Prediction",
            "Estimate used car prices using the "
            "tuned XGBoost model with SHAP explanations."
        ),

        (
            "🎯 Market Segmentation",
            "Identify vehicle market segments using "
            "the trained K-Means model."
        ),

        (
            "🌐 PCA Visualization",
            "Explore vehicle clusters through "
            "interactive PCA, t-SNE and hierarchical dendrogram visualizations."
        ),

        (
            "📈 Model Performance",
            "Compare machine learning models and "
            "evaluate regression, SHAP and clustering performance."
        ),

        (
            "💡 Business Insights",
            "Discover customer segments, market "
            "opportunities, and business insights."
        )
    ]

    for i in range(0, len(features), 3):

        columns = st.columns(3)

        for column, feature in zip(
            columns,
            features[i:i + 3]
        ):

            title, description = feature

            with column:

                st.markdown(
                    f"""
                    <div class="autoscope-card">
                        <h3>{title}</h3>
                        <p>{description}</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.info(
        "Use the sidebar to explore all eight AutoScope application pages. "
         "Discover market trends, predict vehicle prices, "
        "explore market segments, and generate actionable business insights."
    )
