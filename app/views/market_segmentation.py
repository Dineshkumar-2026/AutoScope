"""
AutoScope - Market Segmentation Page

Interactive vehicle segmentation using K-Means,
market segment profiles and comparison charts.
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from src.data_loader import (
    load_clustered_dataset,
    load_report
)

from src.clustering import predict_vehicle_segment

from src.config import (
    REFERENCE_YEAR,
    CLUSTER_COLORS
)


# ==================================================
# CHART STYLING
# ==================================================

def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="#F1F5F9",
        height=420,
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20
        )
    )

    return fig


# ==================================================
# MARKET SEGMENTATION PAGE
# ==================================================

def render():

    st.title("🎯 Intelligent Market Segmentation")

    st.markdown(
        "Discover vehicle market segments using "
        "our trained K-Means clustering model."
    )

    st.info(
        "Market segments are based on historical "
        "UK used car data with a 2020 reference year."
    )

    # Load historical clustered data

    df = load_clustered_dataset()

    profiles = load_report(
        "cluster_profiles.csv"
    )

    # ==============================================
    # MARKET OVERVIEW
    # ==============================================

    st.markdown("## 📊 Market Overview")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Total Vehicles",
        f"{len(df):,}"
    )

    m2.metric(
        "Market Segments",
        df["final_cluster"].nunique()
    )

    m3.metric(
        "Average Vehicle Price",
        f"£{df['price'].mean():,.0f}"
    )

    m4.metric(
        "Clustering Model",
        "K-Means"
    )

    st.divider()

    # ==============================================
    # VEHICLE SEGMENT PREDICTION
    # ==============================================

    st.markdown("## 🚘 Predict Vehicle Market Segment")

    st.caption(
        "Enter a known or estimated historical "
        "vehicle price and its specifications."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        price = st.number_input(
            "Vehicle Price (£)",
            min_value=1.0,
            max_value=float(df["price"].max()),
            value=16064.15,
            step=500.0,
            format="%.2f"
        )

    with col2:

        year = st.number_input(
            "Manufacturing Year",
            min_value=1970,
            max_value=REFERENCE_YEAR,
            value=2017,
            step=1
        )

    with col3:

        mileage = st.number_input(
            "Mileage (miles)",
            min_value=0,
            max_value=int(df["mileage"].max()),
            value=50000,
            step=1000
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        tax = st.number_input(
            "Annual Road Tax (£)",
            min_value=0,
            max_value=int(df["tax"].max()),
            value=150,
            step=10
        )

    with col5:

        mpg = st.number_input(
            "Fuel Efficiency (MPG)",
            min_value=float(df["mpg"].min()),
            max_value=float(df["mpg"].max()),
            value=60.0,
            step=1.0,
            format="%.2f"
        )

    with col6:

        engine_size = st.number_input(
            "Engine Size (L)",
            min_value=0.0,
            max_value=float(df["engineSize"].max()),
            value=2.0,
            step=0.1,
            format="%.1f"
        )

    vehicle_data = {
        "price": float(price),
        "year": int(year),
        "mileage": int(mileage),
        "tax": int(tax),
        "mpg": float(mpg),
        "engineSize": float(engine_size)
    }

    predict_button = st.button(
        "🚀 Predict Market Segment",
        type="primary",
        width="stretch"
    )

    # ==============================================
    # SEGMENT PREDICTION RESULT
    # ==============================================

    if predict_button:

        try:

            with st.spinner(
                "Analyzing vehicle market segment..."
            ):

                result = predict_vehicle_segment(
                    vehicle_data
                )

            cluster_id = result["cluster_id"]

            segment_name = result["market_segment"]

            segment_color = CLUSTER_COLORS.get(
                cluster_id,
                "#38BDF8"
            )

            st.success(
                "Market segment prediction completed "
                "successfully!"
            )

            st.markdown("## 🎯 Predicted Market Segment")

            st.html(
                f'<div class="autoscope-hero" '
                f'style="text-align:center;">'
                f'<p style="color:#CBD5E1; font-size:18px;">'
                f'Assigned Market Segment</p>'
                f'<div style="font-size:36px; '
                f'font-weight:800; color:{segment_color};">'
                f'{segment_name}</div>'
                f'<p style="color:#94A3B8;">'
                f'Cluster {cluster_id} | K-Means Clustering'
                f'</p></div>'
            )

            # ======================================
            # PREDICTION METRICS
            # ======================================

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Cluster ID",
                cluster_id
            )

            p2.metric(
                "Vehicle Age in 2020",
                f"{result['car_age']} years"
            )

            p3.metric(
                "Centroid Distance",
                f"{result['centroid_distance']:.4f}"
            )

            st.caption(
                "Centroid distance measures distance "
                "from the assigned cluster center in "
                "transformed, standardized feature space. "
                "It is not a confidence score."
            )

            # ======================================
            # SELECTED SEGMENT STATISTICS
            # ======================================

            selected_profile = profiles[
                profiles["Cluster_ID"] == cluster_id
            ]

            if not selected_profile.empty:

                profile = selected_profile.iloc[0]

                st.markdown(
                    "## 📋 Assigned Segment Profile"
                )

                s1, s2, s3, s4 = st.columns(4)

                s1.metric(
                    "Vehicles in Segment",
                    f"{int(profile['Vehicle_Count']):,}"
                )

                s2.metric(
                    "Market Share",
                    f"{profile['Market_Share_Percentage']:.2f}%"
                )

                s3.metric(
                    "Average Price",
                    f"£{profile['Average_Price']:,.0f}"
                )

                s4.metric(
                    "Average Mileage",
                    f"{profile['Average_Mileage']:,.0f} mi"
                )

                s5, s6, s7, s8 = st.columns(4)

                s5.metric(
                    "Average Age",
                    f"{profile['Average_Age']:.2f} years"
                )

                s6.metric(
                    "Average MPG",
                    f"{profile['Average_MPG']:.2f}"
                )

                s7.metric(
                    "Average Engine Size",
                    f"{profile['Average_Engine_Size']:.2f} L"
                )

                s8.metric(
                    "Average Road Tax",
                    f"£{profile['Average_Tax']:,.0f}"
                )

                # ==================================
                # VEHICLE VS SEGMENT COMPARISON
                # ==================================

                st.markdown(
                    "## 🔍 Your Vehicle vs Market Segment"
                )

                comparison_df = pd.DataFrame({

                    "Feature": [
                        "Price (£)",
                        "Age (years)",
                        "Mileage (miles)",
                        "Road Tax (£)",
                        "Fuel Efficiency (MPG)",
                        "Engine Size (L)"
                    ],

                    "Your Vehicle": [
                        price,
                        result["car_age"],
                        mileage,
                        tax,
                        mpg,
                        engine_size
                    ],

                    "Segment Average": [
                        profile["Average_Price"],
                        profile["Average_Age"],
                        profile["Average_Mileage"],
                        profile["Average_Tax"],
                        profile["Average_MPG"],
                        profile["Average_Engine_Size"]
                    ]
                })

                comparison_df["Difference"] = (
                    comparison_df["Your Vehicle"] -
                    comparison_df["Segment Average"]
                )

                st.dataframe(
                    comparison_df.round(2),
                    hide_index=True,
                    width="stretch"
                )

            # ======================================
            # PCA COORDINATES
            # ======================================

            with st.expander(
                "View PCA Coordinates"
            ):

                pc1, pc2, pc3 = st.columns(3)

                pc1.metric(
                    "PC1",
                    f"{result['PC1']:.4f}"
                )

                pc2.metric(
                    "PC2",
                    f"{result['PC2']:.4f}"
                )

                pc3.metric(
                    "PC3",
                    f"{result['PC3']:.4f}"
                )

            st.info(
                "Market segments represent statistical "
                "groups of similar vehicles. They are "
                "not guaranteed vehicle classifications."
            )

        except Exception as error:

            st.error(
                f"Segmentation failed: {error}"
            )

    st.divider()

    # ==============================================
    # ALL MARKET SEGMENT PROFILES
    # ==============================================

    st.markdown("## 📚 Explore All Market Segments")

    st.markdown(
        "Explore the characteristics of the six "
        "vehicle market segments discovered by K-Means."
    )

    for start in range(0, len(profiles), 3):

        columns = st.columns(3)

        for column, (_, profile) in zip(
            columns,
            profiles.iloc[start:start + 3].iterrows()
        ):

            cluster_id = int(
                profile["Cluster_ID"]
            )

            color = CLUSTER_COLORS.get(
                cluster_id,
                "#38BDF8"
            )

            with column:

                st.html(
                    f'<div class="autoscope-card" '
                    f'style="border-top:4px solid {color};'
                    f'min-height:250px;">'
                    f'<p style="color:{color};">'
                    f'CLUSTER {cluster_id}</p>'
                    f'<h3>{profile["Market_Segment"]}</h3>'
                    f'<p>Vehicles: '
                    f'<b>{int(profile["Vehicle_Count"]):,}</b></p>'
                    f'<p>Market Share: '
                    f'<b>{profile["Market_Share_Percentage"]:.2f}%</b></p>'
                    f'<p>Average Price: '
                    f'<b>£{profile["Average_Price"]:,.0f}</b></p>'
                    f'<p>Average Mileage: '
                    f'<b>{profile["Average_Mileage"]:,.0f} mi</b></p>'
                    f'<p>Average MPG: '
                    f'<b>{profile["Average_MPG"]:.2f}</b></p>'
                    f'</div>'
                )

    st.divider()

    # ==============================================
    # MARKET SEGMENT COMPARISON CHARTS
    # ==============================================

    st.markdown("## 📈 Market Segment Analytics")

    color_mapping = {
        row["Market_Segment"]:
        CLUSTER_COLORS.get(
            int(row["Cluster_ID"]),
            "#38BDF8"
        )
        for _, row in profiles.iterrows()
    }

    chart1, chart2 = st.columns(2)

    # Market share donut chart

    with chart1:

        fig = px.pie(
            profiles,
            names="Market_Segment",
            values="Vehicle_Count",
            color="Market_Segment",
            color_discrete_map=color_mapping,
            hole=0.55,
            title="Vehicle Market Share"
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    # Average price comparison

    with chart2:

        fig = px.bar(
            profiles.sort_values("Average_Price"),
            x="Average_Price",
            y="Market_Segment",
            orientation="h",
            color="Market_Segment",
            color_discrete_map=color_mapping,
            title="Average Price by Market Segment",
            labels={
                "Average_Price": "Average Price (£)",
                "Market_Segment": "Market Segment"
            }
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    chart3, chart4 = st.columns(2)

    # Average mileage comparison

    with chart3:

        fig = px.bar(
            profiles.sort_values("Average_Mileage"),
            x="Average_Mileage",
            y="Market_Segment",
            orientation="h",
            color="Market_Segment",
            color_discrete_map=color_mapping,
            title="Average Mileage by Market Segment",
            labels={
                "Average_Mileage": "Mileage (miles)",
                "Market_Segment": "Market Segment"
            }
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    # Fuel efficiency comparison

    with chart4:

        fig = px.bar(
            profiles.sort_values("Average_MPG"),
            x="Average_MPG",
            y="Market_Segment",
            orientation="h",
            color="Market_Segment",
            color_discrete_map=color_mapping,
            title="Fuel Efficiency by Market Segment",
            labels={
                "Average_MPG": "Average MPG",
                "Market_Segment": "Market Segment"
            }
        )

        fig.update_layout(showlegend=False)

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    # ==============================================
    # COMPLETE SEGMENT PROFILE TABLE
    # ==============================================

    st.markdown("## 📑 Market Segment Profile Report")

    st.dataframe(
        profiles.round(2),
        hide_index=True,
        width="stretch"
    )

    st.download_button(
        label="📥 Download Market Segment Report",
        data=profiles.to_csv(index=False).encode("utf-8"),
        file_name="autoscope_market_segment_profiles.csv",
        mime="text/csv",
        width="stretch"
    )

    st.divider()

    # ==============================================
    # CLUSTERING MODEL PERFORMANCE
    # ==============================================

    st.markdown("## 🤖 Clustering Model Performance")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Silhouette Score",
        "0.2859"
    )

    k2.metric(
        "Davies-Bouldin Index",
        "1.1320"
    )

    k3.metric(
        "Calinski-Harabasz",
        "36,055.19"
    )

    k4.metric(
        "Number of Clusters",
        "6"
    )

    st.caption(
        "Metrics are from the clustering notebook. "
        "The silhouette score indicates modest "
        "cluster separation with some overlap."
    )

    with st.expander(
        "How does market segmentation work?"
    ):

        st.markdown(
            """
            1. Collect six vehicle input features.
            2. Validate numerical input values.
            3. Calculate vehicle age using 2020.
            4. Apply original feature transformations.
            5. Transform features using the saved scaler.
            6. Assign the nearest K-Means cluster.
            7. Retrieve the corresponding market segment.
            8. Generate PCA coordinates for visualization.
            """
        )