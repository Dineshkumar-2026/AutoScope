"""
AutoScope - Interactive Market Dashboard

Dynamic filtering, market analysis,
interactive visualizations, and CSV export.
"""

import streamlit as st
import plotly.express as px

from src.config import (
    COLORS,
    PLOTLY_TEMPLATE,
    RANDOM_STATE
)

from src.data_loader import load_final_dataset


# ==================================================
# CHART STYLING
# ==================================================

def style_chart(fig):

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        height=420,
        margin=dict(l=20, r=20, t=60, b=40)
    )

    return fig


# ==================================================
# MARKET DASHBOARD
# ==================================================

def render():

    st.title("📊 Interactive Market Dashboard")

    st.markdown(
        "Explore the UK used car market through "
        "interactive filters, visualizations, "
        "and detailed vehicle statistics."
    )

    st.caption(
        "Historical vehicle data covering "
        "model years 1970–2020."
    )

    df = load_final_dataset()

    # ==============================================
    # FILTER SECTION
    # ==============================================

    st.markdown("## 🔍 Market Filters")

    with st.expander(
        "Customize your market analysis",
        expanded=True
    ):

        f1, f2, f3, f4 = st.columns(4)

        with f1:

            brands = sorted(
                df["brand"].unique().tolist()
            )

            selected_brands = st.multiselect(
                "Car Brand",
                options=brands,
                placeholder="All brands"
            )

        # Dynamic model options

        brand_df = df

        if selected_brands:

            brand_df = df[
                df["brand"].isin(selected_brands)
            ]

        with f2:

            models = sorted(
                brand_df["model"].unique().tolist()
            )

            selected_models = st.multiselect(
                "Car Model",
                options=models,
                placeholder="All models"
            )

        with f3:

            selected_fuels = st.multiselect(
                "Fuel Type",
                options=sorted(
                    df["fuelType"].unique().tolist()
                ),
                placeholder="All fuel types"
            )

        with f4:

            selected_transmissions = st.multiselect(
                "Transmission",
                options=sorted(
                    df["transmission"].unique().tolist()
                ),
                placeholder="All transmissions"
            )

        r1, r2, r3 = st.columns(3)

        with r1:

            min_year = int(df["year"].min())
            max_year = int(df["year"].max())

            year_range = st.slider(
                "Manufacturing Year",
                min_value=min_year,
                max_value=max_year,
                value=(min_year, max_year)
            )

        with r2:

            min_price = int(df["price"].min())
            max_price = int(df["price"].max())

            price_range = st.slider(
                "Price Range (£)",
                min_value=min_price,
                max_value=max_price,
                value=(min_price, max_price)
            )

        with r3:

            min_mileage = int(df["mileage"].min())
            max_mileage = int(df["mileage"].max())

            mileage_range = st.slider(
                "Mileage Range (miles)",
                min_value=min_mileage,
                max_value=max_mileage,
                value=(min_mileage, max_mileage)
            )

    # ==============================================
    # APPLY FILTERS
    # ==============================================

    filtered_df = df.copy()

    if selected_brands:

        filtered_df = filtered_df[
            filtered_df["brand"].isin(
                selected_brands
            )
        ]

    if selected_models:

        filtered_df = filtered_df[
            filtered_df["model"].isin(
                selected_models
            )
        ]

    if selected_fuels:

        filtered_df = filtered_df[
            filtered_df["fuelType"].isin(
                selected_fuels
            )
        ]

    if selected_transmissions:

        filtered_df = filtered_df[
            filtered_df["transmission"].isin(
                selected_transmissions
            )
        ]

    filtered_df = filtered_df[
        filtered_df["year"].between(
            year_range[0],
            year_range[1]
        )
    ]

    filtered_df = filtered_df[
        filtered_df["price"].between(
            price_range[0],
            price_range[1]
        )
    ]

    filtered_df = filtered_df[
        filtered_df["mileage"].between(
            mileage_range[0],
            mileage_range[1]
        )
    ]

    # ==============================================
    # EMPTY DATA VALIDATION
    # ==============================================

    if filtered_df.empty:

        st.warning(
            "No vehicles match the selected filters. "
            "Please adjust your filter selections."
        )

        return

    st.success(
        f"Showing {len(filtered_df):,} vehicles "
        f"out of {len(df):,} total vehicles."
    )

    # ==============================================
    # DYNAMIC KPI CARDS
    # ==============================================

    st.markdown("## 📈 Market Overview")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric(
        "Filtered Vehicles",
        f"{len(filtered_df):,}"
    )

    k2.metric(
        "Average Price",
        f"£{filtered_df['price'].mean():,.0f}"
    )

    k3.metric(
        "Median Price",
        f"£{filtered_df['price'].median():,.0f}"
    )

    k4.metric(
        "Average Mileage",
        f"{filtered_df['mileage'].mean():,.0f} mi"
    )

    k5, k6, k7, k8 = st.columns(4)

    k5.metric(
        "Car Brands",
        filtered_df["brand"].nunique()
    )

    k6.metric(
        "Car Models",
        filtered_df["model"].nunique()
    )

    k7.metric(
        "Average MPG",
        f"{filtered_df['mpg'].mean():.2f}"
    )

    k8.metric(
        "Average Engine Size",
        f"{filtered_df['engineSize'].mean():.2f} L"
    )

    st.divider()

    # ==============================================
    # PRICE ANALYSIS
    # ==============================================

    st.markdown("## 💰 Price Analysis")

    left, right = st.columns(2)

    with left:

        fig_price = px.histogram(
            filtered_df,
            x="price",
            nbins=50,
            title="Vehicle Price Distribution",
            color_discrete_sequence=[
                COLORS["primary"]
            ],
            labels={"price": "Price (£)"}
        )

        fig_price.update_layout(
            yaxis_title="Number of Vehicles"
        )

        st.plotly_chart(
            style_chart(fig_price),
            width="stretch"
        )

    with right:

        brand_price = (
            filtered_df.groupby("brand")["price"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
        )

        fig_brand_price = px.bar(
            brand_price,
            x="brand",
            y="price",
            color="price",
            color_continuous_scale="Blues",
            title="Average Price by Brand",
            labels={
                "brand": "Car Brand",
                "price": "Average Price (£)"
            }
        )

        fig_brand_price.update_layout(
            coloraxis_showscale=False
        )

        st.plotly_chart(
            style_chart(fig_brand_price),
            width="stretch"
        )

    # ==============================================
    # MILEAGE AND YEAR ANALYSIS
    # ==============================================

    st.markdown("## 🚘 Vehicle Characteristics")

    left, right = st.columns(2)

    with left:

        sample_df = filtered_df.sample(
            n=min(10000, len(filtered_df)),
            random_state=RANDOM_STATE
        )

        fig_mileage = px.scatter(
            sample_df,
            x="mileage",
            y="price",
            color="brand",
            hover_data=[
                "model",
                "year",
                "fuelType"
            ],
            opacity=0.5,
            title="Price vs Mileage",
            labels={
                "mileage": "Mileage (miles)",
                "price": "Price (£)",
                "brand": "Brand"
            }
        )

        st.plotly_chart(
            style_chart(fig_mileage),
            width="stretch"
        )

        st.caption(
            f"Scatter plot displays "
            f"{len(sample_df):,} sampled vehicles."
        )

    with right:

        year_price = (
            filtered_df.groupby("year")["price"]
            .median()
            .reset_index()
            .sort_values("year")
        )

        fig_year = px.line(
            year_price,
            x="year",
            y="price",
            markers=True,
            title="Median Price by Vehicle Year",
            color_discrete_sequence=[
                COLORS["success"]
            ],
            labels={
                "year": "Vehicle Year",
                "price": "Median Price (£)"
            }
        )

        st.plotly_chart(
            style_chart(fig_year),
            width="stretch"
        )

        st.caption(
            "Compares vehicle model years, "
            "not historical price changes over time."
        )

    # ==============================================
    # FUEL AND TRANSMISSION ANALYSIS
    # ==============================================

    st.markdown("## ⛽ Fuel and Transmission Analysis")

    left, right = st.columns(2)

    with left:

        fuel_counts = (
            filtered_df["fuelType"]
            .value_counts()
            .reset_index()
        )

        fuel_counts.columns = [
            "Fuel Type",
            "Vehicles"
        ]

        fig_fuel = px.pie(
            fuel_counts,
            names="Fuel Type",
            values="Vehicles",
            hole=0.5,
            title="Fuel Type Distribution"
        )

        fig_fuel.update_traces(
            textinfo="percent"
        )

        st.plotly_chart(
            style_chart(fig_fuel),
            width="stretch"
        )

    with right:

        transmission_counts = (
            filtered_df["transmission"]
            .value_counts()
            .reset_index()
        )

        transmission_counts.columns = [
            "Transmission",
            "Vehicles"
        ]

        fig_transmission = px.pie(
            transmission_counts,
            names="Transmission",
            values="Vehicles",
            hole=0.5,
            title="Transmission Distribution"
        )

        fig_transmission.update_traces(
            textinfo="percent"
        )

        st.plotly_chart(
            style_chart(fig_transmission),
            width="stretch"
        )

    # ==============================================
    # PRICE COMPARISON
    # ==============================================

    st.markdown("## 📊 Price Comparison")

    left, right = st.columns(2)

    with left:

        fig_fuel_price = px.box(
            filtered_df,
            x="fuelType",
            y="price",
            color="fuelType",
            points=False,
            title="Price Distribution by Fuel Type",
            labels={
                "fuelType": "Fuel Type",
                "price": "Price (£)"
            }
        )

        fig_fuel_price.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            style_chart(fig_fuel_price),
            width="stretch"
        )

    with right:

        fig_transmission_price = px.box(
            filtered_df,
            x="transmission",
            y="price",
            color="transmission",
            points=False,
            title="Price Distribution by Transmission",
            labels={
                "transmission": "Transmission",
                "price": "Price (£)"
            }
        )

        fig_transmission_price.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            style_chart(fig_transmission_price),
            width="stretch"
        )

    st.divider()

    # ==============================================
    # FILTERED DATASET PREVIEW
    # ==============================================

    st.markdown("## 📋 Explore Vehicle Records")

    preview_rows = st.selectbox(
        "Number of records to display",
        options=[100, 500, 1000],
        index=0
    )

    st.dataframe(
        filtered_df.head(preview_rows),
        width="stretch",
        hide_index=True
    )

    st.caption(
        f"Displaying up to {preview_rows:,} records "
        f"from {len(filtered_df):,} filtered vehicles."
    )

    # ==============================================
    # CSV DOWNLOAD
    # ==============================================

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Filtered Dataset",
        data=csv_data,
        file_name="autoscope_filtered_market_data.csv",
        mime="text/csv"
    )

    st.info(
        "All statistics and charts automatically "
        "update according to your selected filters."
    )