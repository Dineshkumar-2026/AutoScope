import pandas as pd
import streamlit as st
import plotly.express as px

from src.config import COLORS, CLUSTER_COLORS
from src.data_loader import load_clustered_dataset, load_report


# =========================================================
# CHART STYLING
# =========================================================

def style_chart(fig, height=450):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["background"],
        font=dict(color=COLORS["text"]),
        height=height,
        margin=dict(l=20, r=20, t=60, b=30),
        legend_title_text=""
    )

    return fig


# =========================================================
# BUSINESS INSIGHTS PAGE
# =========================================================

def render():

    st.title("💡 Business Insights Dashboard")

    st.markdown(
        """
        Transform used car market analytics and machine
        learning results into actionable insights for
        dealerships, buyers and automotive market analysts.
        """
    )

    st.info(
        "Business insights are based on the historical UK "
        "used car dataset. Listing representation does not "
        "directly measure customer demand, sales volume "
        "or profitability."
    )

    # =====================================================
    # LOAD DATA
    # =====================================================

    try:

        df = load_clustered_dataset()

        profiles = load_report(
            "cluster_business_summary.csv"
        )

    except Exception as error:

        st.error(f"Unable to load business data: {error}")
        return

    segment_colors = {
        row["Market_Segment"]: CLUSTER_COLORS[
            int(row["Cluster_ID"])
        ]
        for _, row in profiles.iterrows()
    }

    # =====================================================
    # SECTION 1: EXECUTIVE SUMMARY
    # =====================================================

    st.subheader("📋 Executive Business Summary")

    total_vehicles = len(df)

    total_listing_value = df["price"].sum()

    largest_segment = profiles.loc[
        profiles["Vehicle_Count"].idxmax()
    ]

    premium_segment = profiles.loc[
        profiles["Average_Price"].idxmax()
    ]

    economical_segment = profiles.loc[
        profiles["Average_MPG"].idxmax()
    ]

    budget_segment = profiles.loc[
        profiles["Average_Price"].idxmin()
    ]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Vehicles",
        f"{total_vehicles:,}"
    )

    col2.metric(
        "Total Listed Vehicle Value",
        f"£{total_listing_value / 1_000_000:,.2f}M"
    )

    col3.metric(
        "Average Vehicle Price",
        f"£{df['price'].mean():,.0f}"
    )

    col4.metric(
        "Market Segments",
        df["market_segment"].nunique()
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Car Brands",
        df["brand"].nunique()
    )

    col2.metric(
        "Car Models",
        df["model"].nunique()
    )

    col3.metric(
        "Average Fuel Efficiency",
        f"{df['mpg'].mean():.2f} MPG"
    )

    col4.metric(
        "Median Vehicle Price",
        f"£{df['price'].median():,.0f}"
    )

    st.caption(
        "Total listed vehicle value is the sum of observed "
        "vehicle prices, not realized sales revenue."
    )

    st.divider()

    # =====================================================
    # SECTION 2: KEY BUSINESS OPPORTUNITIES
    # =====================================================

    st.subheader("🎯 Key Market Opportunities")

    opportunities = [
        {
            "title": "Largest Represented Segment",
            "segment": largest_segment["Market_Segment"],
            "value": (
                f"{largest_segment['Market_Share_Percentage']:.2f}%"
            ),
            "description": (
                "Largest share of historical listings. "
                "A useful starting point for broad inventory "
                "planning, subject to demand validation."
            ),
            "color": COLORS["primary"]
        },
        {
            "title": "Premium Vehicle Opportunity",
            "segment": premium_segment["Market_Segment"],
            "value": (
                f"£{premium_segment['Average_Price']:,.0f}"
            ),
            "description": (
                "Highest average listed price. Suitable "
                "for exploring premium vehicle positioning."
            ),
            "color": COLORS["accent"]
        },
        {
            "title": "Fuel Efficiency Opportunity",
            "segment": economical_segment["Market_Segment"],
            "value": (
                f"{economical_segment['Average_MPG']:.2f} MPG"
            ),
            "description": (
                "Highest average fuel efficiency. Relevant "
                "for cost-conscious vehicle buyers."
            ),
            "color": COLORS["success"]
        },
        {
            "title": "Budget Vehicle Opportunity",
            "segment": budget_segment["Market_Segment"],
            "value": (
                f"£{budget_segment['Average_Price']:,.0f}"
            ),
            "description": (
                "Lowest average listed price. Relevant "
                "for affordability-focused inventory."
            ),
            "color": COLORS["warning"]
        }
    ]

    columns = st.columns(2)

    for index, opportunity in enumerate(opportunities):

        with columns[index % 2]:

            st.html(
                f'<div class="autoscope-card" '
                f'style="border-left: 4px solid '
                f'{opportunity["color"]}; margin-bottom: 15px;">'
                f'<h4>{opportunity["title"]}</h4>'
                f'<h3 style="color:{opportunity["color"]};">'
                f'{opportunity["value"]}</h3>'
                f'<strong>{opportunity["segment"]}</strong>'
                f'<p>{opportunity["description"]}</p>'
                f'</div>'
            )

    st.divider()

    # =====================================================
    # BUSINESS INSIGHT TABS
    # =====================================================

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Market Segments",
        "🚘 Brand Intelligence",
        "💰 Pricing Intelligence",
        "⛽ Fuel Efficiency",
        "📦 Inventory Strategy"
    ])

    # =====================================================
    # TAB 1: MARKET SEGMENT INTELLIGENCE
    # =====================================================

    with tab1:

        st.subheader("Market Segment Intelligence")

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                profiles,
                names="Market_Segment",
                values="Vehicle_Count",
                color="Market_Segment",
                color_discrete_map=segment_colors,
                hole=0.55,
                title="Market Segment Representation"
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent"
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            fig = px.bar(
                profiles.sort_values("Average_Price"),
                x="Average_Price",
                y="Market_Segment",
                orientation="h",
                color="Market_Segment",
                color_discrete_map=segment_colors,
                text_auto=".0f",
                title="Average Vehicle Price by Segment"
            )

            fig.update_layout(showlegend=False)
            fig.update_xaxes(title="Average Price (£)")

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        segment_value = (
            df.groupby("market_segment")["price"]
            .sum()
            .reset_index(name="Total_Listed_Value")
        )

        segment_value["Listed_Value_Millions"] = (
            segment_value["Total_Listed_Value"]
            / 1_000_000
        )

        fig = px.bar(
            segment_value.sort_values(
                "Listed_Value_Millions"
            ),
            x="Listed_Value_Millions",
            y="market_segment",
            orientation="h",
            color="market_segment",
            color_discrete_map=segment_colors,
            text_auto=".2f",
            title="Total Listed Vehicle Value by Segment"
        )

        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="Listed Value (£ Millions)")
        fig.update_yaxes(title="Market Segment")

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

        st.subheader("Segment Positioning Matrix")

        fig = px.scatter(
            profiles,
            x="Average_Price",
            y="Average_MPG",
            size="Vehicle_Count",
            color="Market_Segment",
            color_discrete_map=segment_colors,
            hover_data=[
                "Average_Age",
                "Average_Mileage",
                "Market_Share_Percentage"
            ],
            size_max=65,
            title="Price vs Fuel Efficiency by Market Segment"
        )

        fig.update_xaxes(title="Average Price (£)")
        fig.update_yaxes(title="Average MPG")

        st.plotly_chart(
            style_chart(fig, 550),
            width="stretch"
        )

        st.caption(
            "Bubble size represents the number of vehicles "
            "in each historical market segment."
        )

        st.subheader("Complete Market Segment Summary")

        st.dataframe(
            profiles.round(2),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "📥 Download Market Segment Insights",
            profiles.to_csv(index=False),
            file_name="autoscope_segment_insights.csv",
            mime="text/csv"
        )

    # =====================================================
    # TAB 2: BRAND INTELLIGENCE
    # =====================================================

    with tab2:

        st.subheader("Brand-Level Market Intelligence")

        brand_summary = (
            df.groupby("brand")
            .agg(
                Vehicle_Count=("price", "size"),
                Average_Price=("price", "mean"),
                Median_Price=("price", "median"),
                Average_Mileage=("mileage", "mean"),
                Average_MPG=("mpg", "mean"),
                Total_Listed_Value=("price", "sum")
            )
            .reset_index()
        )

        brand_summary["Market_Share_Percentage"] = (
            brand_summary["Vehicle_Count"]
            / total_vehicles * 100
        )

        brand_summary["Listed_Value_Millions"] = (
            brand_summary["Total_Listed_Value"]
            / 1_000_000
        )

        largest_brand = brand_summary.loc[
            brand_summary["Vehicle_Count"].idxmax()
        ]

        highest_median_brand = brand_summary.loc[
            brand_summary["Median_Price"].idxmax()
        ]

        efficient_brand = brand_summary.loc[
            brand_summary["Average_MPG"].idxmax()
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Most Represented Brand",
            largest_brand["brand"],
            f"{largest_brand['Vehicle_Count']:,} vehicles",
            delta_color="off"
        )

        col2.metric(
            "Highest Median Price",
            highest_median_brand["brand"],
            f"£{highest_median_brand['Median_Price']:,.0f}",
            delta_color="off"
        )

        col3.metric(
            "Highest Average MPG",
            efficient_brand["brand"],
            f"{efficient_brand['Average_MPG']:.2f} MPG",
            delta_color="off"
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                brand_summary.sort_values(
                    "Vehicle_Count"
                ),
                x="Vehicle_Count",
                y="brand",
                orientation="h",
                color="Vehicle_Count",
                color_continuous_scale="Blues",
                text_auto=True,
                title="Vehicle Representation by Brand"
            )

            fig.update_layout(coloraxis_showscale=False)

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            fig = px.bar(
                brand_summary.sort_values(
                    "Median_Price"
                ),
                x="Median_Price",
                y="brand",
                orientation="h",
                color="Median_Price",
                color_continuous_scale="Viridis",
                text_auto=".0f",
                title="Median Vehicle Price by Brand"
            )

            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(title="Median Price (£)")

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        fig = px.bar(
            brand_summary.sort_values(
                "Listed_Value_Millions"
            ),
            x="Listed_Value_Millions",
            y="brand",
            orientation="h",
            color_discrete_sequence=[COLORS["accent"]],
            text_auto=".2f",
            title="Total Listed Vehicle Value by Brand"
        )

        fig.update_xaxes(title="Listed Value (£ Millions)")

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

        st.subheader("Brand and Market Segment Distribution")

        brand_segment = (
            df.groupby(
                ["brand", "market_segment"]
            )
            .size()
            .reset_index(name="Vehicle_Count")
        )

        fig = px.bar(
            brand_segment,
            x="brand",
            y="Vehicle_Count",
            color="market_segment",
            color_discrete_map=segment_colors,
            barmode="stack",
            title="Market Segment Composition by Brand"
        )

        st.plotly_chart(
            style_chart(fig, 500),
            width="stretch"
        )

        st.subheader("Brand Intelligence Report")

        st.dataframe(
            brand_summary.sort_values(
                "Vehicle_Count",
                ascending=False
            ).round(2),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "📥 Download Brand Intelligence",
            brand_summary.to_csv(index=False),
            file_name="autoscope_brand_intelligence.csv",
            mime="text/csv"
        )

    # =====================================================
    # TAB 3: PRICING INTELLIGENCE
    # =====================================================

    with tab3:

        st.subheader("Vehicle Pricing Intelligence")

        pricing_df = df.copy()

        price_labels = [
            "Under £10,000",
            "£10,000–£19,999",
            "£20,000–£29,999",
            "£30,000–£49,999",
            "£50,000 and above"
        ]

        pricing_df["Price_Category"] = pd.cut(
            pricing_df["price"],
            bins=[
                0,
                10000,
                20000,
                30000,
                50000,
                float("inf")
            ],
            labels=price_labels,
            right=False,
            include_lowest=True
        )

        pricing_summary = (
            pricing_df.groupby(
                "Price_Category",
                observed=True
            )
            .agg(
                Vehicle_Count=("price", "size"),
                Average_Price=("price", "mean"),
                Average_Mileage=("mileage", "mean"),
                Average_MPG=("mpg", "mean")
            )
            .reset_index()
        )

        pricing_summary["Market_Share_Percentage"] = (
            pricing_summary["Vehicle_Count"]
            / total_vehicles * 100
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Minimum Price",
            f"£{df['price'].min():,.0f}"
        )

        col2.metric(
            "Median Price",
            f"£{df['price'].median():,.0f}"
        )

        col3.metric(
            "Average Price",
            f"£{df['price'].mean():,.0f}"
        )

        col4.metric(
            "Maximum Price",
            f"£{df['price'].max():,.0f}"
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                pricing_summary,
                x="Price_Category",
                y="Vehicle_Count",
                color="Price_Category",
                text_auto=True,
                title="Vehicle Distribution by Price Category",
                category_orders={
                    "Price_Category": price_labels
                }
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            fig = px.pie(
                pricing_summary,
                names="Price_Category",
                values="Vehicle_Count",
                hole=0.55,
                title="Price Category Representation"
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        fig = px.box(
            df,
            x="market_segment",
            y="price",
            color="market_segment",
            color_discrete_map=segment_colors,
            points=False,
            title="Price Distribution Across Market Segments"
        )

        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="Market Segment")
        fig.update_yaxes(title="Vehicle Price (£)")

        st.plotly_chart(
            style_chart(fig, 550),
            width="stretch"
        )

        st.subheader("Explore Vehicles by Budget")

        minimum_price = int(df["price"].min())
        maximum_price = int(df["price"].max())

        budget = st.slider(
            "Maximum Vehicle Budget (£)",
            min_value=minimum_price,
            max_value=maximum_price,
            value=min(20000, maximum_price),
            step=100
        )

        affordable = df[
            df["price"] <= budget
        ].copy()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Matching Vehicles",
            f"{len(affordable):,}"
        )

        col2.metric(
            "Available Dataset Share",
            f"{len(affordable) / total_vehicles * 100:.2f}%"
        )

        col3.metric(
            "Available Brands",
            affordable["brand"].nunique()
        )

        if not affordable.empty:

            affordable_segments = (
                affordable["market_segment"]
                .value_counts()
                .rename_axis("Market_Segment")
                .reset_index(name="Vehicle_Count")
            )

            fig = px.bar(
                affordable_segments,
                x="Vehicle_Count",
                y="Market_Segment",
                orientation="h",
                color="Market_Segment",
                color_discrete_map=segment_colors,
                text_auto=True,
                title="Available Segments Within Selected Budget"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

            st.dataframe(
                affordable[
                    [
                        "brand",
                        "model",
                        "year",
                        "price",
                        "mileage",
                        "fuelType",
                        "mpg",
                        "market_segment"
                    ]
                ].sort_values("price").head(100),
                width="stretch",
                hide_index=True
            )

        else:

            st.warning(
                "No vehicles match the selected budget."
            )

        st.download_button(
            "📥 Download Vehicles Within Budget",
            affordable.to_csv(index=False),
            file_name="autoscope_budget_vehicles.csv",
            mime="text/csv"
        )

        st.subheader("Price Category Summary")

        st.dataframe(
            pricing_summary.round(2),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "📥 Download Pricing Intelligence",
            pricing_summary.to_csv(index=False),
            file_name="autoscope_pricing_intelligence.csv",
            mime="text/csv"
        )

    # =====================================================
    # TAB 4: FUEL EFFICIENCY INTELLIGENCE
    # =====================================================

    with tab4:

        st.subheader("Fuel Efficiency and Ownership Insights")

        fuel_summary = (
            df.groupby("fuelType")
            .agg(
                Vehicle_Count=("price", "size"),
                Average_Price=("price", "mean"),
                Median_Price=("price", "median"),
                Average_MPG=("mpg", "mean"),
                Average_Tax=("tax", "mean"),
                Average_Engine_Size=("engineSize", "mean")
            )
            .reset_index()
        )

        fuel_summary["Market_Share_Percentage"] = (
            fuel_summary["Vehicle_Count"]
            / total_vehicles * 100
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                profiles.sort_values("Average_MPG"),
                x="Average_MPG",
                y="Market_Segment",
                orientation="h",
                color="Market_Segment",
                color_discrete_map=segment_colors,
                text_auto=".2f",
                title="Average MPG by Market Segment"
            )

            fig.update_layout(showlegend=False)

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            fig = px.bar(
                fuel_summary.sort_values(
                    "Average_MPG"
                ),
                x="Average_MPG",
                y="fuelType",
                orientation="h",
                color_discrete_sequence=[
                    COLORS["success"]
                ],
                text_auto=".2f",
                title="Reported Average MPG by Fuel Type"
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.bar(
                fuel_summary.sort_values(
                    "Average_Tax"
                ),
                x="Average_Tax",
                y="fuelType",
                orientation="h",
                color_discrete_sequence=[
                    COLORS["warning"]
                ],
                text_auto=".2f",
                title="Average Recorded Tax by Fuel Type"
            )

            fig.update_xaxes(title="Average Tax (£)")

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            fig = px.pie(
                fuel_summary,
                names="fuelType",
                values="Vehicle_Count",
                hole=0.55,
                title="Fuel Type Representation"
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        st.subheader("Fuel Efficiency vs Vehicle Price")

        fuel_segment = (
            df.groupby(
                ["market_segment", "fuelType"]
            )
            .agg(
                Average_Price=("price", "mean"),
                Average_MPG=("mpg", "mean"),
                Vehicle_Count=("price", "size")
            )
            .reset_index()
        )

        # Reduce the influence of very small groups.

        fuel_segment = fuel_segment[
            fuel_segment["Vehicle_Count"] >= 30
        ]

        fig = px.scatter(
            fuel_segment,
            x="Average_Price",
            y="Average_MPG",
            size="Vehicle_Count",
            color="fuelType",
            hover_name="market_segment",
            size_max=60,
            title="Fuel Efficiency and Price Positioning"
        )

        fig.update_xaxes(title="Average Price (£)")
        fig.update_yaxes(title="Reported Average MPG")

        st.plotly_chart(
            style_chart(fig, 550),
            width="stretch"
        )

        st.caption(
            "Only segment and fuel-type combinations "
            "containing at least 30 vehicles are shown."
        )

        st.warning(
            "Reported MPG values may include imputed data "
            "and are not necessarily comparable across "
            "different powertrains. Actual ownership costs "
            "also depend on fuel prices, insurance, "
            "maintenance and applicable tax rules."
        )

        st.subheader("Fuel Intelligence Report")

        st.dataframe(
            fuel_summary.round(2),
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "📥 Download Fuel Intelligence",
            fuel_summary.to_csv(index=False),
            file_name="autoscope_fuel_intelligence.csv",
            mime="text/csv"
        )

    # =====================================================
    # TAB 5: INVENTORY STRATEGY
    # =====================================================

    with tab5:

        st.subheader("Dealership Inventory Strategy")

        st.markdown(
            """
            Explore a hypothetical dealership inventory
            allocation based on the observed historical
            market segment distribution.
            """
        )

        inventory_size = st.slider(
            "Planned Inventory Size",
            min_value=10,
            max_value=1000,
            value=100,
            step=10
        )

        inventory = profiles[
            [
                "Cluster_ID",
                "Market_Segment",
                "Vehicle_Count",
                "Market_Share_Percentage",
                "Average_Price"
            ]
        ].copy()

        inventory["Exact_Allocation"] = (
            inventory["Vehicle_Count"]
            / inventory["Vehicle_Count"].sum()
            * inventory_size
        )

        inventory["Planned_Vehicles"] = (
            inventory["Exact_Allocation"].astype(int)
        )

        inventory["Allocation_Remainder"] = (
            inventory["Exact_Allocation"]
            - inventory["Planned_Vehicles"]
        )

        # Largest remainder allocation ensures that the
        # planned vehicle counts sum to the selected size.

        remaining = int(
            inventory_size
            - inventory["Planned_Vehicles"].sum()
        )

        remainder_indices = (
            inventory.nlargest(
                remaining,
                "Allocation_Remainder"
            ).index
        )

        inventory.loc[
            remainder_indices,
            "Planned_Vehicles"
        ] += 1

        inventory["Estimated_Listed_Value"] = (
            inventory["Planned_Vehicles"]
            * inventory["Average_Price"]
        )

        total_inventory_value = (
            inventory["Estimated_Listed_Value"].sum()
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Planned Vehicles",
            f"{inventory['Planned_Vehicles'].sum():,}"
        )

        col2.metric(
            "Estimated Listed Value",
            f"£{total_inventory_value:,.0f}"
        )

        col3.metric(
            "Represented Segments",
            int(
                (inventory["Planned_Vehicles"] > 0).sum()
            )
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                inventory,
                names="Market_Segment",
                values="Planned_Vehicles",
                color="Market_Segment",
                color_discrete_map=segment_colors,
                hole=0.55,
                title="Illustrative Inventory Allocation"
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            fig = px.bar(
                inventory.sort_values(
                    "Estimated_Listed_Value"
                ),
                x="Estimated_Listed_Value",
                y="Market_Segment",
                orientation="h",
                color="Market_Segment",
                color_discrete_map=segment_colors,
                text_auto=".0f",
                title="Estimated Listed Value by Segment"
            )

            fig.update_layout(showlegend=False)
            fig.update_xaxes(title="Listed Value (£)")

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        inventory_report = inventory.drop(
            columns=[
                "Exact_Allocation",
                "Allocation_Remainder"
            ]
        )

        st.subheader("Inventory Allocation Report")

        st.dataframe(
            inventory_report.round(2),
            width="stretch",
            hide_index=True
        )

        st.warning(
            "This allocation is an illustrative scenario "
            "based on historical listing proportions. "
            "It is not an optimized inventory recommendation. "
            "Estimated listed value is not acquisition cost, "
            "working capital requirement or expected revenue."
        )

        st.download_button(
            "📥 Download Inventory Allocation",
            inventory_report.to_csv(index=False),
            file_name="autoscope_inventory_strategy.csv",
            mime="text/csv"
        )

        # =================================================
        # SEGMENT-SPECIFIC BUSINESS STRATEGIES
        # =================================================

        st.subheader("Segment-Specific Business Strategies")

        strategies = {
            0: {
                "customer": "Long-distance and mid-range buyers",
                "strategy": (
                    "Explore diesel-oriented inventory and "
                    "emphasize mileage, service history "
                    "and vehicle suitability."
                ),
                "risk": (
                    "Check diesel restrictions, emissions "
                    "requirements and maintenance costs."
                )
            },
            1: {
                "customer": "Premium and performance buyers",
                "strategy": (
                    "Explore specialist premium inventory "
                    "and detailed vehicle condition reports."
                ),
                "risk": (
                    "Higher vehicle values may increase "
                    "capital exposure and pricing risk."
                )
            },
            2: {
                "customer": "Fuel-cost-conscious buyers",
                "strategy": (
                    "Highlight fuel efficiency and recorded "
                    "tax characteristics."
                ),
                "risk": (
                    "Validate real-world fuel economy and "
                    "maintenance requirements."
                )
            },
            3: {
                "customer": "Everyday and affordability-focused buyers",
                "strategy": (
                    "Explore broad everyday inventory "
                    "and transparent price comparisons."
                ),
                "risk": (
                    "Validate local demand and competitive "
                    "pricing before purchasing stock."
                )
            },
            4: {
                "customer": "Budget-conscious buyers",
                "strategy": (
                    "Offer transparent condition assessments "
                    "and affordable vehicle options."
                ),
                "risk": (
                    "Higher mileage may increase repair "
                    "and maintenance exposure."
                )
            },
            5: {
                "customer": "Nearly-new vehicle buyers",
                "strategy": (
                    "Highlight low mileage, vehicle age "
                    "and available warranty information."
                ),
                "risk": (
                    "Monitor depreciation and competition "
                    "from new vehicle offers."
                )
            }
        }

        for _, segment in profiles.sort_values(
            "Cluster_ID"
        ).iterrows():

            cluster_id = int(segment["Cluster_ID"])

            strategy = strategies.get(cluster_id, {})

            with st.expander(
                f"🚘 {segment['Market_Segment']}"
            ):

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Dataset Share",
                    f"{segment['Market_Share_Percentage']:.2f}%"
                )

                col2.metric(
                    "Average Price",
                    f"£{segment['Average_Price']:,.0f}"
                )

                col3.metric(
                    "Average MPG",
                    f"{segment['Average_MPG']:.2f}"
                )

                st.markdown(
                    f"**Potential Customer Group:** "
                    f"{strategy.get('customer', 'Not specified')}"
                )

                st.success(
                    "Potential Strategy: "
                    + strategy.get("strategy", "")
                )

                st.warning(
                    "Business Risk: "
                    + strategy.get("risk", "")
                )

        st.caption(
            "Potential customer groups and business "
            "strategies are qualitative interpretations, "
            "not measured customer behavior."
        )

    # =====================================================
    # FINAL BUSINESS RECOMMENDATIONS
    # =====================================================

    st.divider()

    st.subheader("🚀 Strategic Business Recommendations")

    recommendations = [
        (
            "Inventory Planning",
            "Use historical segment representation as a "
            "starting point, then validate current demand."
        ),
        (
            "Competitive Pricing",
            "Compare similar vehicles using brand, model, "
            "year, mileage and condition."
        ),
        (
            "Customer Targeting",
            "Develop segment-specific marketing based on "
            "affordability, efficiency and premium features."
        ),
        (
            "Risk Management",
            "Review high-mileage vehicles, unusual prices "
            "and large model prediction errors."
        ),
        (
            "Data-Driven Decision Making",
            "Combine predictive analytics with current "
            "sales, inventory and market information."
        )
    ]

    for title, description in recommendations:

        st.markdown(
            f"**{title}** — {description}"
        )

    with st.expander("📚 Business Analysis Limitations"):

        st.markdown(
            """
            - Historical vehicle records cover manufacturing
              years from 1970 to 2020.
            - Listing representation is not equivalent
              to sales volume or customer demand.
            - Listed prices do not represent profit margins.
            - Customer demographics and purchasing behavior
              are not available.
            - Fuel efficiency and tax values may include
              imputed observations.
            - Clustering identifies statistical vehicle
              groups, not confirmed customer segments.
            - Current market data is required before making
              real-world inventory or pricing decisions.
            """
        )

    st.divider()

    st.caption(
        "AutoScope | Business Intelligence | "
        "Market Strategy • Pricing • Inventory • Segmentation"
    )