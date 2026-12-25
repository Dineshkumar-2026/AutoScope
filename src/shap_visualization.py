"""
AutoScope - SHAP Visualization Engine

Interactive individual and global
SHAP explanations using Plotly.
"""

import plotly.graph_objects as go


# ==================================================
# VISUALIZATION CONFIGURATION
# ==================================================

BACKGROUND = "#0B1120"
TEXT_COLOR = "#F1F5F9"
GRID_COLOR = "#253247"
POSITIVE_COLOR = "#22C55E"
NEGATIVE_COLOR = "#EF4444"
PRIMARY_COLOR = "#38BDF8"

FEATURE_LABELS = {
    "brand": "Brand",
    "model": "Model",
    "year": "Manufacturing Year",
    "transmission": "Transmission",
    "mileage": "Mileage",
    "fuelType": "Fuel Type",
    "tax": "Road Tax",
    "mpg": "Fuel Efficiency (MPG)",
    "engineSize": "Engine Size",
    "car_age": "Vehicle Age",
    "mileage_per_year": "Mileage per Year"
}


# ==================================================
# COMMON CHART STYLING
# ==================================================

def apply_chart_style(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BACKGROUND,
        plot_bgcolor=BACKGROUND,
        font=dict(
            family="Arial",
            size=13,
            color=TEXT_COLOR
        ),
        title_font=dict(
            size=22,
            color=TEXT_COLOR
        ),
        hoverlabel=dict(
            bgcolor="#111827",
            font_color=TEXT_COLOR,
            font_size=13
        ),
        showlegend=False
    )

    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        automargin=True
    )

    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR,
        automargin=True
    )

    return fig


# ==================================================
# INDIVIDUAL SHAP WATERFALL CHART
# ==================================================

def create_shap_waterfall(shap_result):

    df = shap_result["explanation"].copy()

    base_value = shap_result["base_value"]

    predicted_price = shap_result[
        "predicted_price"
    ]

    labels = ["Base Value"]

    values = [base_value]

    measures = ["absolute"]

    bar_text = [
        f"£{base_value:,.2f}"
    ]

    hover_details = [
        f"Model baseline: £{base_value:,.2f}"
    ]

    running_total = base_value

    for _, row in df.iterrows():

        feature = FEATURE_LABELS.get(
            row["Feature"],
            row["Feature"]
        )

        contribution = float(
            row["SHAP_Contribution"]
        )

        running_total += contribution

        labels.append(feature)

        values.append(contribution)

        measures.append("relative")

        bar_text.append(
            f"{contribution:+,.2f}"
        )

        hover_details.append(
            f"Feature value: "
            f"{str(row['Feature_Value']).strip()}"
            f"<br>SHAP contribution: "
            f"{contribution:+,.2f} GBP"
            f"<br>Cumulative value: "
            f"£{running_total:,.2f}"
        )

    labels.append("Predicted Price")

    values.append(0)

    measures.append("total")

    bar_text.append(
        f"£{predicted_price:,.2f}"
    )

    hover_details.append(
        f"Final prediction: "
        f"£{predicted_price:,.2f}"
    )

    fig = go.Figure(

        go.Waterfall(

            orientation="v",

            measure=measures,

            x=labels,

            y=values,

            text=bar_text,

            textposition="outside",

            textfont=dict(
                color=TEXT_COLOR,
                size=12
            ),

            customdata=hover_details,

            increasing=dict(
                marker=dict(
                    color=POSITIVE_COLOR
                )
            ),

            decreasing=dict(
                marker=dict(
                    color=NEGATIVE_COLOR
                )
            ),

            totals=dict(
                marker=dict(
                    color=PRIMARY_COLOR
                )
            ),

            connector=dict(
                line=dict(
                    color="#94A3B8",
                    dash="dot"
                )
            ),

            hovertemplate=(
                "<b>%{x}</b><br>"
                "%{customdata}"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title="Individual Vehicle Price Explanation",

        height=650,

        margin=dict(
            l=70,
            r=40,
            t=90,
            b=160
        ),

        xaxis=dict(
            tickangle=-45,
            showgrid=False
        ),

        yaxis=dict(
            title="Vehicle Price (£)",
            tickprefix="£",
            separatethousands=True
        )
    )

    return apply_chart_style(fig)


# ==================================================
# GLOBAL SHAP FEATURE IMPORTANCE
# ==================================================

def create_global_shap_chart(importance_df):

    df = importance_df.copy()

    df = df.sort_values(
        "Mean_Absolute_SHAP",
        ascending=True
    )

    df["Display_Feature"] = (
        df["Feature"]
        .map(FEATURE_LABELS)
        .fillna(df["Feature"])
    )

    fig = go.Figure(

        go.Bar(

            x=df["Mean_Absolute_SHAP"],

            y=df["Display_Feature"],

            orientation="h",

            customdata=df[
                "Importance_Percentage"
            ],

            marker=dict(

                color=df["Mean_Absolute_SHAP"],

                colorscale=[
                    [0, "#1E40AF"],
                    [0.5, "#2563EB"],
                    [1, "#38BDF8"]
                ],

                showscale=False
            ),

            text=[
                f"{value:.2f}%"
                for value in df[
                    "Importance_Percentage"
                ]
            ],

            textposition="outside",

            textfont=dict(
                color=TEXT_COLOR,
                size=13
            ),

            cliponaxis=False,

            hovertemplate=(
                "<b>%{y}</b><br>"
                "Mean Absolute SHAP: "
                "£%{x:,.2f}<br>"
                "Importance: "
                "%{customdata:.2f}%"
                "<extra></extra>"
            )
        )
    )

    fig.update_layout(

        title="Global SHAP Feature Importance",

        height=600,

        margin=dict(
            l=190,
            r=90,
            t=90,
            b=70
        ),

        xaxis=dict(

            title="Mean Absolute SHAP Value (£)",

            tickprefix="£",

            range=[
                0,
                df["Mean_Absolute_SHAP"].max()
                * 1.25
            ]
        ),

        yaxis=dict(
            title="",
            showgrid=False
        )
    )

    return apply_chart_style(fig)