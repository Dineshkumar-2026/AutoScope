"""
AutoScope - Advanced Visualization Module

Interactive PCA, t-SNE and hierarchical
clustering visualizations.
"""

import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from scipy.cluster.hierarchy import dendrogram


# ==================================================
# VISUALIZATION CONFIGURATION
# ==================================================

ALGORITHM_COLUMNS = {
    "K-Means": "KMeans_Cluster",
    "Hierarchical": "Hierarchical_Cluster",
    "DBSCAN": "DBSCAN_Cluster"
}

CLUSTER_COLOR_MAP = {
    "Cluster 0": "#38BDF8",
    "Cluster 1": "#A78BFA",
    "Cluster 2": "#22C55E",
    "Cluster 3": "#F59E0B",
    "Cluster 4": "#F87171",
    "Cluster 5": "#2DD4BF",
    "Noise": "#94A3B8"
}

BACKGROUND_COLOR = "#0B1120"
TEXT_COLOR = "#F1F5F9"
GRID_COLOR = "#253247"

HOVER_DATA = {
    "brand": True,
    "model": True,
    "year": True,
    "price": ":,.2f",
    "mileage": ":,",
    "fuelType": True,
    "engineSize": True,
    "Original_Row_ID": True
}


# ==================================================
# PREPARE CLUSTER LABELS
# ==================================================

def prepare_visualization_data(df, algorithm):

    if algorithm not in ALGORITHM_COLUMNS:

        raise ValueError(
            f"Unsupported algorithm: {algorithm}"
        )

    plot_df = df.copy()

    cluster_column = ALGORITHM_COLUMNS[algorithm]

    plot_df["Cluster_Label"] = (
        plot_df[cluster_column].map(
            lambda value: (
                "Noise"
                if value == -1
                else f"Cluster {int(value)}"
            )
        )
    )

    return plot_df


# ==================================================
# COMMON CHART STYLING
# ==================================================

def apply_visualization_style(fig, height=650):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor=BACKGROUND_COLOR,
        plot_bgcolor=BACKGROUND_COLOR,

        font=dict(
            family="Arial",
            size=13,
            color=TEXT_COLOR
        ),

        title_font=dict(
            size=22,
            color=TEXT_COLOR
        ),

        height=height,

        margin=dict(
            l=60,
            r=40,
            t=85,
            b=60
        ),

        legend=dict(
            title="Cluster",
            bgcolor="rgba(0,0,0,0)"
        ),

        hoverlabel=dict(
            bgcolor="#111827",
            font_color=TEXT_COLOR
        )
    )

    fig.update_xaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR
    )

    fig.update_yaxes(
        gridcolor=GRID_COLOR,
        zerolinecolor=GRID_COLOR
    )

    return fig


# ==================================================
# INTERACTIVE t-SNE SCATTER PLOT
# ==================================================

def create_tsne_scatter(
    df,
    algorithm="K-Means",
    opacity=0.75
):

    plot_df = prepare_visualization_data(
        df,
        algorithm
    )

    fig = px.scatter(
        plot_df,

        x="TSNE1",
        y="TSNE2",

        color="Cluster_Label",

        color_discrete_map=CLUSTER_COLOR_MAP,

        category_orders={
            "Cluster_Label": list(CLUSTER_COLOR_MAP)
        },

        hover_data=HOVER_DATA,

        opacity=opacity,

        title=f"t-SNE Visualization - {algorithm}",

        labels={
            "TSNE1": "t-SNE Dimension 1",
            "TSNE2": "t-SNE Dimension 2",
            "Cluster_Label": "Cluster"
        },

        render_mode="webgl"
    )

    fig.update_traces(
        marker=dict(size=6)
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1
    )

    return apply_visualization_style(fig)


# ==================================================
# INTERACTIVE 2D PCA SCATTER PLOT
# ==================================================

def create_pca_scatter_2d(
    df,
    algorithm="K-Means",
    opacity=0.75
):

    plot_df = prepare_visualization_data(
        df,
        algorithm
    )

    fig = px.scatter(
        plot_df,

        x="PC1",
        y="PC2",

        color="Cluster_Label",

        color_discrete_map=CLUSTER_COLOR_MAP,

        category_orders={
            "Cluster_Label": list(CLUSTER_COLOR_MAP)
        },

        hover_data=HOVER_DATA,

        opacity=opacity,

        title=f"2D PCA Visualization - {algorithm}",

        labels={
            "PC1": "Principal Component 1",
            "PC2": "Principal Component 2",
            "Cluster_Label": "Cluster"
        },

        render_mode="webgl"
    )

    fig.update_traces(
        marker=dict(size=6)
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1
    )

    return apply_visualization_style(fig)


# ==================================================
# INTERACTIVE 3D PCA SCATTER PLOT
# ==================================================

def create_pca_scatter_3d(
    df,
    algorithm="K-Means",
    opacity=0.75
):

    plot_df = prepare_visualization_data(
        df,
        algorithm
    )

    fig = px.scatter_3d(
        plot_df,

        x="PC1",
        y="PC2",
        z="PC3",

        color="Cluster_Label",

        color_discrete_map=CLUSTER_COLOR_MAP,

        category_orders={
            "Cluster_Label": list(CLUSTER_COLOR_MAP)
        },

        hover_data=HOVER_DATA,

        opacity=opacity,

        title=f"3D PCA Visualization - {algorithm}",

        labels={
            "PC1": "Principal Component 1",
            "PC2": "Principal Component 2",
            "PC3": "Principal Component 3",
            "Cluster_Label": "Cluster"
        }
    )

    fig.update_traces(
        marker=dict(size=4)
    )

    fig.update_layout(
        scene=dict(

            xaxis=dict(
                backgroundcolor=BACKGROUND_COLOR,
                gridcolor=GRID_COLOR
            ),

            yaxis=dict(
                backgroundcolor=BACKGROUND_COLOR,
                gridcolor=GRID_COLOR
            ),

            zaxis=dict(
                backgroundcolor=BACKGROUND_COLOR,
                gridcolor=GRID_COLOR
            ),

            aspectmode="data"
        )
    )

    return apply_visualization_style(
        fig,
        height=750
    )


# ==================================================
# HIERARCHICAL CLUSTERING DENDROGRAM
# ==================================================

def create_hierarchical_dendrogram(
    linkage_matrix,
    max_leaves=30
):

    linkage_matrix = np.asarray(
        linkage_matrix,
        dtype=float
    )

    if (
        linkage_matrix.ndim != 2
        or linkage_matrix.shape[1] != 4
    ):

        raise ValueError(
            "Invalid hierarchical linkage matrix."
        )

    if not np.isfinite(linkage_matrix).all():

        raise ValueError(
            "Linkage matrix contains invalid values."
        )

    if not 2 <= max_leaves <= linkage_matrix.shape[0] + 1:

        raise ValueError(
            "Invalid number of dendrogram leaves."
        )

    dendrogram_data = dendrogram(
        linkage_matrix,

        truncate_mode="lastp",

        p=max_leaves,

        show_leaf_counts=True,

        no_plot=True
    )

    fig = go.Figure()

    for x_values, y_values in zip(
        dendrogram_data["icoord"],
        dendrogram_data["dcoord"]
    ):

        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines",

                line=dict(
                    color="#38BDF8",
                    width=2
                ),

                hoverinfo="skip",
                showlegend=False
            )
        )

    leaf_labels = dendrogram_data["ivl"]

    tick_positions = [
        5 + 10 * index
        for index in range(len(leaf_labels))
    ]

    fig.update_layout(
        title="Hierarchical Clustering - Ward Dendrogram",

        xaxis=dict(
            title="Vehicles or Contracted Groups",
            tickmode="array",
            tickvals=tick_positions,
            ticktext=leaf_labels,
            tickangle=-45
        ),

        yaxis=dict(
            title="Ward Linkage Distance"
        ),

        showlegend=False
    )

    return apply_visualization_style(
        fig,
        height=600
    )