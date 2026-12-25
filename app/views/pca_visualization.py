"""
AutoScope - Interactive PCA Visualization

Provides 2D and 3D cluster visualization,
explained variance analysis, feature loadings,
cluster centroids and interactive filters.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_loader import load_clustered_dataset, load_visualization_dataset, load_report
from src.model_loader import load_tsne_metadata, load_hierarchical_linkage
from src.visualization import (
    ALGORITHM_COLUMNS, CLUSTER_COLOR_MAP, create_tsne_scatter,
    create_pca_scatter_2d, create_pca_scatter_3d,
    create_hierarchical_dendrogram
)

from src.model_loader import (
    load_pca_model,
    load_clustering_model,
    load_cluster_mapping,
    load_clustering_config
)

from src.config import (
    CLUSTER_COLORS,
    RANDOM_STATE,
    VISUALIZATION_SAMPLE_SIZE
)


# ==================================================
# CHART STYLING
# ==================================================

def style_chart(fig, height=500):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        font_color="#F1F5F9",
        height=height,
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20
        )
    )

    return fig


# ==================================================
# PCA VISUALIZATION PAGE
# ==================================================

def render_production_pca():

    st.title("🌐 Interactive PCA Visualization")

    st.markdown(
        "Explore vehicle market segments in "
        "two-dimensional and three-dimensional "
        "principal component space."
    )

    st.info(
        "Principal Component Analysis reduces six "
        "transformed and standardized vehicle features "
        "into fewer dimensions for visualization. "
        "K-Means clustering was performed using all "
        "six features, not only the PCA components."
    )

    # ==============================================
    # LOAD TRAINED ARTIFACTS
    # ==============================================

    df = load_clustered_dataset()

    pca_model = load_pca_model()

    clustering_model = load_clustering_model()

    cluster_mapping = load_cluster_mapping()

    config = load_clustering_config()

    explained_variance = (
        pca_model.explained_variance_ratio_
    )

    cumulative_variance = np.cumsum(
        explained_variance
    )

    color_mapping = {
        name: CLUSTER_COLORS.get(
            cluster_id,
            "#38BDF8"
        )
        for cluster_id, name
        in cluster_mapping.items()
    }

    # ==============================================
    # PCA OVERVIEW
    # ==============================================

    st.markdown("## 📊 PCA Overview")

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
        "2D Explained Variance",
        f"{cumulative_variance[1] * 100:.2f}%"
    )

    m4.metric(
        "3D Explained Variance",
        f"{cumulative_variance[2] * 100:.2f}%"
    )

    st.divider()

    # ==============================================
    # VISUALIZATION FILTERS
    # ==============================================

    st.markdown("## 🎛️ Visualization Controls")

    col1, col2 = st.columns([2, 1])

    with col1:

        segment_options = [
            cluster_mapping[key]
            for key in sorted(cluster_mapping)
        ]

        selected_segments = st.multiselect(
            "Select Market Segments",
            options=segment_options,
            default=segment_options
        )

    with col2:

        sample_size = st.selectbox(
            "Maximum Visualization Records",
            options=[
                1000,
                5000,
                10000,
                15000,
                25000
            ],
            index=3
        )

    c1, c2 = st.columns(2)

    with c1:

        show_centroids = st.checkbox(
            "Show Cluster Centroids",
            value=True
        )

    with c2:

        point_opacity = st.slider(
            "Data Point Opacity",
            min_value=0.1,
            max_value=1.0,
            value=0.65,
            step=0.05
        )

    # Filter selected market segments

    filtered_df = df[
        df["market_segment"].isin(
            selected_segments
        )
    ].copy()

    # Sample records for browser performance

    if len(filtered_df) > sample_size:

        visualization_df = filtered_df.sample(
            n=sample_size,
            random_state=RANDOM_STATE
        )

    else:

        visualization_df = filtered_df.copy()

    st.caption(
        f"Displaying {len(visualization_df):,} "
        f"of {len(filtered_df):,} matching vehicles."
    )

    # ==============================================
    # PROJECT CLUSTER CENTROIDS INTO PCA SPACE
    # ==============================================

    centroid_coordinates = pca_model.transform(
        clustering_model.cluster_centers_
    )

    centroid_df = pd.DataFrame({

        "Cluster_ID": range(
            len(centroid_coordinates)
        ),

        "PC1": centroid_coordinates[:, 0],

        "PC2": centroid_coordinates[:, 1],

        "PC3": centroid_coordinates[:, 2]

    })

    centroid_df["Market_Segment"] = (
        centroid_df["Cluster_ID"]
        .map(cluster_mapping)
    )

    selected_centroids = centroid_df[
        centroid_df["Market_Segment"].isin(
            selected_segments
        )
    ]

    st.divider()

    # ==============================================
    # INTERACTIVE 2D AND 3D VISUALIZATIONS
    # ==============================================

    st.markdown(
        "## 🔍 Interactive Cluster Visualization"
    )

    if visualization_df.empty:

        st.warning(
            "Select at least one market segment "
            "to display the cluster visualizations."
        )

    else:

        tab2d, tab3d = st.tabs([
            "📊 2D PCA Visualization",
            "🌐 3D PCA Visualization"
        ])

        # ==========================================
        # 2D PCA SCATTER PLOT
        # ==========================================

        with tab2d:

            fig_2d = px.scatter(

                visualization_df,

                x="PC1",

                y="PC2",

                color="market_segment",

                color_discrete_map=color_mapping,

                opacity=point_opacity,

                hover_name="model",

                hover_data={

                    "brand": True,
                    "year": True,
                    "price": ":,.0f",
                    "mileage": ":,.0f",
                    "mpg": ":.2f",
                    "engineSize": ":.1f",
                    "PC1": ":.3f",
                    "PC2": ":.3f"

                },

                title=(
                    "2D PCA - Vehicle Market Segments"
                ),

                labels={

                    "PC1": (
                        f"PC1 "
                        f"({explained_variance[0] * 100:.2f}%)"
                    ),

                    "PC2": (
                        f"PC2 "
                        f"({explained_variance[1] * 100:.2f}%)"
                    ),

                    "market_segment": "Market Segment",

                    "price": "Price (£)",

                    "mileage": "Mileage"

                },

                render_mode="webgl"
            )

            fig_2d.update_traces(
                marker=dict(size=5)
            )

            # Add cluster centroids

            if show_centroids:

                fig_2d.add_trace(

                    go.Scatter(

                        x=selected_centroids["PC1"],

                        y=selected_centroids["PC2"],

                        mode="markers+text",

                        name="Cluster Centroids",

                        text=[
                            f"C{i}"
                            for i in
                            selected_centroids["Cluster_ID"]
                        ],

                        textposition="top center",

                        marker=dict(
                            size=16,
                            color="white",
                            symbol="x",
                            line=dict(
                                width=2,
                                color="black"
                            )
                        ),

                        hovertext=selected_centroids[
                            "Market_Segment"
                        ],

                        hovertemplate=(
                            "%{hovertext}"
                            "<extra>Centroid</extra>"
                        )
                    )
                )

            fig_2d.update_layout(
                legend=dict(
                    orientation="h",
                    y=-0.18
                )
            )

            st.plotly_chart(
                style_chart(fig_2d, height=650),
                width="stretch",
                key="pca_scatter_2d"
            )

            st.caption(
                f"The first two principal components "
                f"retain "
                f"{cumulative_variance[1] * 100:.2f}% "
                f"of the original transformed feature "
                f"variance."
            )

        # ==========================================
        # 3D PCA SCATTER PLOT
        # ==========================================

        with tab3d:

            fig_3d = px.scatter_3d(

                visualization_df,

                x="PC1",

                y="PC2",

                z="PC3",

                color="market_segment",

                color_discrete_map=color_mapping,

                opacity=point_opacity,

                hover_name="model",

                hover_data={

                    "brand": True,
                    "year": True,
                    "price": ":,.0f",
                    "mileage": ":,.0f",
                    "mpg": ":.2f",
                    "engineSize": ":.1f",
                    "PC1": ":.3f",
                    "PC2": ":.3f",
                    "PC3": ":.3f"

                },

                title=(
                    "3D PCA - Vehicle Market Segments"
                ),

                labels={

                    "PC1": (
                        f"PC1 "
                        f"({explained_variance[0] * 100:.2f}%)"
                    ),

                    "PC2": (
                        f"PC2 "
                        f"({explained_variance[1] * 100:.2f}%)"
                    ),

                    "PC3": (
                        f"PC3 "
                        f"({explained_variance[2] * 100:.2f}%)"
                    ),

                    "market_segment": "Market Segment",

                    "price": "Price (£)"

                }
            )

            fig_3d.update_traces(
                marker=dict(size=3)
            )

            # Add 3D cluster centroids

            if show_centroids:

                fig_3d.add_trace(

                    go.Scatter3d(

                        x=selected_centroids["PC1"],

                        y=selected_centroids["PC2"],

                        z=selected_centroids["PC3"],

                        mode="markers+text",

                        name="Cluster Centroids",

                        text=[
                            f"C{i}"
                            for i in
                            selected_centroids["Cluster_ID"]
                        ],

                        textposition="top center",

                        marker=dict(
                            size=8,
                            color="white",
                            symbol="diamond",
                            line=dict(
                                width=2,
                                color="black"
                            )
                        ),

                        hovertext=selected_centroids[
                            "Market_Segment"
                        ],

                        hovertemplate=(
                            "%{hovertext}"
                            "<extra>Centroid</extra>"
                        )
                    )
                )

            fig_3d.update_layout(

                scene=dict(

                    xaxis=dict(
                        backgroundcolor="#111827",
                        gridcolor="#334155"
                    ),

                    yaxis=dict(
                        backgroundcolor="#111827",
                        gridcolor="#334155"
                    ),

                    zaxis=dict(
                        backgroundcolor="#111827",
                        gridcolor="#334155"
                    ),

                    camera=dict(
                        eye=dict(
                            x=1.5,
                            y=1.5,
                            z=1.2
                        )
                    )

                ),

                legend=dict(
                    orientation="h",
                    y=-0.08
                )
            )

            st.plotly_chart(
                style_chart(fig_3d, height=750),
                width="stretch",
                key="pca_scatter_3d"
            )

            st.caption(
                "Drag the chart to rotate the 3D view. "
                "Use the mouse wheel to zoom. "
                f"The first three components retain "
                f"{cumulative_variance[2] * 100:.2f}% "
                f"of the transformed feature variance."
            )

    st.divider()

    # ==============================================
    # EXPLAINED VARIANCE ANALYSIS
    # ==============================================

    st.markdown("## 📈 Explained Variance Analysis")

    component_names = [

        f"PC{i + 1}"

        for i in range(
            len(explained_variance)
        )

    ]

    variance_df = pd.DataFrame({

        "Component": component_names,

        "Explained Variance (%)":
            explained_variance * 100,

        "Cumulative Variance (%)":
            cumulative_variance * 100

    })

    v1, v2 = st.columns(2)

    with v1:

        fig_variance = px.bar(

            variance_df,

            x="Component",

            y="Explained Variance (%)",

            text_auto=".2f",

            title="Individual Explained Variance",

            color_discrete_sequence=[
                "#38BDF8"
            ]
        )

        fig_variance.update_traces(
            textposition="outside"
        )

        fig_variance.update_yaxes(
            range=[
                0,
                max(explained_variance * 100) * 1.2
            ]
        )

        st.plotly_chart(
            style_chart(fig_variance),
            width="stretch",
            key="pca_individual_variance"
        )

    with v2:

        fig_cumulative = px.line(

            variance_df,

            x="Component",

            y="Cumulative Variance (%)",

            markers=True,

            title="Cumulative Explained Variance",

            color_discrete_sequence=[
                "#22C55E"
            ]
        )

        fig_cumulative.add_hline(
            y=80,
            line_dash="dash",
            line_color="#F59E0B",
            annotation_text="80% Threshold"
        )

        fig_cumulative.add_hline(
            y=90,
            line_dash="dash",
            line_color="#A78BFA",
            annotation_text="90% Threshold"
        )

        fig_cumulative.update_yaxes(
            range=[0, 105]
        )

        st.plotly_chart(
            style_chart(fig_cumulative),
            width="stretch",
            key="pca_cumulative_variance"
        )

    # Calculate required component counts

    components_80 = int(
        np.searchsorted(
            cumulative_variance,
            0.80
        ) + 1
    )

    components_90 = int(
        np.searchsorted(
            cumulative_variance,
            0.90
        ) + 1
    )

    a1, a2 = st.columns(2)

    a1.metric(
        "Components for 80% Variance",
        components_80
    )

    a2.metric(
        "Components for 90% Variance",
        components_90
    )

    st.dataframe(
        variance_df.round(2),
        hide_index=True,
        width="stretch"
    )

    st.divider()

    # ==============================================
    # PCA FEATURE LOADING HEATMAP
    # ==============================================

    st.markdown("## 🔥 PCA Feature Loading Heatmap")

    feature_names = config["features"]

    loadings_df = pd.DataFrame(

        pca_model.components_.T,

        index=feature_names,

        columns=component_names
    )

    fig_heatmap = px.imshow(

        loadings_df,

        text_auto=".2f",

        aspect="auto",

        color_continuous_scale="RdBu_r",

        zmin=-1,

        zmax=1,

        labels={
            "x": "Principal Component",
            "y": "Original Feature",
            "color": "Loading"
        },

        title="Feature Contributions to PCA Components"
    )

    st.plotly_chart(
        style_chart(fig_heatmap, height=500),
        width="stretch",
        key="pca_loading_heatmap"
    )

    st.caption(
        "Larger absolute loading values indicate "
        "stronger contributions to a principal "
        "component. Positive and negative values "
        "represent opposite directions. PCA component "
        "signs are arbitrary."
    )

    # ==============================================
    # PRINCIPAL COMPONENT INTERPRETATION
    # ==============================================

    st.markdown(
        "## 🧠 Principal Component Interpretation"
    )

    interpretation_columns = st.columns(3)

    for i, column in enumerate(
        interpretation_columns
    ):

        component = f"PC{i + 1}"

        strongest_features = (

            loadings_df[component]

            .abs()

            .sort_values(ascending=False)

            .head(3)

            .index

        )

        with column:

            st.markdown(
                f"### {component}"
            )

            st.metric(
                "Explained Variance",
                f"{explained_variance[i] * 100:.2f}%"
            )

            st.markdown(
                "**Strongest feature loadings**"
            )

            for feature in strongest_features:

                loading = loadings_df.loc[
                    feature,
                    component
                ]

                st.write(
                    f"{feature}: {loading:+.3f}"
                )

    st.divider()

    # ==============================================
    # CLUSTER CENTROID REPORT
    # ==============================================

    st.markdown("## 🎯 Cluster Centroid Coordinates")

    st.dataframe(
        centroid_df.round(4),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "These coordinates are generated by projecting "
        "the trained K-Means cluster centers into "
        "the saved PCA space."
    )

    # ==============================================
    # DOWNLOAD PCA DATA
    # ==============================================

    st.markdown("## 📥 Download PCA Reports")

    d1, d2, d3 = st.columns(3)

    with d1:

        st.download_button(

            label="Explained Variance CSV",

            data=variance_df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name=(
                "autoscope_pca_explained_variance.csv"
            ),

            mime="text/csv",

            width="stretch"
        )

    with d2:

        st.download_button(

            label="Feature Loadings CSV",

            data=loadings_df.to_csv(
                index=True,
                index_label="Feature"
            ).encode("utf-8"),

            file_name=(
                "autoscope_pca_feature_loadings.csv"
            ),

            mime="text/csv",

            width="stretch"
        )

    with d3:

        st.download_button(

            label="Cluster Centroids CSV",

            data=centroid_df.to_csv(
                index=False
            ).encode("utf-8"),

            file_name=(
                "autoscope_pca_centroids.csv"
            ),

            mime="text/csv",

            width="stretch"
        )

    st.divider()

    # ==============================================
    # PCA LIMITATIONS
    # ==============================================

    with st.expander(
        "Understanding PCA and Cluster Visualization"
    ):

        st.markdown(
            """
            - PCA is an unsupervised dimensionality
              reduction technique.

            - It identifies directions of maximum
              variance in transformed feature space.

            - PC1 captures the largest proportion
              of variance.

            - PC2 and PC3 capture additional variance
              along orthogonal directions.

            - K-Means cluster assignments were generated
              using all six transformed features.

            - PCA is used here for visualization,
              not for retraining the clustering model.

            - Some overlap between market segments
              is expected.

            - Explained variance is not classification
              or prediction accuracy.
            """
        )

def render_advanced_comparison():
    st.header("Interactive PCA and t-SNE Comparison")
    st.info("All three algorithms use the same fixed 5,000-vehicle sample. Sample cluster IDs are not production market segment IDs. PCA coordinates use the saved production PCA projection; t-SNE coordinates are precomputed.")
    df = load_visualization_dataset()
    metadata = load_tsne_metadata()
    algorithm = st.selectbox("Clustering algorithm", list(ALGORITHM_COLUMNS), key="advanced_algorithm")
    column = ALGORITHM_COLUMNS[algorithm]
    noise = int((df[column] == -1).sum())
    a, b, c, d = st.columns(4)
    a.metric("Sample vehicles", f"{len(df):,}")
    b.metric("Clusters", df.loc[df[column] != -1, column].nunique())
    c.metric("Noise points", noise)
    d.metric("Coverage", f"{100 * (len(df)-noise)/len(df):.2f}%")
    view = st.radio("Visualization", ["t-SNE 2D", "PCA 2D", "PCA 3D", "Ward dendrogram"], horizontal=True, key="advanced_view")
    if view == "Ward dendrogram":
        st.caption("Ward hierarchical clustering tree for the fixed sample, regardless of the selected scatter algorithm. Parenthesized leaf labels represent contracted group sizes.")
        leaves = st.slider("Displayed leaves", 10, 50, 30, key="advanced_leaves")
        fig = create_hierarchical_dendrogram(load_hierarchical_linkage(), max_leaves=leaves)
    else:
        opacity = st.slider("Point opacity", 0.1, 1.0, 0.75, 0.05, key="advanced_opacity")
        creators = {"t-SNE 2D": create_tsne_scatter, "PCA 2D": create_pca_scatter_2d, "PCA 3D": create_pca_scatter_3d}
        fig = creators[view](df, algorithm, opacity=opacity)
    st.plotly_chart(fig, width="stretch", key="advanced_scatter")
    if view == "t-SNE 2D":
        st.caption(f"Perplexity: {metadata['perplexity']} | KL divergence: {metadata['kl_divergence']:.6f}. t-SNE emphasizes local neighborhoods; global distances and cluster sizes can be misleading. No out-of-sample transform is provided.")
    elif view.startswith("PCA"):
        st.caption("PCA is a linear projection. Cluster assignments were computed in the six-dimensional transformed feature space, not on the displayed coordinates.")
    st.subheader(f"{algorithm} — Sample Cluster Distribution")
    distribution = df.groupby(column).size().rename("Vehicles").reset_index()
    distribution["Cluster"] = distribution[column].map(lambda x: "Noise" if x == -1 else f"Cluster {x}")
    distribution["Share (%)"] = 100 * distribution["Vehicles"] / len(df)
    fig = px.bar(distribution, x="Cluster", y="Vehicles", color="Cluster", color_discrete_map=CLUSTER_COLOR_MAP, text_auto=True)
    st.plotly_chart(style_chart(fig), width="stretch", key="advanced_distribution")
    st.dataframe(distribution[["Cluster", "Vehicles", "Share (%)"]].round(2), hide_index=True, width="stretch")
    st.subheader("Algorithm comparison")
    st.caption("Standard comparison excludes DBSCAN noise from its internal metrics. The common-subset comparison evaluates all algorithms on the same non-noise records selected by DBSCAN.")
    st.dataframe(load_report("advanced_clustering_comparison.csv"), hide_index=True, width="stretch")
    with st.expander("Common non-noise subset comparison"):
        st.dataframe(load_report("advanced_clustering_fair_comparison.csv"), hide_index=True, width="stretch")
    st.caption("Cluster numbers are arbitrary and colors do not establish correspondence between algorithms. Grey denotes DBSCAN noise, not a production market segment. K-Means remains the production model for new vehicle assignment.")


def render():
    mode = st.radio("Visualization mode", ["Production market segments", "Advanced algorithm comparison"], horizontal=True, key="pca_visualization_mode")
    if mode == "Production market segments":
        render_production_pca()
    else:
        render_advanced_comparison()
