import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from src.data_loader import load_report
from src.model_loader import load_xgboost_metadata, load_clustering_metadata, load_tsne_metadata
from src.config import COLORS, RANDOM_STATE
from src.explainability import get_global_feature_importance
from src.shap_visualization import create_global_shap_chart


def style_chart(fig, height=450):
    fig.update_layout(template='plotly_dark', paper_bgcolor=COLORS['background'], plot_bgcolor=COLORS['background'], font=dict(color=COLORS['text']), height=height, margin=dict(l=30,r=30,t=65,b=40))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def report(name):
    df = load_report(name).copy()
    df.columns = df.columns.str.strip()
    return df


def table_download(df, name):
    st.dataframe(df.round(4), width='stretch', hide_index=True)
    st.download_button('Download ' + name.replace('_',' '), df.to_csv(index=False), file_name=name+'.csv', mime='text/csv', key=name)


def metric_chart(df, metric, label='Model', horizontal=True):
    ordered = df.sort_values(metric, ascending=metric != 'R2') if horizontal else df
    fig = px.bar(ordered, x=metric if horizontal else label, y=label if horizontal else metric, orientation='h' if horizontal else 'v', text_auto='.4f' if metric=='R2' else '.2f', title=metric+' comparison', color_discrete_sequence=[COLORS['primary']])
    if horizontal:
        fig.update_yaxes(autorange='reversed')
    st.plotly_chart(style_chart(fig), width='stretch')


def render():
    st.title('📈 Model Performance Dashboard')
    st.caption('Historical UK used car data | Saved evaluation results | GBP')
    try:
        meta = load_xgboost_metadata()
        cluster = load_clustering_metadata()
        tsne = load_tsne_metadata()
        regression = report('advanced_regression_comparison.csv')
        evaluation = report('xgboost_final_evaluation.csv')
        comparison = report('advanced_model_test_comparison.csv')
        clustering = report('advanced_clustering_comparison.csv')
        fair = report('advanced_clustering_fair_comparison.csv')
    except Exception as error:
        st.error(f'Unable to load performance artifacts: {error}')
        return
    test = meta['testing_metrics']
    train = meta['training_metrics']
    st.subheader(meta['model_name'])
    cols = st.columns(4)
    for col, label, value in zip(cols, ['Test R²','Test MAE','Test RMSE','Test records'], [f"{test['R2']:.4f}",f"£{test['MAE']:,.2f}",f"£{test['RMSE']:,.2f}",f"{meta['testing_records']:,}"]):
        col.metric(label,value)
    st.info('R² measures explained variance, not classification accuracy. Current market prices have not been independently validated.')
    tabs = st.tabs(['Regression comparison','Hyperparameter tuning','Final evaluation','Error analysis','SHAP importance','Clustering performance'])
    with tabs[0]:
        st.subheader('Five-fold cross-validation comparison')
        st.success('Tuned XGBoost selected using cross-validation RMSE.')
        cols = st.columns(2)
        for i, metric in enumerate(['RMSE','R2','MAE']):
            with cols[i%2]:
                metric_chart(regression,metric)
        table_download(regression.sort_values('RMSE'),'advanced_regression_comparison')
        with st.expander('Original regression benchmarks and execution times'):
            table_download(report('regression_model_comparison.csv'),'regression_model_comparison')
    with tabs[1]:
        st.subheader('XGBoost hyperparameter optimization')
        st.write('RandomizedSearchCV: 20 candidates, 3 folds; selected configuration subsequently evaluated with five-fold cross-validation.')
        xgb = regression[regression['Model'].str.contains('XGBoost',case=False,na=False)]
        if len(xgb)>=2:
            baseline = xgb.loc[~xgb['Model'].str.contains('Tuned',case=False,na=False)]
            tuned = xgb.loc[xgb['Model'].str.contains('Tuned',case=False,na=False)]
            if not baseline.empty and not tuned.empty:
                before,after = baseline.iloc[0]['RMSE'],tuned.iloc[0]['RMSE']
                a,b,c = st.columns(3)
                a.metric('Baseline CV RMSE',f'£{before:,.2f}')
                b.metric('Tuned CV RMSE',f'£{after:,.2f}')
                c.metric('RMSE reduction',f'{(before-after)/before*100:.2f}%')
            metric_chart(xgb,'RMSE')
        params = pd.DataFrame([(k,str(v)) for k,v in meta['best_parameters'].items()],columns=['Hyperparameter','Selected value'])
        table_download(params,'xgboost_parameters')
        table_download(report('xgboost_cv_fold_results.csv'),'xgboost_cv_fold_results')
        st.caption('Post-tuning cross-validation is not nested cross-validation.')
        with st.expander('Legacy Random Forest tuning'):
            table_download(report('random_forest_tuning_comparison.csv'),'random_forest_tuning_comparison')
    with tabs[2]:
        st.subheader('Tuned XGBoost: training versus testing')
        a,b,c,d = st.columns(4)
        a.metric('Training R²',f"{train['R2']:.4f}")
        b.metric('Testing R²',f"{test['R2']:.4f}")
        c.metric('R² gap',f"{train['R2']-test['R2']:.4f}")
        d.metric('RMSE gap',f"£{test['RMSE']-train['RMSE']:,.2f}")
        cols=st.columns(2)
        for i,m in enumerate(['R2','RMSE']):
            with cols[i]:
                metric_chart(evaluation,m,evaluation.columns[0],False)
        table_download(evaluation,'xgboost_final_evaluation')
        st.subheader('Held-out test comparison: Random Forest vs XGBoost')
        cols=st.columns(2)
        for i,m in enumerate(['RMSE','MAE','R2']):
            with cols[i%2]:
                metric_chart(comparison,m)
        table_download(comparison,'advanced_model_test_comparison')
        st.warning('Training performance exceeds test performance. The test split was also used for the earlier Random Forest evaluation; it is not a fresh external validation set.')
    with tabs[3]:
        render_legacy_errors()
    with tabs[4]:
        st.subheader('Global XGBoost feature importance')
        st.caption('Native TreeSHAP on 500 held-out records; signed encoded contributions aggregated by original feature before taking absolute values. Importance is not causality.')
        importance = get_global_feature_importance()
        st.plotly_chart(create_global_shap_chart(importance),width='stretch')
        table_download(importance,'shap_original_feature_importance')
        st.info('Individual explanations are available on the Price Prediction page.')
    with tabs[5]:
        st.subheader('Production K-Means')
        a,b,c,d=st.columns(4)
        a.metric('Market segments',cluster['number_of_clusters'])
        b.metric('Training records',f"{cluster['training_records']:,}")
        c.metric('Coverage','100%')
        d.metric('Silhouette',f"{cluster['evaluation_metrics']['silhouette_score']:.4f}")
        st.subheader(f"Algorithm comparison: {tsne['sample_size']:,} fixed sample records")
        st.caption('DBSCAN internal metrics exclude noise; the standard comparison therefore uses different evaluated counts.')
        table_download(clustering,'advanced_clustering_comparison')
        st.subheader(f"Common non-noise subset: {tsne['fair_comparison_records']:,} records")
        cols=st.columns(2)
        for i,m in enumerate(['Silhouette Score','Davies-Bouldin Index','Calinski-Harabasz Index']):
            with cols[i%2]:
                fig=px.bar(fair,x='Model',y=m,text_auto='.4f',title=m,color='Model')
                st.plotly_chart(style_chart(fig),width='stretch')
        table_download(fair,'advanced_clustering_fair_comparison')
        st.info('Higher silhouette and Calinski-Harabasz scores and lower Davies-Bouldin scores are generally preferred on comparable records. K-Means is retained for scalable full coverage, interpretable segments and new-vehicle prediction. Separation is modest and the common subset is selected by DBSCAN noise exclusion.')
    st.divider()
    st.caption('AutoScope | Regression • Explainability • Clustering')


def render_legacy_errors():
    st.subheader('Legacy Random Forest prediction error analysis')
    st.warning('These residuals belong to Random Forest, not the deployed XGBoost model. XGBoost aggregate test metrics are in Final evaluation.')
    try:
        errors=report('prediction_error_analysis.csv')
    except FileNotFoundError:
        st.info('Optional legacy error report is not available.')
        return
    required_columns = [
        "Actual Price",
        "Predicted Price",
        "Residual",
        "Absolute Error"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in errors.columns
    ]

    if missing_columns:

        st.error(
            f"Missing error analysis columns: "
            f"{missing_columns}"
        )

    else:

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Mean Residual",
            f"£{errors['Residual'].mean():,.2f}"
        )

        col2.metric(
            "Median Residual",
            f"£{errors['Residual'].median():,.2f}"
        )

        col3.metric(
            "Residual Std. Dev.",
            f"£{errors['Residual'].std():,.2f}"
        )

        col4.metric(
            "Maximum Absolute Error",
            f"£{errors['Absolute Error'].max():,.2f}"
        )

        sample_size = st.selectbox(
            "Visualization Sample Size",
            [1000, 5000, 10000, len(errors)],
            index=1
        )

        error_sample = errors.sample(
            n=min(sample_size, len(errors)),
            random_state=RANDOM_STATE
        )

        hover_columns = [
            column
            for column in [
                "brand",
                "model",
                "year",
                "mileage",
                "Absolute Error"
            ]
            if column in error_sample.columns
        ]

        col1, col2 = st.columns(2)

        with col1:

            fig = px.scatter(
                error_sample,
                x="Actual Price",
                y="Predicted Price",
                hover_data=hover_columns,
                opacity=0.55,
                render_mode="webgl",
                title="Actual vs Predicted Prices",
                color_discrete_sequence=[
                    COLORS["primary"]
                ]
            )

            minimum = min(
                errors["Actual Price"].min(),
                errors["Predicted Price"].min()
            )

            maximum = max(
                errors["Actual Price"].max(),
                errors["Predicted Price"].max()
            )

            fig.add_trace(
                go.Scatter(
                    x=[minimum, maximum],
                    y=[minimum, maximum],
                    mode="lines",
                    name="Perfect Prediction",
                    line=dict(
                        color=COLORS["danger"],
                        dash="dash",
                        width=2
                    )
                )
            )

            fig.update_xaxes(title="Actual Price (£)")
            fig.update_yaxes(title="Predicted Price (£)")

            st.plotly_chart(
                style_chart(fig, 500),
                width="stretch"
            )

        with col2:

            fig = px.scatter(
                error_sample,
                x="Predicted Price",
                y="Residual",
                opacity=0.55,
                hover_data=hover_columns,
                render_mode="webgl",
                title="Residuals vs Predicted Prices",
                color_discrete_sequence=[
                    COLORS["accent"]
                ]
            )

            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color=COLORS["danger"]
            )

            fig.update_xaxes(title="Predicted Price (£)")
            fig.update_yaxes(title="Residual (£)")

            st.plotly_chart(
                style_chart(fig, 500),
                width="stretch"
            )

        st.caption(
            f"Scatter plots display "
            f"{len(error_sample):,} sampled test records. "
            "Summary metrics and histograms use all "
            "test records."
        )

        col1, col2 = st.columns(2)

        with col1:

            fig = px.histogram(
                errors,
                x="Residual",
                nbins=100,
                title="Residual Distribution",
                color_discrete_sequence=[
                    COLORS["primary"]
                ]
            )

            fig.add_vline(
                x=0,
                line_dash="dash",
                line_color=COLORS["danger"]
            )

            fig.update_xaxes(title="Residual (£)")

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            fig = px.histogram(
                errors,
                x="Absolute Error",
                nbins=100,
                title="Absolute Prediction Error Distribution",
                color_discrete_sequence=[
                    COLORS["warning"]
                ]
            )

            fig.update_xaxes(title="Absolute Error (£)")

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        # Prediction direction analysis

        st.subheader("Prediction Direction Analysis")

        differences = (
            errors["Actual Price"]
            - errors["Predicted Price"]
        )

        underpredicted = int(
            (differences > 0.01).sum()
        )

        overpredicted = int(
            (differences < -0.01).sum()
        )

        exact = int(
            (differences.abs() <= 0.01).sum()
        )

        direction_df = pd.DataFrame({
            "Prediction Direction": [
                "Underprediction",
                "Overprediction",
                "Within £0.01"
            ],
            "Vehicles": [
                underpredicted,
                overpredicted,
                exact
            ]
        })

        col1, col2 = st.columns(2)

        with col1:

            fig = px.pie(
                direction_df,
                names="Prediction Direction",
                values="Vehicles",
                hole=0.55,
                title="Prediction Direction",
                color_discrete_sequence=[
                    COLORS["warning"],
                    COLORS["primary"],
                    COLORS["success"]
                ]
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        with col2:

            thresholds = [500, 1000, 2000, 5000]

            threshold_df = pd.DataFrame({
                "Error Threshold": [
                    f"Within £{value:,}"
                    for value in thresholds
                ],
                "Percentage": [
                    (
                        errors["Absolute Error"]
                        <= value
                    ).mean() * 100
                    for value in thresholds
                ]
            })

            fig = px.bar(
                threshold_df,
                x="Error Threshold",
                y="Percentage",
                text_auto=".2f",
                title="Predictions Within Error Thresholds",
                color_discrete_sequence=[
                    COLORS["success"]
                ]
            )

            fig.update_yaxes(
                range=[0, 105],
                ticksuffix="%"
            )

            st.plotly_chart(
                style_chart(fig),
                width="stretch"
            )

        st.subheader("Largest Prediction Errors")

        top_n = st.selectbox(
            "Number of Records",
            [10, 25, 50, 100]
        )

        largest_errors = errors.nlargest(
            top_n,
            "Absolute Error"
        )

        display_columns = [
            column for column in [
                "brand",
                "model",
                "year",
                "mileage",
                "Actual Price",
                "Predicted Price",
                "Residual",
                "Absolute Error"
            ]
            if column in largest_errors.columns
        ]

        st.dataframe(
            largest_errors[display_columns].round(2),
            width="stretch",
            hide_index=True
        )

        st.info(
            "Large prediction errors may be associated "
            "with rare premium vehicles, unusual listings "
            "or vehicle characteristics not represented "
            "in the available features."
        )

        st.download_button(
            "📥 Download Complete Prediction Errors",
            errors.to_csv(index=False),
            file_name="autoscope_prediction_errors.csv",
            mime="text/csv"
        )

