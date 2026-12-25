
import streamlit as st

from src.config import COLORS, APP_VERSION, REFERENCE_YEAR
from src.data_loader import load_final_dataset, load_clustered_dataset


def render():

    # =====================================================
    # PROJECT HEADER
    # =====================================================

    st.html(
        '<div class="autoscope-hero">'
        '<div class="autoscope-title">🚘 About AutoScope</div>'
        '<div class="autoscope-subtitle">'
        'Intelligent Used Car Market Analytics'
        '</div>'
        '<p>Machine Learning | Data Science | Business Intelligence</p>'
        '</div>'
    )

    st.subheader("📖 Project Overview")

    st.markdown(
        """
        **AutoScope** is an end-to-end machine learning and
        data analytics application designed to explore the
        historical UK used car market.

        The project combines exploratory data analysis,
        predictive modeling, unsupervised learning,
        dimensionality reduction and interactive business
        intelligence within a unified Streamlit application.

        AutoScope demonstrates how raw automotive data can
        be transformed into meaningful insights, historical
        price estimates and interpretable market segments.
        """
    )

    st.divider()

    # =====================================================
    # PROJECT OBJECTIVES
    # =====================================================

    st.subheader("🎯 Project Objectives")

    objectives = [
        "Analyze historical used car market characteristics.",
        "Identify factors associated with vehicle prices.",
        "Develop and evaluate machine learning regression models.",
        "Estimate vehicle prices using XGBoost and explain predictions using SHAP.",
        "Discover vehicle market segments using clustering.",
        "Visualize high-dimensional data using PCA and t-SNE.",
        "Translate analytical findings into business insights.",
        "Build an interactive and reusable analytics application."
    ]

    for objective in objectives:
        st.markdown(f"- {objective}")

    st.divider()

    # =====================================================
    # DATASET INFORMATION
    # =====================================================

    st.subheader("📊 Dataset Information")

    try:

        df = load_final_dataset()
        clustered_df = load_clustered_dataset()

    except Exception as error:

        st.error(f"Unable to load dataset information: {error}")
        return

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Vehicles", f"{len(df):,}")
    col2.metric("Original Features", len(df.columns))
    col3.metric("Car Brands", df["brand"].nunique())
    col4.metric("Car Models", df["model"].nunique())

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Manufacturing Years",
        f"{df['year'].min()}–{df['year'].max()}"
    )

    col2.metric(
        "Missing Values",
        int(df.isna().sum().sum())
    )

    col3.metric(
        "Duplicate Records",
        int(df.duplicated().sum())
    )

    col4.metric(
        "Market Segments",
        clustered_df["market_segment"].nunique()
    )

    st.markdown(
        """
        The dataset was consolidated from 11 automotive CSV
        files and standardized into a common data structure
        containing nine vehicle brands.
        """
    )

    with st.expander("View Dataset Features"):

        features = {
            "brand": "Vehicle manufacturer",
            "model": "Vehicle model",
            "year": "Manufacturing year",
            "price": "Recorded vehicle price in GBP",
            "transmission": "Transmission type",
            "mileage": "Recorded mileage in miles",
            "fuelType": "Vehicle fuel type",
            "tax": "Recorded vehicle tax in GBP",
            "mpg": "Reported miles per gallon",
            "engineSize": "Engine size in litres"
        }

        for feature, description in features.items():

            st.markdown(
                f"**{feature}** — {description}"
            )

    st.info(
        f"The project uses {REFERENCE_YEAR} as its historical "
        "reference year. Manufacturing years should not be "
        "interpreted as listing dates."
    )

    st.divider()

    # =====================================================
    # PROJECT ARCHITECTURE
    # =====================================================

    st.subheader("🏗️ Project Architecture")

    workflow = [
        ("01", "Data Collection", "11 automotive CSV files"),
        ("02", "Data Preprocessing", "Cleaning and validation"),
        ("03", "Exploratory Analysis", "Market patterns and relationships"),
        ("04", "Feature Engineering", "Vehicle age and mileage per year"),
        ("05", "Machine Learning", "Regression and clustering"),
        ("06", "Model Evaluation", "Validation and performance analysis"),
        ("07", "Model Persistence", "Reusable trained model artifacts"),
        ("08", "Streamlit Application", "Interactive analytics dashboards")
    ]

    for number, title, description in workflow:

        st.html(
            f'<div class="autoscope-card" '
            f'style="border-left:4px solid {COLORS["primary"]};'
            f'margin-bottom:8px;">'
            f'<h4 style="color:{COLORS["primary"]};">'
            f'{number} — {title}</h4>'
            f'<p>{description}</p>'
            f'</div>'
        )

    st.divider()

    # =====================================================
    # MACHINE LEARNING METHODOLOGY
    # =====================================================

    st.subheader("🧠 Machine Learning Methodology")

    tab1, tab2, tab3 = st.tabs([
        "📈 Regression",
        "🎯 Clustering",
        "🌐 PCA"
    ])

    with tab1:

        st.markdown(
            """
            ### Vehicle Price Prediction

            Seven regression algorithms were evaluated:

            - Dummy Regressor
            - Linear Regression
            - Ridge Regression
            - Decision Tree Regressor
            - Random Forest Regressor
            - Gradient Boosting Regressor
            - XGBoost Regressor

            **Selected model:** Tuned XGBoost Regressor

            **Evaluation methodology:**

            - 80:20 training and testing split
            - Five-fold cross-validation
            - Numerical feature scaling
            - Categorical one-hot encoding
            - RandomizedSearchCV hyperparameter optimization
            - Held-out test evaluation
            - Legacy Random Forest residual analysis
            - Global and individual SHAP explainability
            """
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Training Records", "84,690")
        col2.metric("Testing Records", "21,173")
        col3.metric("Transformed Features", "215")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Test R²", "0.9601")
        col2.metric("Test MAE", "£1,084.01")
        col3.metric("Test RMSE", "£1,941.62")
        col4.metric("CV RMSE Improvement vs Baseline XGBoost", "23.53%")

        st.success(
            "The final regression model explains approximately "
            "96.01% of the price variance in the held-out test dataset."
        )

        st.caption(
            "R² measures explained variance, not classification accuracy."
        )

    with tab2:

        st.markdown(
            """
            ### Vehicle Market Segmentation

            Three clustering algorithms were evaluated:

            - K-Means
            - Hierarchical Clustering
            - DBSCAN

            **Selected model:** K-Means

            **Evaluation methodology:**

            - Feature transformations
            - StandardScaler normalization
            - Elbow method
            - Silhouette score
            - Davies-Bouldin index
            - Calinski-Harabasz index
            - Cluster profiling and business interpretation
            """
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Market Segments", "6")
        col2.metric("Silhouette Score", "0.2859")
        col3.metric("Davies-Bouldin", "1.1320")
        col4.metric("Dataset Coverage", "100%")

        st.markdown("### Identified Market Segments")

        segments = (
            clustered_df[
                ["final_cluster", "market_segment"]
            ]
            .drop_duplicates()
            .sort_values("final_cluster")
        )

        for _, row in segments.iterrows():

            st.markdown(
                f"- {row['market_segment']}"
            )

        st.info(
            "K-Means was selected for scalability, full dataset "
            "assignment, interpretability and native prediction "
            "support. It did not achieve the best result on "
            "every clustering metric."
        )

    with tab3:

        st.markdown(
            """
            ### Principal Component Analysis

            PCA was applied to transformed and scaled
            clustering features to visualize the vehicle
            market in lower-dimensional spaces.

            **Visualization features:**

            - Interactive 2D scatter plots
            - Interactive 3D scatter plots
            - Projected cluster centroids
            - Explained variance analysis
            - Feature loading heatmap
            - Interactive t-SNE on 5,000 sampled vehicles
            - K-Means, Hierarchical and DBSCAN selector
            - Ward hierarchical dendrogram
            """
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Principal Components", "6")
        col2.metric("2D Explained Variance", "71.27%")
        col3.metric("3D Explained Variance", "86.82%")

        st.info(
            "PCA is used for visualization and interpretation. "
            "The final K-Means model operates on the original "
            "transformed and scaled clustering features."
        )

    st.divider()

    # =====================================================
    # TECHNOLOGY STACK
    # =====================================================

    st.subheader("🛠️ Technology Stack")

    technologies = [
        ("🐍 Python", "Programming and machine learning"),
        ("🐼 Pandas", "Data manipulation and preprocessing"),
        ("🔢 NumPy", "Numerical computation"),
        ("🤖 Scikit-learn", "Machine learning and evaluation"),
        ("📊 Matplotlib", "Statistical visualization"),
        ("📈 Seaborn", "Exploratory data visualization"),
        ("🌐 Plotly", "Interactive charts and 3D visualization"),
        ("🚀 Streamlit", "Interactive application development"),
        ("XGBoost", "Gradient boosted regression"), ("SHAP", "Model explainability"), ("📦 Joblib", "Model serialization and persistence"),
        ("📓 JupyterLab", "Data science experimentation"),
        ("💻 VS Code", "Application development"),
        ("🔧 Git", "Version control")
    ]

    columns = st.columns(3)

    for index, (name, description) in enumerate(technologies):

        with columns[index % 3]:

            st.html(
                f'<div class="autoscope-card" '
                f'style="margin-bottom:12px;min-height:110px;">'
                f'<h4 style="color:{COLORS["primary"]};">'
                f'{name}</h4>'
                f'<p>{description}</p>'
                f'</div>'
            )

    st.divider()

    # =====================================================
    # APPLICATION FEATURES
    # =====================================================

    st.subheader("🚀 Application Features")

    application_pages = [
        ("🏠 Home", "Project overview and key performance indicators"),
        ("📊 Market Dashboard", "Interactive historical market analysis"),
        ("💰 Price Prediction", "XGBoost price prediction with SHAP explanations"),
        ("🎯 Market Segmentation", "Vehicle cluster prediction and profiling"),
        ("🌐 PCA Visualization", "Interactive PCA, t-SNE and algorithm comparison"),
        ("📈 Model Performance", "Regression and clustering evaluation"),
        ("💡 Business Insights", "Pricing, brand and inventory intelligence"),
        ("📖 About Project", "Project documentation and methodology")
    ]

    columns = st.columns(2)

    for index, (name, description) in enumerate(application_pages):

        with columns[index % 2]:

            st.html(
                f'<div class="autoscope-card" '
                f'style="margin-bottom:12px;">'
                f'<h4>{name}</h4>'
                f'<p>{description}</p>'
                f'</div>'
            )

    st.divider()

    # =====================================================
    # PROJECT STRUCTURE
    # =====================================================

    st.subheader("📁 Project Structure")

    st.code(
        """
AutoScope/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── main.py
│   ├── assets/
│   │   └── style.css
│   └── views/
│       ├── home.py
│       ├── market_dashboard.py
│       ├── price_prediction.py
│       ├── market_segmentation.py
│       ├── pca_visualization.py
│       ├── model_performance.py
│       ├── business_insights.py
│       └── about.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── notebooks/
├── reports/
│
└── src/
    ├── config.py
    ├── data_loader.py
    ├── model_loader.py
    ├── prediction.py
    ├── clustering.py
    ├── visualization.py
    └── utils.py
        """,
        language="text"
    )

    st.caption(
        "Simplified application structure. Generated artifacts "
        "and local environment files are not individually listed."
    )

    st.divider()

    # =====================================================
    # PROJECT LIMITATIONS
    # =====================================================

    st.subheader("⚠️ Project Limitations")

    limitations = [
        "The dataset represents historical UK vehicle records.",
        "The model has not been validated against current market prices.",
        "Vehicle condition, accident history and service history are unavailable.",
        "Some tax and MPG values were imputed during preprocessing.",
        "Rare and unusually expensive vehicles may produce larger prediction errors.",
        "The clustering silhouette score indicates modest cluster separation.",
        "Market segment representation does not directly measure customer demand.",
        "Inventory scenarios are illustrative and do not predict profitability.",
        "t-SNE uses a fixed sample and does not support new vehicle transformation."
    ]

    for limitation in limitations:

        st.markdown(f"- {limitation}")

    st.divider()

    # =====================================================
    # FUTURE ENHANCEMENTS
    # =====================================================

    st.subheader("🔮 Future Enhancements")

    enhancements = [
        "Integrate current automotive market data.",
        "Evaluate LightGBM and CatBoost regression models.",
        "Extend model explainability with additional diagnostic tools.",
        "Introduce prediction uncertainty estimation.",
        "Add vehicle condition and service history features.",
        "Develop automated data and model monitoring.",
        "Build a REST API for model inference.",
        "Integrate a relational database for data management.",
        "Develop automated testing and deployment pipelines."
    ]

    for enhancement in enhancements:

        st.markdown(f"- {enhancement}")

    st.divider()

    # =====================================================
    # DEVELOPER INFORMATION
    # =====================================================

    st.subheader("👨‍💻 Developer Information")

    st.html(
        '<div class="autoscope-card" '
        'style="border-left:4px solid #38BDF8;">'
        '<h2 style="color:#38BDF8;">Dineshkumar M</h2>'
        '<p>BE — Electronics and Communication Engineering</p>'
        '<p>Aspiring Data Scientist and Machine Learning Developer</p>'
        '<p>Python | Machine Learning | Data Analytics | Streamlit</p>'
        '</div>'
    )

    st.markdown(
        """
        AutoScope is a portfolio project demonstrating practical
        skills in data preprocessing, statistical analysis,
        machine learning, model evaluation and interactive
        application development.
        """
    )

    st.divider()

    # =====================================================
    # PROJECT INFORMATION
    # =====================================================

    col1, col2, col3 = st.columns(3)

    col1.metric("Project", "AutoScope")
    col2.metric("Version", APP_VERSION)
    col3.metric("Application Pages", "8")

    st.success(
        "AutoScope — Transforming automotive data into "
        "intelligent and actionable insights."
    )

    st.caption(
        "Developed by Dineshkumar M | AutoScope | "
        "Machine Learning Portfolio Project"
    )

