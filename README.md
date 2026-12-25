# 🚘 AutoScope

## Intelligent Used Car Market Analytics

![Python](https://img.shields.io/badge/Python-3.12.7-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-Application-red)
![Status](https://img.shields.io/badge/Local%20Development-Completed-brightgreen)
![Version](https://img.shields.io/badge/Version-2.0.0-purple)

## 📌 Project Overview

AutoScope is an end-to-end data science and machine learning application designed to analyze the historical UK used car market, estimate vehicle prices, identify market segments, and generate actionable business insights.

The project integrates exploratory data analysis, feature engineering, supervised learning, unsupervised learning, dimensionality reduction, and interactive business intelligence dashboards into a unified Streamlit application.

## 🎯 Business Objectives

- Analyze historical used car market trends.
- Understand factors influencing vehicle prices.
- Estimate used car prices using machine learning.
- Identify distinct vehicle market segments.
- Discover affordable, premium, and fuel-efficient vehicles.
- Visualize high-dimensional data using PCA and t-SNE.
- Support exploratory inventory and pricing decisions.
- Deliver insights through interactive dashboards.

## 📊 Dataset Overview

| Attribute | Value |
|---|---:|
| Original combined records | 108,540 |
| Final cleaned records | 105,863 |
| Original features | 10 |
| Engineered features | 2 |
| Car brands | 9 |
| Car models | 194 |
| Manufacturing year range | 1970–2020 |
| Missing values after cleaning | 0 |
| Duplicate records after cleaning | 0 |
| Currency | GBP (£) |

### Vehicle Brands

- Audi
- BMW
- Ford
- Hyundai
- Mercedes-Benz
- Skoda
- Toyota
- Vauxhall
- Volkswagen

### Dataset Features

| Feature | Description |
|---|---|
| brand | Vehicle manufacturer |
| model | Vehicle model |
| year | Manufacturing year |
| price | Listed vehicle price in GBP |
| transmission | Transmission type |
| mileage | Recorded mileage |
| fuelType | Fuel category |
| tax | Recorded vehicle tax |
| mpg | Recorded miles per gallon |
| engineSize | Engine capacity in litres |


### Dataset Source and Attribution

- Dataset provider: GUVI educational project materials
- Likely original dataset: 100,000 UK Used Car Data Set
- Original publisher: Aditya Desai
- Platform: Kaggle
- Reported original license: CC0 (Public Domain)
- Source: https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes

The dataset was provided through GUVI for educational purposes.
Original dataset identity and redistribution permissions
are pending final confirmation.


## 🧹 Data Cleaning

The data preparation process includes:

- Combining 11 source CSV files.
- Standardizing column names.
- Correcting brand assignments.
- Handling missing values.
- Removing duplicate records.
- Correcting data types.
- Validating numerical features.
- Removing invalid vehicle records.
- Exporting cleaned datasets.

## 📈 Exploratory Data Analysis

The exploratory analysis revealed:

- Ford has the highest dataset representation.
- Mercedes-Benz has the highest median vehicle price.
- Vehicle prices follow a right-skewed distribution.
- Semi-automatic vehicles have the highest median price among transmission categories.
- Hybrid vehicles have the highest median price among fuel categories.
- Newer vehicles generally have higher prices.
- Higher mileage is generally associated with lower prices.
- Larger engines are generally associated with higher prices.

### Feature Correlation with Price

| Feature | Correlation |
|---|---:|
| Engine Size | +0.64 |
| Manufacturing Year | +0.50 |
| Mileage | -0.43 |
| MPG | -0.33 |
| Tax | +0.30 |

These relationships are descriptive associations rather than causal conclusions.

## ⚙️ Feature Engineering

Two additional features were created:

### Car Age

car_age = 2020 - year

### Mileage Per Year

mileage_per_year = mileage / max(car_age, 1)

The reference year is fixed at 2020 to maintain consistency with the historical dataset and trained models.

### Preprocessing

- StandardScaler for numerical features.
- OneHotEncoder for categorical features.
- ColumnTransformer for combined preprocessing.
- Unknown-category handling.
- Reusable preprocessing pipelines.

| Attribute | Value |
|---|---:|
| Input features | 11 |
| Numerical features | 7 |
| Categorical features | 4 |
| Transformed features | 215 |
| Training records | 84,690 |
| Testing records | 21,173 |
| Train-test split | 80:20 |
| Random state | 42 |

## 🤖 Regression Modeling

Seven regression algorithm families were evaluated using cross-validation, including tuned variants of Random Forest and XGBoost.

### Model Comparison

| Model | MAE (£) | RMSE (£) | R² |
|---|---:|---:|---:|
| Dummy Regressor | 7,037.29 | 9,788.33 | -0.0000 |
| Linear Regression | 2,249.27 | 3,602.74 | 0.8645 |
| Ridge Regression | 2,252.70 | 3,606.27 | 0.8642 |
| Decision Tree | 1,562.15 | 2,622.40 | 0.9281 |
| Random Forest | 1,223.16 | 2,068.02 | 0.9552 |
| Gradient Boosting | 2,100.60 | 3,088.45 | 0.9004 |
| Tuned Random Forest | 1,188.12 | 1,996.64 | 0.9583 |
| Baseline XGBoost | 1,574.45 | 2,397.10 | 0.9400 |
| Tuned XGBoost | 1,108.49 | 1,833.03 | 0.9649 |

### Final Model: Tuned XGBoost Regressor

RandomizedSearchCV evaluated 20 candidates using three folds, followed by five-fold cross-validation. Selection was based on CV RMSE.

| Hyperparameter | Selected value |
|---|---:|
| n_estimators | 500 |
| max_depth | 11 |
| learning_rate | 0.1 |
| min_child_weight | 3 |
| subsample | 0.9 |
| colsample_bytree | 0.8 |
| gamma | 0.5 |
| reg_alpha | 0.1 |
| reg_lambda | 2 |
| random_state | 42 |

### Held-out Test Performance

| Model | MAE (£) | RMSE (£) | R² |
|---|---:|---:|---:|
| Tuned Random Forest | 1,148.59 | 2,034.58 | 0.9562 |
| Tuned XGBoost | 1,084.01 | 1,941.62 | 0.9601 |

XGBoost reduced CV RMSE by 23.53% relative to baseline XGBoost and test RMSE by 4.57% relative to tuned Random Forest. Training R² is 0.9861. R² is explained variance, not classification accuracy. Post-tuning CV is not nested, and the test split was previously used for Random Forest evaluation; it is not an independent external validation dataset. Legacy residual reports describe Random Forest, not XGBoost.

### SHAP Explainability

Native XGBoost TreeSHAP contributions are aggregated from 215 transformed features to 11 input features. Global importance uses 500 sampled test vehicles. Transmission, year and engine size together account for approximately 61.61% of mean absolute aggregated contributions. Individual predictions include a waterfall chart, signed contributions and additivity verification. SHAP explains model behavior, not causal effects.

## 🎯 Clustering and Market Segmentation

Three clustering algorithms were evaluated:

- K-Means
- Hierarchical Clustering
- DBSCAN

K-Means was selected for the final application because of its scalability, full dataset coverage, and ability to assign new vehicles to existing clusters.

### Final Clustering Metrics

| Metric | Result |
|---|---:|
| Algorithm | K-Means |
| Number of clusters | 6 |
| Vehicles segmented | 105,863 |
| Silhouette Score | 0.2859 |
| Davies-Bouldin Index | 1.1320 |
| Calinski-Harabasz Index | 36,055.19 |
| Dataset coverage | 100% |

The silhouette score indicates modest cluster separation. Market segments should be interpreted as exploratory groupings rather than definitive vehicle categories.

### Identified Market Segments

| Market Segment | Vehicles | Market Share | Average Price |
|---|---:|---:|---:|
| Affordable Everyday Cars | 27,612 | 26.08% | £12,161 |
| Nearly-New Low-Mileage Cars | 25,009 | 23.62% | £24,153 |
| Economical Fuel-Efficient Cars | 22,816 | 21.55% | £10,808 |
| Mid-Range Diesel-Dominant Cars | 17,323 | 16.36% | £18,810 |
| Budget High-Mileage Cars | 8,145 | 7.69% | £7,876 |
| Premium Large-Engine Cars | 4,958 | 4.68% | £41,854 |

Market share refers to representation within the analyzed dataset, not the entire UK used car market.

### Advanced clustering comparison

All algorithms were compared on a fixed 5,000-vehicle sample.

| Algorithm | Clusters | Silhouette | Davies-Bouldin | Calinski-Harabasz | Coverage |
|---|---:|---:|---:|---:|---:|
| K-Means | 6 | 0.2790 | 1.1290 | 1682.15 | 100% |
| Hierarchical (Ward) | 4 | 0.2600 | 1.2994 | 1744.49 | 100% |
| DBSCAN | 4 | 0.2229 | 1.0723 | 1089.13 | 94.92% |

DBSCAN identified 254 noise points. A separate comparison uses the same 4,746 non-noise records for all algorithms; that subset is influenced by DBSCAN's noise selection. K-Means remains the production model. Sample cluster IDs are not production segment IDs.

## 🔬 Principal Component Analysis

PCA was applied to the transformed and standardized clustering features for dimensionality reduction and visualization.

| Principal Component | Explained Variance |
|---|---:|
| PC1 | 47.92% |
| PC2 | 23.35% |
| PC3 | 15.56% |
| PC4 | 7.44% |
| PC5 | 3.49% |
| PC6 | 2.24% |

- Two-dimensional cumulative variance: 71.27%.
- Three-dimensional cumulative variance: 86.82%.
- Interactive 2D and 3D cluster visualization.
- Cluster centroid visualization.
- Feature loading analysis.
- Explained variance analysis.

Individual percentages are rounded.

PCA is used for visualization rather than replacing the original clustering features.

### t-SNE and hierarchical visualization

A fixed 5,000-vehicle sample is embedded in two dimensions using t-SNE (perplexity 30, random state 42). Interactive PCA and t-SNE plots allow switching between K-Means, Hierarchical and DBSCAN labels on shared coordinates. A Ward dendrogram illustrates hierarchical structure. t-SNE is exploratory and does not provide out-of-sample transformation or preserve global distances reliably.

## 🖥️ Streamlit Application

AutoScope contains eight interactive application pages.

| Page | Functionality |
|---|---|
| Home | Project overview and key performance indicators |
| Market Dashboard | Interactive filters, market analysis and CSV exports |
| Price Prediction | XGBoost price estimation with individual and global SHAP |
| Market Segmentation | Vehicle cluster assignment and segment comparison |
| PCA Visualization | Interactive PCA, t-SNE and dendrogram with algorithm comparison |
| Model Performance | Regression evaluation, tuning, legacy error analysis, SHAP and clustering comparison |
| Business Insights | Brand, pricing, fuel and inventory intelligence |
| About Project | Architecture, methodology and developer information |

### Application Features

- Responsive dark-themed interface.
- Interactive Plotly visualizations.
- Dynamic vehicle filters.
- Real-time model inference.
- Comparable vehicle analysis.
- Market segment profiles.
- Downloadable analytical reports.
- Historical budget exploration.
- Illustrative inventory allocation.
- Cached dataset and model loading.
- Input validation and error handling.

## 🏗️ Project Architecture

```mermaid
flowchart TD
    A[Raw Vehicle Datasets] --> B[Data Cleaning]
    B --> C[Exploratory Data Analysis]
    C --> D[Feature Engineering]
    D --> E[XGBoost and SHAP]
    D --> F[Clustering and Segmentation]
    F --> G[PCA and t-SNE Visualization]
    E --> H[Saved Models and Reports]
    F --> H
    G --> H
    H --> I[Streamlit Application]
    I --> J[Interactive Business Insights]
```

## 📁 Project Structure

```text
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
│   ├── xgboost_price_prediction_model.pkl
│   ├── xgboost_regression_metadata.pkl
│   ├── shap_metadata.pkl
│   ├── tsne_metadata.pkl
│   ├── hierarchical_linkage_matrix.npy
│   ├── car_price_prediction_model.pkl
│   ├── clustering_model.pkl
│   ├── clustering_scaler.pkl
│   ├── clustering_config.pkl
│   ├── clustering_metadata.pkl
│   ├── cluster_name_mapping.pkl
│   ├── feature_config.pkl
│   ├── feature_names.pkl
│   ├── pca_model.pkl
│   ├── preprocessor.pkl
│   └── regression_metadata.pkl
│
├── notebooks/
│   ├── 01_data_loading.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_regression_modeling.ipynb
│   ├── 06_clustering_modeling.ipynb
│   ├── 07_advanced_regression_and_shap.ipynb
│   └── 08_advanced_clustering_and_tsne.ipynb
│
├── reports/
│   ├── advanced_regression_comparison.csv
│   ├── xgboost_final_evaluation.csv
│   ├── advanced_clustering_comparison.csv
│   ├── advanced_clustering_fair_comparison.csv
│   ├── shap_original_feature_importance.csv
│   ├── regression_model_comparison.csv
│   ├── random_forest_tuning_comparison.csv
│   ├── final_regression_evaluation.csv
│   ├── prediction_error_analysis.csv
│   ├── clustering_model_comparison.csv
│   ├── clustering_fair_comparison.csv
│   ├── cluster_profiles.csv
│   ├── cluster_business_summary.csv
│   ├── cluster_fuel_distribution.csv
│   ├── cluster_transmission_distribution.csv
│   ├── pca_explained_variance.csv
│   └── pca_feature_loadings.csv
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── model_loader.py
│   ├── prediction.py
│   ├── clustering.py
│   ├── visualization.py
│   ├── explainability.py
│   ├── shap_visualization.py
│   ├── vehicle_analysis.py
│   └── utils.py
│
├── .gitattributes
├── .gitignore
├── requirements.txt
└── README.md
```

This structure represents the complete local development project. Some generated files and datasets may be excluded from the public repository.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, SciPy, XGBoost, SHAP |
| Model Serialization | Joblib |
| Visualization | Matplotlib, Seaborn, Plotly |
| Web Application | Streamlit |
| Development | JupyterLab, VS Code |
| Version Control | Git, Git LFS, GitHub |
| Styling | CSS |

## 🚀 Installation and Setup

### Prerequisites

- Python 3.12
- Git
- Git LFS
- Required datasets and trained model artifacts

### 1. Navigate to the Project Directory

```powershell
cd AutoScope
```

### 2. Create a Virtual Environment

```powershell
python -m venv venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Retrieve Git LFS Files

For a Git clone containing the published LFS artifacts:

```bash
git lfs pull
```

### 6. Prepare Required Artifacts

The application requires the final and clustered datasets, fixed clustering visualization sample, trained models, preprocessing artifacts, and analytical reports in their configured directories.

Public artifact availability and dataset acquisition instructions will be finalized after redistribution permissions are verified.

### 7. Launch the Application

```bash
python -m streamlit run app/main.py
```

Open the local application at:

http://localhost:8501

Required dataset files under `data/processed/` are `uk_used_cars_final.csv`, `uk_used_cars_clustered.csv` and `clustering_visualization_sample.csv`. The app also requires the configured model and report artifacts. Obtain these through authorized sources before running. Cloud dependency compatibility has not yet been verified.

## 📸 Application Screenshots

Application screenshots will be added during repository preparation.

## 💼 Business Value

AutoScope demonstrates how machine learning and data analytics can support:

- Historical vehicle price estimation.
- Market segment discovery.
- Brand and model comparisons.
- Budget-oriented vehicle exploration.
- Fuel efficiency analysis.
- Exploratory inventory planning.
- Data-driven business reporting.

## ✅ Testing and Validation

The local application has been tested for:

- Python syntax validation.
- Dataset integrity.
- Model artifact loading.
- Regression prediction consistency.
- Clustering prediction consistency.
- Interactive dashboard filtering.
- PCA visualization controls.
- CSV report download controls; final end-to-end download verification pending.
- Application navigation.
- Input validation and error handling.
- Final user interface verification.

Public cloud deployment validation is pending.

## ⚠️ Project Limitations

- The project uses historical UK used car data.
- The manufacturing year range is 1970–2020.
- Vehicle age is calculated using a fixed reference year of 2020.
- Predictions are not validated against current market prices.
- Extreme vehicle prices may produce larger prediction errors.
- Clustering provides exploratory market segments with modest separation.
- Recorded fuel efficiency and tax values may include imputed values.
- Dataset representation does not necessarily reflect national market share.
- Inventory allocation is illustrative and does not optimize profit.
- The legacy Random Forest artifact requires Git LFS or alternative storage if distributed; the active XGBoost artifact is approximately 3.42 MiB.
- Serialized model files should only be loaded from trusted sources.

## 🔮 Future Enhancements

- Integration with current vehicle market datasets.
- Automated model retraining.
- LightGBM and CatBoost model evaluation.
- Additional explainability diagnostics.
- Prediction uncertainty estimation.
- Database integration.
- REST API development.
- Docker containerization.
- Automated testing and CI/CD.
- Cloud deployment and model monitoring.

## 👨‍💻 Developer

**Dineshkumar M**

B.E. Electronics and Communication Engineering

Aspiring Data Scientist and Machine Learning Developer

### Core Skills

Python | Data Analytics | Machine Learning | Data Visualization | Statistical Analysis | Streamlit | Git | GitHub

## 📄 License

Project licensing and third-party dataset redistribution permissions are pending verification.

## ⭐ Project Status

- Data preparation: Completed
- Exploratory data analysis: Completed
- Feature engineering: Completed
- Regression modeling: Completed
- Clustering, PCA and t-SNE: Completed
- XGBoost and SHAP: Completed
- Streamlit application: Completed
- Local application testing: Completed
- GitHub documentation: Updated; publication pending
- Cloud deployment: Pending

---

**AutoScope — Turning Vehicle Data into Intelligent Market Insights.**

Version 2.0.0
