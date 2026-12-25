"""
AutoScope - Main Streamlit Application

Manages application configuration,
navigation, styling, and page rendering.
"""

import sys
from pathlib import Path
import importlib

import streamlit as st


# ==================================================
# PROJECT PATH CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))


from src.config import (
    APP_NAME,
    APP_SUBTITLE,
    APP_VERSION,
    ASSETS_DIR,
    REFERENCE_YEAR
)


# ==================================================
# STREAMLIT PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title=APP_NAME,
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# LOAD CUSTOM CSS
# ==================================================

def load_css():

    css_path = ASSETS_DIR / "style.css"

    if css_path.exists():

        css = css_path.read_text(
            encoding="utf-8"
        )

        st.markdown(
            f"<style>{css}</style>",
            unsafe_allow_html=True
        )


load_css()


# ==================================================
# APPLICATION NAVIGATION
# ==================================================

PAGES = {
    "🏠 Home": "home",
    "📊 Market Dashboard": "market_dashboard",
    "💰 Price Prediction": "price_prediction",
    "🎯 Market Segmentation": "market_segmentation",
    "🌐 PCA Visualization": "pca_visualization",
    "📈 Model Performance": "model_performance",
    "💡 Business Insights": "business_insights",
    "ℹ️ About Project": "about"
}


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("🚘 AutoScope")

    st.caption(APP_SUBTITLE)

    st.divider()

    st.markdown("### Navigation")

    selected_page = st.radio(
        "Select a page",
        options=list(PAGES.keys()),
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### Project Information")

    st.markdown(
        "**Machine Learning:** Tuned XGBoost"
    )

    st.markdown(
        "**Clustering:** K-Means, Hierarchical, DBSCAN"
    )

    st.markdown(
        "**Visualization:** PCA and t-SNE\n\n**Explainability:** SHAP"
    )

    st.caption(
        f"Historical reference year: {REFERENCE_YEAR}"
    )

    st.divider()

    st.caption(
        f"AutoScope v{APP_VERSION}"
    )


# ==================================================
# PAGE RENDERING
# ==================================================

def render_page(page_name):

    module_name = PAGES[page_name]

    module = importlib.import_module(
        f"app.views.{module_name}"
    )

    render_function = getattr(
        module,
        "render",
        None
    )

    if callable(render_function):

        render_function()

    else:

        st.title(page_name)

        st.info(
            "This page is currently under development."
        )


render_page(selected_page)


# ==================================================
# APPLICATION FOOTER
# ==================================================

st.markdown(
    f"""
    <div class="autoscope-footer">
        AutoScope v{APP_VERSION} |
        Intelligent Used Car Market Analytics |
        Machine Learning Powered
    </div>
    """,
    unsafe_allow_html=True
)
