"""
OmniGuard - AI-Powered Fraud Detection System
Streamlit Frontend with Modern Gradient Design
"""

# Try to enable cuML acceleration before other imports
try:
    from src.utils.cuml_accelerator import enable_cuml_acceleration, print_acceleration_status
    enable_cuml_acceleration()
    CUML_AVAILABLE = True
except:
    CUML_AVAILABLE = False

import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import time
from datetime import datetime
from pathlib import Path

# API Configuration
API_BASE = "http://localhost:8000"
SAMPLES_DIR = Path(__file__).resolve().parent / "samples"

# Page Configuration
st.set_page_config(
    page_title="OmniGuard | AI Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for Gradient Background and Modern Design
st.markdown("""
<style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%);
        background-attachment: fixed;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 50%, #d946ef 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3.5rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.5rem;
    }

    .sub-header {
        color: #94a3b8;
        text-align: center;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }

    /* Card styling */
    .css-1d391kg, .css-12w0qpk {
        background: rgba(30, 41, 59, 0.8);
        backdrop-filter: blur(10px);
        border-radius: 16px;
        border: 1px solid rgba(99, 102, 241, 0.3);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(139, 92, 246, 0.2) 100%);
        border: 1px solid rgba(99, 102, 241, 0.5);
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
    }

    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(90deg, #6366f1, #d946ef);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .metric-label {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-top: 0.5rem;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.75rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }

    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.6);
    }

    /* Progress bar */
    .stProgress > div > div {
        background: linear-gradient(90deg, #6366f1 0%, #d946ef 100%);
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        background: rgba(30, 41, 59, 0.5);
        border-radius: 12px;
        padding: 0.5rem;
    }

    .stTabs [data-baseweb="tab"] {
        color: #94a3b8;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.75rem 1.5rem;
    }

    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #6366f1 0%, #8b5cf6 100%) !important;
        color: white !important;
    }

    /* Risk level badges */
    .risk-critical {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    .risk-high {
        background: linear-gradient(135deg, #f97316 0%, #ea580c 100%);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    .risk-medium {
        background: linear-gradient(135deg, #eab308 0%, #ca8a04 100%);
        color: black;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    .risk-low {
        background: linear-gradient(135deg, #22c55e 0%, #16a34a 100%);
        color: white;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-weight: 600;
        font-size: 0.85rem;
    }

    /* Dataframe */
    .stDataFrame {
        background: rgba(30, 41, 59, 0.8);
        border-radius: 12px;
    }

    /* Upload zone */
    .upload-zone {
        border: 2px dashed rgba(99, 102, 241, 0.5);
        border-radius: 16px;
        padding: 3rem;
        text-align: center;
        background: rgba(99, 102, 241, 0.1);
        transition: all 0.3s ease;
    }

    .upload-zone:hover {
        border-color: rgba(99, 102, 241, 0.8);
        background: rgba(99, 102, 241, 0.15);
    }

    /* Info boxes */
    .info-box {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.2) 0%, rgba(139, 92, 246, 0.2) 100%);
        border: 1px solid rgba(99, 102, 241, 0.4);
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    /* Section headers */
    h1, h2, h3, h4, h5, h6 {
        color: #f8fafc !important;
    }

    p {
        color: #cbd5e1;
    }

    /* Home intro: bright white body copy + lists */
    .home-intro, .home-intro p, .home-intro li, .home-intro strong, .home-intro h4 {
        color: #ffffff !important;
    }

    /* Sidebar */
    .css-1d391kg {
        background: rgba(15, 23, 42, 0.95);
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if 'datasets' not in st.session_state:
        st.session_state.datasets = []
    if 'models' not in st.session_state:
        st.session_state.models = []
    if 'training_complete' not in st.session_state:
        st.session_state.training_complete = False
    if 'prediction_result' not in st.session_state:
        st.session_state.prediction_result = None
    if 'uploaded_file' not in st.session_state:
        st.session_state.uploaded_file = None
    if 'active_page' not in st.session_state:
        st.session_state.active_page = "home"
    if 'upload_panel' not in st.session_state:
        st.session_state.upload_panel = "import"


def load_datasets():
    """Load available datasets from API."""
    try:
        response = requests.get(f"{API_BASE}/fraud/datasets")
        if response.status_code == 200:
            st.session_state.datasets = response.json()
    except Exception as e:
        st.error(f"Failed to load datasets: {e}")


def load_models():
    """Load available models from API."""
    try:
        response = requests.get(f"{API_BASE}/fraud/models")
        if response.status_code == 200:
            st.session_state.models = response.json()
    except Exception as e:
        st.error(f"Failed to load models: {e}")


def upload_csv_sample(filename: str, table_name: str | None = None) -> bool:
    """POST a CSV from project samples/ to the fraud upload API."""
    path = SAMPLES_DIR / filename
    if not path.is_file():
        st.error(f"Sample file not found: {path}")
        return False
    name = table_name or path.stem
    try:
        with path.open("rb") as f:
            files = {"file": (path.name, f, "text/csv")}
            response = requests.post(
                f"{API_BASE}/fraud/upload",
                files=files,
                data={"table_name": name},
            )
        if response.status_code == 200:
            result = response.json()
            st.success(
                f"Loaded sample **{filename}** → table `{result['table_name']}` "
                f"({result['row_count']:,} rows)"
            )
            load_datasets()
            return True
        st.error(f"Upload failed: {response.text}")
    except Exception as e:
        st.error(f"Error: {e}")
    return False


def upload_dataset_via_api(uploaded_file, table_name: str) -> dict | None:
    """POST multipart to /fraud/upload. Returns JSON on success, else None (errors shown)."""
    try:
        uploaded_file.seek(0)
    except Exception:
        pass
    try:
        response = requests.post(
            f"{API_BASE}/fraud/upload",
            files={"file": uploaded_file},
            data={"table_name": table_name},
        )
        if response.status_code == 200:
            return response.json()
        st.error(f"Upload failed: {response.text}")
    except Exception as e:
        st.error(f"Error: {e}")
    return None


def render_header():
    """Render the main header with gradient effect."""
    st.markdown('<h1 class="main-header">🛡️ OmniGuard</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">AI-Powered Fraud Detection with SQL-Native Data Processing</p>', unsafe_allow_html=True)


def render_upload_section():
    """Import your own files or load bundled samples; driven by upload_panel."""
    panel = st.session_state.get("upload_panel", "import")
    st.markdown("### Data")
    st.caption("Get tables into PostgreSQL via your files or bundled samples, then use **Train** or **Detect** in the bar above.")

    c1, c2 = st.columns(2)
    with c1:
        if st.button(
            "Import my dataset",
            use_container_width=True,
            type="primary" if panel == "import" else "secondary",
        ):
            st.session_state.upload_panel = "import"
            st.rerun()
    with c2:
        if st.button(
            "Use a sample dataset",
            use_container_width=True,
            type="primary" if panel == "samples" else "secondary",
        ):
            st.session_state.upload_panel = "samples"
            st.rerun()

    if panel == "samples":
        render_sample_datasets()

    st.markdown("---")
    st.markdown("#### Upload a file")
    st.markdown("CSV, Excel, or JSON")

    uploaded_file = st.file_uploader(
        "Drag and drop your file here",
        type=['csv', 'xlsx', 'xls', 'json'],
        help="Supports CSV, Excel (xlsx/xls), and JSON files up to 100MB",
    )

    if uploaded_file is not None:
        st.session_state.uploaded_file = uploaded_file

        col1, col2, col3 = st.columns([2, 1, 1])

        with col1:
            table_name = st.text_input(
                "Table Name",
                value=uploaded_file.name.split('.')[0],
                help="Name for the table in the database",
            )

        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Upload to Database", use_container_width=True):
                with st.spinner("Uploading data..."):
                    try:
                        files = {"file": uploaded_file}
                        data = {"table_name": table_name}
                        response = requests.post(
                            f"{API_BASE}/fraud/upload",
                            files=files,
                            data=data,
                        )

                        if response.status_code == 200:
                            result = response.json()
                            st.success(
                                f"Uploaded {result['row_count']} rows into `{result['table_name']}`"
                            )
                            load_datasets()
                        else:
                            st.error(f"Upload failed: {response.text}")
                    except Exception as e:
                        st.error(f"Error: {e}")

        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Clear", use_container_width=True):
                st.session_state.uploaded_file = None
                st.rerun()



def render_sample_datasets():
    """Sample dataset shortcuts (API generate or upload CSV from samples/)."""
    st.markdown("#### Sample datasets")
    st.caption("Files in `samples/` or generated via the API.")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if st.button("API: sample_transactions", use_container_width=True):
            generate_sample_data()

    with col2:
        if st.button("transactions.csv", use_container_width=True):
            with st.spinner("Loading…"):
                upload_csv_sample("transactions.csv")

    with col3:
        if st.button("credit_card_fraud.csv", use_container_width=True):
            with st.spinner("Loading…"):
                upload_csv_sample("credit_card_fraud.csv")

    with col4:
        if st.button("insurance_fraud.csv", use_container_width=True):
            with st.spinner("Loading…"):
                upload_csv_sample("insurance_fraud.csv")


def generate_sample_data():
    """Generate sample transactions via POST /fraud/sample/transactions."""
    with st.spinner("Generating sample data..."):
        try:
            response = requests.post(f"{API_BASE}/fraud/sample/transactions")
            if response.status_code == 200:
                result = response.json()
                tn = result.get("table_name", "sample_transactions")
                st.success(f"Generated {result['row_count']} rows in `{tn}`")
                load_datasets()
            else:
                st.error(f"Failed to generate sample data: {response.text}")
        except Exception as e:
            st.error(f"Error: {e}")


def render_train_section():
    """Render the model training section."""
    st.markdown("---")
    st.markdown("### 🧠 Train Fraud Detection Model")

    if not st.session_state.datasets:
        st.info("📌 Upload or load a sample dataset first.")
        if st.button("Go to Data", key="train_go_data"):
            st.session_state.active_page = "upload"
            st.rerun()
        return

    col1, col2 = st.columns(2)

    with col1:
        table_name = st.selectbox(
            "Select Dataset",
            options=st.session_state.datasets,
            help="Choose the table to train on"
        )

        target_column = st.selectbox(
            "Target Column",
            options=["is_fraud", "fraud", "Class", "label"],
            help="Column containing fraud labels (0=legit, 1=fraud)"
        )

    with col2:
        model_name = st.text_input(
            "Model Name",
            value=f"fraud_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            help="Name for the trained model"
        )

        test_size = st.slider(
            "Test Size",
            min_value=0.1,
            max_value=0.4,
            value=0.2,
            step=0.05,
            help="Proportion of data for testing"
        )

    if st.button("🚀 Start Training", use_container_width=True):
        with st.spinner("Training model... This may take a few minutes"):
            progress_bar = st.progress(0)

            try:
                response = requests.post(
                    f"{API_BASE}/fraud/train",
                    json={
                        "table_name": table_name,
                        "target_column": target_column,
                        "model_name": model_name,
                        "test_size": test_size
                    }
                )

                progress_bar.progress(100)

                if response.status_code == 200:
                    result = response.json()
                    st.session_state.training_complete = True

                    # Display metrics
                    st.success("✅ Training Complete!")

                    col1, col2, col3, col4 = st.columns(4)
                    metrics = result['metrics']

                    with col1:
                        st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-value">{metrics['accuracy']:.1%}</div>
                                <div class="metric-label">Accuracy</div>
                            </div>
                        """, unsafe_allow_html=True)

                    with col2:
                        st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-value">{metrics['precision']:.1%}</div>
                                <div class="metric-label">Precision</div>
                            </div>
                        """, unsafe_allow_html=True)

                    with col3:
                        st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-value">{metrics['recall']:.1%}</div>
                                <div class="metric-label">Recall</div>
                            </div>
                        """, unsafe_allow_html=True)

                    with col4:
                        st.markdown(f"""
                            <div class="metric-card">
                                <div class="metric-value">{metrics['f1']:.1%}</div>
                                <div class="metric-label">F1 Score</div>
                            </div>
                        """, unsafe_allow_html=True)

                    # Show feature importance
                    st.markdown("#### 📊 Feature Importance")
                    feature_imp = result['feature_importance']
                    if feature_imp:
                        fig = px.bar(
                            x=list(feature_imp.keys())[:10],
                            y=list(feature_imp.values())[:10],
                            labels={'x': 'Feature', 'y': 'Importance'},
                            color=list(feature_imp.values())[:10],
                            color_continuous_scale='viridis'
                        )
                        fig.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)',
                            plot_bgcolor='rgba(0,0,0,0)',
                            font_color='#f8fafc'
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    load_models()

                else:
                    st.error(f"Training failed: {response.text}")

            except Exception as e:
                st.error(f"Error during training: {e}")


def render_predict_section():
    """Render the fraud prediction section."""
    st.markdown("---")
    st.markdown("### \U0001f50d Detect Fraud")
    st.caption(
        "Import the file you want analyzed (it is loaded into PostgreSQL), then pick the table and model below. "
        "You can also score data that is already in the database."
    )

    st.markdown("#### Import data for analysis")
    pred_file = st.file_uploader(
        "File to analyze",
        type=['csv', 'xlsx', 'xls', 'json'],
        key="predict_dataset_uploader",
        help="Uploads this file to the database so fraud detection can run on it.",
    )
    if pred_file is not None:
        ic1, ic2, ic3 = st.columns([2, 1, 1])
        with ic1:
            import_table_name = st.text_input(
                "Table name for this upload",
                value=pred_file.name.rsplit(".", 1)[0],
                key="predict_import_table_name",
                help="Name of the table that will hold these rows.",
            )
        with ic2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button(
                "Upload for analysis",
                type="primary",
                use_container_width=True,
                key="predict_upload_for_analysis_btn",
            ):
                with st.spinner("Uploading..."):
                    res = upload_dataset_via_api(pred_file, import_table_name)
                    if res:
                        load_datasets()
                        st.session_state.predict_table = res["table_name"]
                        st.success(
                            f"Loaded **{res['row_count']:,}** rows into `{res['table_name']}`. "
                            "Choose settings below and run detection."
                        )
                        st.rerun()
        with ic3:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("Open Data page", use_container_width=True, key="predict_open_data_page"):
                st.session_state.active_page = "upload"
                st.rerun()

    st.markdown("---")
    st.markdown("#### Run detection")

    if not st.session_state.datasets:
        st.info("\U0001f4cc Import a file above, or add data from the **Data** page.")
        return

    col1, col2 = st.columns(2)

    with col1:
        table_name = st.selectbox(
            "Table to analyze",
            options=st.session_state.datasets,
            key="predict_table",
            help="Dataset to score (including one you just imported).",
        )

    with col2:
        if st.session_state.models:
            model_path = st.selectbox(
                "Select Model",
                options=st.session_state.models,
                key="predict_model"
            )
        else:
            st.info("No trained models yet")
            model_path = None

    col1, col2, col3 = st.columns(3)

    with col1:
        threshold = st.slider(
            "Fraud Threshold",
            min_value=0.1,
            max_value=0.9,
            value=0.5,
            step=0.05,
            help="Probability threshold for flagging fraud"
        )

    with col2:
        return_shap = st.checkbox(
            "Include SHAP Explanations",
            value=True,
            help="Show feature importance for predictions"
        )

    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        send_email = st.checkbox(
            "Send Email Report",
            value=True,
            help="Email fraud report to team"
        )

    if st.button("\U0001f680 Run Fraud Detection", use_container_width=True):
        with st.spinner("Analyzing for fraudulent patterns..."):
            try:
                # Run prediction
                response = requests.post(
                    f"{API_BASE}/fraud/predict",
                    json={
                        "table_name": table_name,
                        "model_path": model_path,
                        "threshold": threshold,
                        "return_shap": return_shap
                    }
                )

                if response.status_code == 200:
                    result = response.json()
                    if result['success']:
                        st.session_state.prediction_result = result['result']
                        display_prediction_results(result['result'])
                    else:
                        st.error(f"Prediction failed: {result.get('error_message', 'Unknown error')}")
                else:
                    st.error(f"API error: {response.text}")

            except Exception as e:
                st.error(f"Error: {e}")


def display_prediction_results(result):
    """Display fraud prediction results with visualizations."""
    st.markdown("---")
    st.markdown("## 📊 Fraud Detection Results")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{result['total_records']:,}</div>
                <div class="metric-label">Total Records</div>
            </div>
        """, unsafe_allow_html=True)

    with col2:
        fraud_color = "#ef4444" if result['fraud_rate'] > 0.1 else "#f59e0b" if result['fraud_rate'] > 0.05 else "#22c55e"
        st.markdown(f"""
            <div class="metric-card" style="border-color: {fraud_color};">
                <div class="metric-value" style="background: linear-gradient(90deg, {fraud_color}, #dc2626); -webkit-background-clip: text;">{result['fraud_count']:,}</div>
                <div class="metric-label">Fraud Detected</div>
            </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{result['fraud_rate']:.1%}</div>
                <div class="metric-label">Fraud Rate</div>
            </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{result['analysis_time_seconds']:.1f}s</div>
                <div class="metric-label">Analysis Time</div>
            </div>
        """, unsafe_allow_html=True)

    # Risk breakdown chart
    st.markdown("### 📈 Risk Level Breakdown")

    predictions = result['predictions']
    risk_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}

    for pred in predictions:
        risk_level = pred.get('risk_level', 'low')
        if risk_level in risk_counts:
            risk_counts[risk_level] += 1

    col1, col2 = st.columns([2, 1])

    with col1:
        # Risk distribution pie chart
        fig = go.Figure(data=[go.Pie(
            labels=list(risk_counts.keys()),
            values=list(risk_counts.values()),
            hole=0.4,
            marker_colors=['#ef4444', '#f97316', '#eab308', '#22c55e']
        )])
        fig.update_layout(
            title="Risk Distribution",
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='#f8fafc',
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.1,
                xanchor="center",
                x=0.5
            )
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Risk Summary")
        for level, count in risk_counts.items():
            if count > 0:
                badge_class = f"risk-{level}"
                st.markdown(f"<span class='{badge_class}'>{level.upper()}</span>: {count} cases", unsafe_allow_html=True)

    # Top risk transactions
    st.markdown("### ⚠️ Top Risk Transactions")

    # Sort by fraud score and get top 10
    sorted_preds = sorted(
        predictions,
        key=lambda x: x.get('fraud_score', 0),
        reverse=True
    )[:10]

    # Create dataframe for display
    risk_df_data = []
    for pred in sorted_preds:
        risk_df_data.append({
            'Row ID': pred['row_id'],
            'Risk Level': pred['risk_level'].upper(),
            'Fraud Score': f"{pred['fraud_score']:.2%}",
            'Confidence': f"{pred['confidence']:.1%}",
            'Is Fraud': '✓' if pred['is_fraud'] else '✗'
        })

    if risk_df_data:
        df = pd.DataFrame(risk_df_data)
        st.dataframe(df, use_container_width=True, hide_index=True)

    # AI Explanations for top risks
    st.markdown("### 🤖 AI Explanations")

    for i, pred in enumerate(sorted_preds[:3], 1):
        with st.expander(f"Case #{i} - Row {pred['row_id']} (Score: {pred['fraud_score']:.1%})"):
            if pred.get('explanation'):
                st.markdown(pred['explanation'])
            else:
                st.info("No AI explanation available")

    # Download results
    st.markdown("### 💾 Export Results")
    col1, col2 = st.columns(2)

    with col1:
        # Create CSV download
        result_df = pd.DataFrame([
            {
                'row_id': p['row_id'],
                'fraud_score': p['fraud_score'],
                'is_fraud': p['is_fraud'],
                'risk_level': p['risk_level'],
                'confidence': p['confidence']
            }
            for p in predictions
        ])

        csv = result_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Full Results (CSV)",
            data=csv,
            file_name=f"fraud_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        # Download top fraud cases
        fraud_df = result_df[result_df['is_fraud'] == True]
        if not fraud_df.empty:
            csv_fraud = fraud_df.to_csv(index=False)
            st.download_button(
                label=f"🚨 Download Fraud Cases Only ({len(fraud_df)} cases)",
                data=csv_fraud,
                file_name=f"fraud_cases_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                use_container_width=True
            )


def render_top_nav():
    """Primary navigation synced with sidebar (Streamlit tabs ignore session state)."""
    labels = [
        ("home", "Home"),
        ("upload", "Data"),
        ("train", "Train"),
        ("predict", "Detect"),
    ]
    cols = st.columns(4)
    for i, (page, label) in enumerate(labels):
        with cols[i]:
            is_here = st.session_state.active_page == page
            if st.button(
                label,
                use_container_width=True,
                type="primary" if is_here else "secondary",
                key=f"topnav_{page}",
            ):
                st.session_state.active_page = page
                st.rerun()


def render_home():
    """Landing: import vs sample vs jump to train/detect."""
    st.markdown("---")
    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("### Welcome to OmniGuard")
        st.markdown(
            """
<div class="home-intro">
<p><strong>OmniGuard</strong> is an advanced fraud detection system that combines:</p>
<ul>
<li>🧠 <strong>7 Machine Learning Models</strong> (XGBoost, Random Forest, Neural Network, etc.)</li>
<li>💻 <strong>Fine-tuned Qwen Model</strong> for SQL-based data cleaning</li>
<li>🤖 <strong>Kimi 2.5 AI</strong> for detailed fraud explanations</li>
<li>📧 <strong>Automated Email Reports</strong> with PDF attachments</li>
</ul>
<h4 style="margin:1rem 0 0.5rem 0;">How It Works:</h4>
<ol>
<li><strong>Upload</strong> your transaction data (CSV, Excel, JSON)</li>
<li><strong>Train</strong> fraud detection models on your data</li>
<li><strong>Detect</strong> fraudulent patterns with AI explanations</li>
<li><strong>Receive</strong> detailed PDF reports via email</li>
</ol>
</div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("#### Get started")
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            if st.button("Import my dataset", use_container_width=True, type="primary"):
                st.session_state.active_page = "upload"
                st.session_state.upload_panel = "import"
                st.rerun()
        with r1c2:
            if st.button("Use a sample dataset", use_container_width=True, type="primary"):
                st.session_state.active_page = "upload"
                st.session_state.upload_panel = "samples"
                st.rerun()

        st.markdown("##### Already have data in the database?")
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            if st.button("Train a model", use_container_width=True):
                st.session_state.active_page = "train"
                st.rerun()
        with r2c2:
            if st.button("Run fraud detection", use_container_width=True):
                st.session_state.active_page = "predict"
                st.rerun()

    with col2:
        st.markdown("""
            <div style="
                background: linear-gradient(135deg, rgba(99, 102, 241, 0.3) 0%, rgba(139, 92, 246, 0.3) 100%);
                border-radius: 16px;
                padding: 2rem;
                text-align: center;
                border: 1px solid rgba(99, 102, 241, 0.5);
            ">
                <div style="font-size: 4rem;">🛡️</div>
                <div style="font-size: 1.5rem; font-weight: 600; margin-top: 1rem; color: #f8fafc;">
                    Protected by AI
                </div>
                <div style="color: #94a3b8; margin-top: 0.5rem;">
                    Advanced fraud detection<br>powered by machine learning
                </div>
            </div>
        """, unsafe_allow_html=True)


def render_sidebar():
    """Render the sidebar with navigation and info."""
    with st.sidebar:
        st.markdown("## 🛡️ OmniGuard")
        st.markdown("---")

        # Navigation
        st.markdown("### 📍 Navigation")

        if st.button("🏠 Home", use_container_width=True):
            st.session_state.active_page = "home"
            st.rerun()
        if st.button("Data", use_container_width=True):
            st.session_state.active_page = "upload"
            st.rerun()
        if st.button("🧠 Train Model", use_container_width=True):
            st.session_state.active_page = "train"
            st.rerun()
        if st.button("🔍 Detect Fraud", use_container_width=True):
            st.session_state.active_page = "predict"
            st.rerun()

        st.markdown("---")

        # System Status
        st.markdown("### 📊 System Status")

        try:
            response = requests.get(f"{API_BASE}/health")
            if response.status_code == 200:
                status = response.json()
                st.success("✅ API Online")
                st.info(f"Database: {status.get('database', 'unknown')}")
                st.info(f"Email: {status.get('email_service', 'unknown')}")
            else:
                st.error("❌ API Offline")
        except:
            st.error("❌ Cannot connect to API")

        st.markdown("---")

        # Stats
        st.markdown("### 📈 Quick Stats")
        st.info(f"Datasets: {len(st.session_state.datasets)}")
        st.info(f"Models: {len(st.session_state.models)}")

        st.markdown("---")
        st.caption("v1.0.0 | AI-Powered Fraud Detection")


def main():
    """Main application entry point."""
    init_session_state()

    # Load data on startup
    load_datasets()
    load_models()

    # Render sidebar
    render_sidebar()

    # Render main content
    render_header()
    render_top_nav()
    st.markdown("---")

    page = st.session_state.active_page
    if page == "home":
        render_home()
    elif page == "upload":
        render_upload_section()
    elif page == "train":
        render_train_section()
    elif page == "predict":
        render_predict_section()
        if st.session_state.prediction_result:
            st.markdown("---")
            st.markdown("### Previous Results")
            display_prediction_results(st.session_state.prediction_result)


if __name__ == "__main__":
    main()
