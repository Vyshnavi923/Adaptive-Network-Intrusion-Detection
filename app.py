import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components

from config import (
    TRAIN_FILE,
    TEST_FILE,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    OUTPUT_DIR,
    EVALUATION_DIR,
    PREDICTION_DIR,
    MONITORING_DIR,
    PLOTS_DIR,
    TOP_K_FEATURES,
    SEQUENCE_LENGTH,
    EPOCHS,
    BATCH_SIZE,
    LSTM_UNITS,
    DROPOUT,
    LEARNING_RATE,
    KS_P_VALUE_THRESHOLD,
    DRIFT_FEATURE_RATIO_THRESHOLD,
    DEFAULT_THRESHOLD,
    MAX_PERFORMANCE_DROP,
)
from src.data_loader import (
    FEATURES,
    CATEGORICAL_FEATURES,
    load_nsl_kdd,
    binary_labels,
    attack_category_labels,
    dataset_quality_report,
    get_class_names,
)
from src.pipeline import (
    train_initial,
    load_saved_model,
    list_available_modes,
    set_active_mode,
)
from src.feature_selection import plot_feature_importance
from src.detection import predict_frame, summarize_predictions
from src.monitoring import (
    monitor_traffic_batch,
    load_monitoring_history,
)
from src.evaluation import (
    plot_confusion_matrix,
    plot_training_history,
    plot_per_class_metrics,
)
from src.adaptive_update import adaptive_retrain


# ============================================================
# PAGE CONFIGURATION & DARK CYBERSECURITY SOC THEME
# ============================================================

st.set_page_config(
    page_title="Adaptive Hybrid NIDS — SOC Console",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

SOC_CSS = """
<style>
    .stApp {
        background-color: #070b14;
        color: #f1f5f9;
        font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
    }
    header[data-testid="stHeader"] {
        background-color: #070b14 !important;
        border-bottom: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] {
        background-color: #0b1120 !important;
        border-right: 1px solid #1e293b;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
        color: #e2e8f0 !important;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #0f172a, #111c33);
        border: 1px solid #1e293b;
        border-left: 3px solid #22d3ee;
        border-radius: 8px;
        padding: 12px 16px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.35);
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] p {
        color: #cbd5e1 !important;
        font-size: 0.78rem !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] > div {
        color: #f8fafc !important;
        font-family: 'JetBrains Mono', 'Consolas', monospace;
        font-size: 1.18rem !important;
        font-weight: 700 !important;
        line-height: 1.25 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: clip !important;
    }
    .soc-banner {
        background: linear-gradient(90deg, #0f172a 0%, #162447 100%);
        border: 1px solid #1e3a5f;
        border-left: 4px solid #22d3ee;
        border-radius: 8px;
        padding: 14px 20px;
        margin-bottom: 16px;
    }
    .soc-badge-ok {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: rgba(16, 185, 129, 0.16);
        color: #34d399;
        border: 1px solid #10b981;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .soc-badge-warn {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: rgba(245, 158, 11, 0.16);
        color: #fbbf24;
        border: 1px solid #f59e0b;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .soc-badge-alert {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        background-color: rgba(239, 68, 68, 0.16);
        color: #f87171;
        border: 1px solid #ef4444;
        font-size: 0.78rem;
        font-weight: 600;
    }
    h1, h2, h3, h4 {
        color: #f1f5f9 !important;
        letter-spacing: -0.01em;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #0b1120;
        padding: 4px;
        border-radius: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        color: #cbd5e1;
        border-radius: 6px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1e293b !important;
        color: #22d3ee !important;
    }
</style>
"""
st.markdown(SOC_CSS, unsafe_allow_html=True)


# ============================================================
# CACHED DATA & ARTIFACT LOADERS
# ============================================================

@st.cache_data(show_spinner=False)
def load_cached_nsl_kdd(file_path_str):
    return load_nsl_kdd(file_path_str, require_label=True)


@st.cache_data(show_spinner=False)
def load_cached_quality(file_path_str):
    df = load_nsl_kdd(file_path_str, require_label=True)
    return dataset_quality_report(df)


def read_json_if_exists(path):
    p = Path(path)
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return None
    return None


def model_exists(mode=None):
    if mode is None:
        return (MODEL_DIR / "lstm_model.keras").exists()
    return (MODEL_DIR / "lstm" / f"lstm_model_{mode}.keras").exists()


def get_active_info():
    info = read_json_if_exists(MODEL_DIR / "training_info.json")
    return info or {}


def render_mermaid(mermaid_code, height=520):
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <script src="https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js"></script>
      <style>
        body {{
          background-color: #0f172a;
          color: #f8fafc;
          margin: 0;
          padding: 12px;
          font-family: Inter, Segoe UI, sans-serif;
        }}
        .mermaid {{
          display: flex;
          justify-content: center;
        }}
      </style>
    </head>
    <body>
      <div class="mermaid">
{mermaid_code}
      </div>
      <script>
        mermaid.initialize({{
          startOnLoad: true,
          theme: 'dark',
          themeVariables: {{
            primaryColor: '#1e293b',
            primaryTextColor: '#f8fafc',
            primaryBorderColor: '#22d3ee',
            lineColor: '#38bdf8',
            secondaryColor: '#0f172a',
            tertiaryColor: '#1e293b'
          }}
        }});
      </script>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=True)


# ============================================================
# HEADER & SIDEBAR NAVIGATION
# ============================================================

active_info = get_active_info()
available_modes = list_available_modes(MODEL_DIR)

st.markdown(
    """
    <div class="soc-banner">
        <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap;">
            <div>
                <h2 style="margin:0; font-size:1.45rem;">🛡️ Adaptive Network Intrusion Detection Console</h2>
                <div style="color:#94a3b8; font-size:0.86rem; margin-top:2px;">
                    Hybrid Random Forest Feature Selection + LSTM Sequence Classifier | NSL-KDD Benchmark & Closed-Loop Drift Adaptation
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown("### SOC Navigation")
    page = st.radio(
        "Module View",
        [
            "Overview Dashboard",
            "Dataset Explorer",
            "Model Training",
            "Feature Selection",
            "Intrusion Detection",
            "Traffic Monitoring",
            "Adaptive Model Update",
            "Model Evaluation",
            "Project Architecture",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### System State")
    if model_exists():
        active_mode = active_info.get("mode") or "binary"
        st.markdown(
            f'<span class="soc-badge-ok">ACTIVE MODEL: {active_mode.upper()}</span>',
            unsafe_allow_html=True,
        )
        st.caption(
            f"Version: `{active_info.get('model_version') or 'initial'}`  \n"
            f"Top-K: `{active_info.get('top_k', '-')}` | Seq: `{active_info.get('sequence_length', '-')}`"
        )
        if len(available_modes) > 1:
            switch_mode = st.selectbox(
                "Switch Active Saved Mode",
                available_modes,
                index=available_modes.index(active_mode) if active_mode in available_modes else 0,
            )
            if switch_mode != active_mode and st.button("Activate Selected Mode", use_container_width=True):
                set_active_mode(MODEL_DIR, switch_mode)
                st.rerun()
    else:
        st.markdown('<span class="soc-badge-warn">NO TRAINED MODEL</span>', unsafe_allow_html=True)
        st.caption("Go to **Model Training** to train the initial RF-LSTM pipeline.")

    latest_mon = read_json_if_exists(MONITORING_DIR / "latest_monitoring_summary.json")
    if latest_mon:
        status = latest_mon.get("overall_status") or "Unknown"
        badge_cls = "soc-badge-ok" if status == "Stable" else ("soc-badge-alert" if "Significant" in status else "soc-badge-warn")
        st.markdown(f'<span class="{badge_cls}">DRIFT: {status.upper()}</span>', unsafe_allow_html=True)

    st.divider()
    st.caption(
        "Scope Notice: Evaluates historical NSL-KDD connection records and controlled "
        "observation windows (not live NIC packet capture)."
    )


# ============================================================
# PAGE 1: OVERVIEW DASHBOARD
# ============================================================

if page == "Overview Dashboard":
    st.subheader("Security Operations Overview")

    active_metrics = read_json_if_exists(MODEL_DIR / "metrics.json")
    pred_path = PREDICTION_DIR / "predictions.csv"
    mon_history = load_monitoring_history()

    if TRAIN_FILE.exists() and TEST_FILE.exists():
        train_q = load_cached_quality(str(TRAIN_FILE))
        test_q = load_cached_quality(str(TEST_FILE))
        total_records = train_q["records"] + test_q["records"]
        total_normal = train_q["normal_records"] + test_q["normal_records"]
        total_attack = train_q["attack_records"] + test_q["attack_records"]
        attack_pct = (total_attack / total_records * 100.0) if total_records else 0.0
    else:
        train_q = test_q = None
        total_records = total_normal = total_attack = 0
        attack_pct = 0.0

    mode_display = (active_info.get("mode") or "N/A").title()
    ts_display = (active_info.get("timestamp") or "—")[:19].replace("T", " ")
    ver_display = (active_info.get("model_version") or "—").replace("_", " ").title()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("System Status", "Operational" if model_exists() else "Awaiting Training")
    c2.metric("Benchmark Dataset", "NSL-KDD (41 Features)")
    c3.metric("Total Benchmark Records", f"{total_records:,}")
    c4.metric("Attack Traffic Share", f"{attack_pct:.2f}%")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Normal Traffic Count", f"{total_normal:,}")
    c6.metric("Attack Traffic Count", f"{total_attack:,}")
    c7.metric("Active Hybrid Model", f"RF-LSTM ({mode_display})" if model_exists() else "Not Trained")
    c8.metric(
        "Selected RF Features",
        f"{active_info.get('top_k', 0)} / {active_info.get('total_processed_features', 121)}"
        if model_exists() else "—",
    )

    c9, c10, c11, c12 = st.columns(4)
    c9.metric(
        "Current Drift Status",
        latest_mon.get("overall_status", "Not Evaluated") if latest_mon else "Not Evaluated",
    )
    c10.metric(
        "Drifting Features",
        f"{latest_mon.get('drifting_features_count', 0)} / {latest_mon.get('monitored_features_count', 38)}"
        if latest_mon else "—",
    )
    c11.metric("Last Training Timestamp", ts_display if active_info else "—")
    c12.metric("Model Version", ver_display if active_info else "—")

    st.divider()

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Normal vs Attack Distribution (Train + Test)")
        if train_q and test_q:
            dist_df = pd.DataFrame([
                {"Split": "KDDTrain+", "Class": "Normal", "Count": train_q["normal_records"]},
                {"Split": "KDDTrain+", "Class": "Attack", "Count": train_q["attack_records"]},
                {"Split": "KDDTest+", "Class": "Normal", "Count": test_q["normal_records"]},
                {"Split": "KDDTest+", "Class": "Attack", "Count": test_q["attack_records"]},
            ])
            fig, ax = plt.subplots(figsize=(6.2, 3.8), facecolor="#0f172a")
            ax.set_facecolor("#0f172a")
            sns.barplot(data=dist_df, x="Split", y="Count", hue="Class", palette=["#10b981", "#ef4444"], ax=ax)
            ax.tick_params(colors="#cbd5e1")
            ax.set_xlabel("", color="#cbd5e1")
            ax.set_ylabel("Record Count", color="#cbd5e1")
            for spine in ax.spines.values():
                spine.set_color("#334155")
            ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.warning("NSL-KDD files not found in `dataset/original/`.")

    with col_right:
        st.markdown("#### Attack Category Breakdown (NSL-KDD Taxonomy)")
        if train_q and test_q:
            cats = ["Normal", "DoS", "Probe", "R2L", "U2R"]
            cat_df = pd.DataFrame([
                {
                    "Category": c,
                    "KDDTrain+": train_q["category_counts"].get(c, 0),
                    "KDDTest+": test_q["category_counts"].get(c, 0),
                }
                for c in cats
            ]).melt(id_vars="Category", var_name="Split", value_name="Count")
            fig, ax = plt.subplots(figsize=(6.2, 3.8), facecolor="#0f172a")
            ax.set_facecolor("#0f172a")
            sns.barplot(data=cat_df, x="Category", y="Count", hue="Split", palette=["#22d3ee", "#f59e0b"], ax=ax)
            ax.tick_params(colors="#cbd5e1")
            ax.set_xlabel("", color="#cbd5e1")
            ax.set_ylabel("Record Count", color="#cbd5e1")
            for spine in ax.spines.values():
                spine.set_color("#334155")
            ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
            st.pyplot(fig)
            plt.close(fig)

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        eval_scope = active_metrics.get("evaluated_on", "KDDTest+") if active_metrics else "KDDTest+"
        st.markdown(f"#### Active Model Performance Summary ({eval_scope})")
        if active_metrics:
            perf_df = pd.DataFrame([
                {"Metric": "Accuracy", "Score (%)": active_metrics["accuracy"] * 100.0},
                {"Metric": "Precision", "Score (%)": active_metrics["precision"] * 100.0},
                {"Metric": "Recall", "Score (%)": active_metrics["recall"] * 100.0},
                {"Metric": "F1-Score", "Score (%)": active_metrics["f1_score"] * 100.0},
                {"Metric": "Macro F1", "Score (%)": active_metrics.get("macro_f1", active_metrics["f1_score"]) * 100.0},
                {"Metric": "False Alarm Rate", "Score (%)": active_metrics["false_alarm_rate"] * 100.0},
            ])
            st.dataframe(perf_df.style.format({"Score (%)": "{:.2f}"}), use_container_width=True, hide_index=True)
        else:
            st.info("Train a model to populate evaluation performance metrics.")

    with col_p2:
        st.markdown("#### Latest Detection Output & Monitoring History")
        if pred_path.exists():
            try:
                latest_preds = pd.read_csv(pred_path)
                if not latest_preds.empty and "predicted_class" in latest_preds.columns:
                    pred_sum = summarize_predictions(latest_preds)
                    st.write(
                        f"**Latest Saved Predictions (`predictions.csv`):** {pred_sum['total_records']:,} records | "
                        f"Normal: {pred_sum['normal_records']:,} | Attack: {pred_sum['attack_records']:,} "
                        f"({pred_sum['attack_percentage']:.2f}%)"
                    )
                    st.bar_chart(latest_preds["predicted_class"].value_counts())
                else:
                    st.info("Saved predictions file is empty.")
            except Exception as exc:
                st.warning(f"Could not read saved predictions: {exc}")
        else:
            st.info("No saved detection run yet. Use the **Intrusion Detection** page.")

        if mon_history:
            hist_tbl = pd.DataFrame([
                {
                    "Time": (h.get("timestamp") or "")[:19],
                    "Batch": h.get("batch_name", ""),
                    "Status": h.get("overall_status", ""),
                    "Drift %": round(h.get("drift_percentage", 0.0), 1),
                    "Drifting": f"{h.get('drifting_features_count', 0)}/{h.get('monitored_features_count', 0)}",
                }
                for h in mon_history[-5:]
            ])
            st.dataframe(hist_tbl, use_container_width=True, hide_index=True)


# ============================================================
# PAGE 2: DATASET EXPLORER
# ============================================================

elif page == "Dataset Explorer":
    st.subheader("NSL-KDD Dataset Explorer & Schema Validator")

    source_choice = st.radio(
        "Select Dataset Source",
        ["KDDTrain+ (Official Train)", "KDDTest+ (Official Test)", "Upload Custom TXT / CSV"],
        horizontal=True,
    )

    active_df = None
    source_name = ""

    if source_choice == "KDDTrain+ (Official Train)":
        if TRAIN_FILE.exists():
            active_df = load_cached_nsl_kdd(str(TRAIN_FILE))
            source_name = "KDDTrain+.txt"
        else:
            st.error(f"Missing training file at `{TRAIN_FILE}`.")
    elif source_choice == "KDDTest+ (Official Test)":
        if TEST_FILE.exists():
            active_df = load_cached_nsl_kdd(str(TEST_FILE))
            source_name = "KDDTest+.txt"
        else:
            st.error(f"Missing test file at `{TEST_FILE}`.")
    else:
        uploaded = st.file_uploader(
            "Upload NSL-KDD TXT or CSV (41 features + label [+ optional difficulty])",
            type=["txt", "csv"],
            key="explorer_upload",
        )
        if uploaded is not None:
            tmp_path = OUTPUT_DIR / "explorer_uploaded.txt"
            tmp_path.write_bytes(uploaded.getvalue())
            try:
                active_df = load_nsl_kdd(tmp_path, require_label=False)
                source_name = uploaded.name
                st.success(f"Validated uploaded file `{uploaded.name}` successfully.")
            except Exception as exc:
                st.error(f"Schema validation error: {exc}")

    if active_df is not None:
        q = dataset_quality_report(active_df)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Rows", f"{q['records']:,}")
        m2.metric("Columns", f"{q['columns']}")
        m3.metric("Missing Values", f"{q['missing_values']}")
        m4.metric("Full Duplicates", f"{q['duplicate_rows']}")
        m5.metric("Feature Duplicates", f"{q['feature_duplicate_rows']}")

        tab1, tab2, tab3, tab4 = st.tabs([
            "Dataset Preview",
            "Class & Attack Distributions",
            "Feature Schema & Quality",
            "Train vs Test Summary",
        ])

        with tab1:
            max_preview = min(200, len(active_df))
            if max_preview <= 10:
                st.dataframe(active_df, use_container_width=True)
            else:
                n_rows = st.slider("Preview rows", 10, max_preview, min(25, max_preview))
                st.dataframe(active_df.head(n_rows), use_container_width=True)

        with tab2:
            if q["has_label"]:
                col_a, col_b = st.columns(2)
                with col_a:
                    st.markdown("**Binary Class Distribution (Normal vs Attack)**")
                    bin_series = pd.Series(
                        ["Attack" if v == 1 else "Normal" for v in binary_labels(active_df["label"])]
                    ).value_counts()
                    st.bar_chart(bin_series)

                with col_b:
                    st.markdown("**5-Class NSL-KDD Category Distribution**")
                    cat_series = attack_category_labels(active_df["label"], allow_unknown=True).value_counts()
                    st.bar_chart(cat_series)

                st.markdown("**Top Specific Attack Labels**")
                st.bar_chart(active_df["label"].value_counts().head(20))
            else:
                st.info("Uploaded file has 41 feature columns (unlabelled); label distributions are not applicable.")

        with tab3:
            st.write(f"**Source:** `{source_name}`")
            schema_df = pd.DataFrame([
                {
                    "Index": i + 1,
                    "Feature": col,
                    "Type": "Categorical" if col in CATEGORICAL_FEATURES else "Numeric",
                    "Dtype": str(active_df[col].dtype),
                    "Unique Values": int(active_df[col].nunique()),
                    "Missing": int(active_df[col].isna().sum()),
                }
                for i, col in enumerate(FEATURES)
            ])
            st.dataframe(schema_df, use_container_width=True, hide_index=True)

        with tab4:
            if TRAIN_FILE.exists() and TEST_FILE.exists():
                tr_q = load_cached_quality(str(TRAIN_FILE))
                te_q = load_cached_quality(str(TEST_FILE))
                comp_tbl = pd.DataFrame([
                    {"Dataset": "KDDTrain+", "Records": tr_q["records"], "Normal": tr_q["normal_records"], "Attack": tr_q["attack_records"], "Unique Labels": tr_q["unique_labels"], "Full Duplicates": tr_q["duplicate_rows"], "Feature Duplicates": tr_q["feature_duplicate_rows"]},
                    {"Dataset": "KDDTest+", "Records": te_q["records"], "Normal": te_q["normal_records"], "Attack": te_q["attack_records"], "Unique Labels": te_q["unique_labels"], "Full Duplicates": te_q["duplicate_rows"], "Feature Duplicates": te_q["feature_duplicate_rows"]},
                ])
                st.dataframe(comp_tbl, use_container_width=True, hide_index=True)


# ============================================================
# PAGE 3: MODEL TRAINING
# ============================================================

elif page == "Model Training":
    st.subheader("Train Hybrid RF–LSTM Intrusion Detection Pipeline")

    st.info(
        "Training fits MinMaxScaler, OneHotEncoder, Random Forest feature selection, and LSTM "
        "strictly on an 85%/15% stratified split of KDDTrain+. KDDTest+ remains completely untouched "
        "until final evaluation."
    )

    batch_opts = [64, 128, 256]
    unit_opts = [32, 64, 128]
    lr_opts = [0.0005, 0.001, 0.002]

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        train_mode = st.selectbox("Classification Mode", ["binary", "multiclass"], index=0)
        top_k = st.number_input("Top-K RF Features", min_value=5, max_value=122, value=int(TOP_K_FEATURES))
        seq_len = st.number_input("LSTM Window Length", min_value=1, max_value=20, value=int(SEQUENCE_LENGTH))

    with col_cfg2:
        epochs = st.number_input("Max Training Epochs", min_value=1, max_value=100, value=int(EPOCHS))
        batch_size = st.selectbox(
            "Batch Size",
            batch_opts,
            index=batch_opts.index(BATCH_SIZE) if BATCH_SIZE in batch_opts else 1,
        )
        lstm_units = st.selectbox(
            "LSTM Hidden Units",
            unit_opts,
            index=unit_opts.index(LSTM_UNITS) if LSTM_UNITS in unit_opts else 1,
        )

    with col_cfg3:
        dropout = st.slider("Dropout Rate", 0.1, 0.5, float(DROPOUT), step=0.05)
        learning_rate = st.select_slider(
            "Learning Rate",
            options=lr_opts,
            value=LEARNING_RATE if LEARNING_RATE in lr_opts else 0.001,
        )
        run_ablation = st.checkbox("Also run Top-K validation ablation", value=False)

    st.warning(
        "Sequence Note: NSL-KDD rows lack packet timestamps; LSTM windows use file-row order "
        "as an ordered-record sequence approximation with causal left-padding on initial boundary rows."
    )

    if st.button("Train Initial Hybrid RF-LSTM Model", type="primary"):
        if not TRAIN_FILE.exists() or not TEST_FILE.exists():
            st.error("Missing `KDDTrain+.txt` or `KDDTest+.txt` in `dataset/original/`.")
        else:
            with st.spinner("Training Preprocessing + Random Forest + LSTM... Please wait."):
                res = train_initial(
                    TRAIN_FILE,
                    TEST_FILE,
                    model_dir=MODEL_DIR,
                    top_k=int(top_k),
                    sequence_length=int(seq_len),
                    epochs=int(epochs),
                    batch_size=int(batch_size),
                    lstm_units=int(lstm_units),
                    dropout=float(dropout),
                    learning_rate=float(learning_rate),
                    mode=train_mode,
                    run_ablation=run_ablation,
                )
            st.session_state["last_training_result"] = {
                "mode": res["mode"],
                "metrics": res["metrics"],
                "rf_metrics": res["rf_metrics"],
                "rf_topk_metrics": res["rf_topk_metrics"],
                "training_seconds": res["training_seconds"],
                "prediction_seconds": res["prediction_seconds"],
                "history": res["history"],
                "selected_features": res["selected_features"],
            }
            st.success(
                f"Training & KDDTest+ evaluation completed in {res['training_seconds']:.2f}s "
                f"(Mode: {train_mode.upper()})."
            )

    display_mode = st.session_state.get("last_training_result", {}).get(
        "mode", active_info.get("mode", "binary")
    )
    hist_path = MODEL_DIR / f"training_history_{display_mode}.json"
    eval_path = EVALUATION_DIR / f"initial_evaluation_{display_mode}.json"

    if hist_path.exists() and eval_path.exists():
        hist_data = read_json_if_exists(hist_path)
        eval_data = read_json_if_exists(eval_path)
        if hist_data and eval_data and "hybrid_rf_lstm" in eval_data:
            lstm_m = eval_data["hybrid_rf_lstm"]

            st.markdown(f"#### Latest Training Results (`{display_mode.upper()}` Mode)")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Test Accuracy", f"{lstm_m['accuracy']*100:.2f}%")
            m2.metric("Macro F1", f"{lstm_m['macro_f1']*100:.2f}%")
            m3.metric("Weighted F1", f"{lstm_m['weighted_f1']*100:.2f}%")
            m4.metric("False Alarm Rate", f"{lstm_m['false_alarm_rate']*100:.2f}%")
            m5.metric("Training Time", f"{lstm_m.get('training_seconds', 0.0):.2f}s")

            fig_hist = plot_training_history(
                hist_data, title=f"LSTM Training & Validation Curves ({display_mode.title()})"
            )
            st.pyplot(fig_hist)
            plt.close(fig_hist)

            comp_csv = EVALUATION_DIR / f"rf_vs_lstm_comparison_{display_mode}.csv"
            if comp_csv.exists():
                st.markdown("#### Baseline vs Hybrid Comparison (KDDTest+)")
                st.dataframe(pd.read_csv(comp_csv), use_container_width=True, hide_index=True)


# ============================================================
# PAGE 4: FEATURE SELECTION
# ============================================================

elif page == "Feature Selection":
    st.subheader("Random Forest Feature Selection & Importance Analysis")

    sel_mode = st.selectbox(
        "Inspect Feature Selection for Mode",
        available_modes if available_modes else ["binary"],
    )

    fi_path = MODEL_DIR / "random_forest" / f"feature_importance_{sel_mode}.csv"
    if not fi_path.exists():
        fi_path = MODEL_DIR / "feature_importance.csv"

    if fi_path.exists():
        fi_df = pd.read_csv(fi_path)
        if "feature" not in fi_df.columns:
            fi_df = fi_df.rename(columns={fi_df.columns[0]: "feature"})
            fi_df["rank"] = np.arange(1, len(fi_df) + 1)
            fi_df["cumulative_importance"] = fi_df["importance"].cumsum()
            fi_df["selected"] = fi_df["rank"] <= TOP_K_FEATURES
            fi_df["status"] = np.where(fi_df["selected"], "Selected", "Rejected")

        selected_mask = fi_df["selected"].astype(str).str.strip().str.lower().isin(["true", "1", "yes"])
        selected_df = fi_df[selected_mask]
        rejected_df = fi_df[~selected_mask]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Encoded Features", f"{len(fi_df)}")
        c2.metric("Selected Top-K Features", f"{len(selected_df)}")
        c3.metric("Rejected Features", f"{len(rejected_df)}")
        c4.metric(
            "Cumulative Importance Retained",
            f"{selected_df['importance'].sum()*100:.2f}%",
        )

        if len(fi_df) > 1:
            min_n = min(5, len(fi_df))
            max_n = min(60, len(fi_df))
            default_n = min(25, max_n)
            top_n = st.slider("Features to visualize", min_n, max_n, default_n) if min_n < max_n else max_n
            fig_fi = plot_feature_importance(
                fi_df,
                top_n=top_n,
                title=f"Top-{top_n} Random Forest Feature Importance ({sel_mode.title()})",
            )
            st.pyplot(fig_fi)
            plt.close(fig_fi)

        t1, t2, t3 = st.tabs(["Full Feature Ranking", "Selected Features", "Rejected Features"])
        with t1:
            st.dataframe(fi_df, use_container_width=True, hide_index=True)
        with t2:
            st.dataframe(selected_df, use_container_width=True, hide_index=True)
        with t3:
            st.dataframe(rejected_df, use_container_width=True, hide_index=True)

        ablation_path = EVALUATION_DIR / f"topk_ablation_{sel_mode}.csv"
        if ablation_path.exists():
            st.markdown("#### Top-K Validation Ablation Study (KDDTrain+ Validation Split Only)")
            ab_df = pd.read_csv(ablation_path)
            st.dataframe(ab_df, use_container_width=True, hide_index=True)
    else:
        st.info("Train a model first to generate Random Forest feature importance scores.")


# ============================================================
# PAGE 5: INTRUSION DETECTION
# ============================================================

elif page == "Intrusion Detection":
    st.subheader("Batch Intrusion Detection & Attack Categorization")

    if not model_exists():
        st.error("No trained model found. Train a model on the **Model Training** page first.")
    else:
        det_mode = st.selectbox(
            "Detection Model Mode",
            available_modes if available_modes else [active_info.get("mode", "binary")],
        )
        bundle = load_saved_model(MODEL_DIR, mode=det_mode if det_mode in available_modes else None)
        b_info = bundle["info"]
        actual_mode = b_info.get("mode", "binary")

        st.caption(
            f"Using `{actual_mode.upper()}` RF-LSTM model | Top-{len(bundle['selected_features'])} features | "
            f"Sequence length: `{b_info['sequence_length']}` | 1-to-1 row-aligned inference."
        )

        threshold = None
        if actual_mode == "binary":
            threshold = st.slider("Attack Decision Threshold", 0.10, 0.90, float(DEFAULT_THRESHOLD), 0.05)

        input_source = st.radio(
            "Batch Input Source",
            ["Upload NSL-KDD TXT / CSV File", "Use Official KDDTest+.txt (22,544 records)"],
            horizontal=True,
        )

        frame = None
        if input_source == "Upload NSL-KDD TXT / CSV File":
            uploaded = st.file_uploader(
                "Upload NSL-KDD TXT or CSV (41 features, 42 with label, or 43 with label + difficulty)",
                type=["txt", "csv"],
                key="det_upload",
            )
            if uploaded is not None:
                temp_path = OUTPUT_DIR / "uploaded_batch.txt"
                temp_path.write_bytes(uploaded.getvalue())
                try:
                    frame = load_nsl_kdd(temp_path, require_label=False)
                except Exception as exc:
                    st.error(f"Could not parse/validate file: {exc}")
        else:
            if TEST_FILE.exists():
                frame = load_cached_nsl_kdd(str(TEST_FILE))
            else:
                st.error(f"Missing `{TEST_FILE}`.")

        if frame is not None:
            st.success(f"Validated batch ready for detection: **{len(frame):,}** records × **{frame.shape[1]}** columns.")

            if st.button("Run Intrusion Detection", type="primary"):
                with st.spinner("Running preprocessing, Top-K feature filtering, and LSTM classification..."):
                    results = predict_frame(
                        frame,
                        bundle["preprocessor"],
                        bundle["feature_names"],
                        bundle["selected_features"],
                        bundle["lstm_model"],
                        sequence_length=int(b_info["sequence_length"]),
                        mode=actual_mode,
                        class_names=b_info["class_names"],
                        threshold=threshold,
                    )
                PREDICTION_DIR.mkdir(parents=True, exist_ok=True)
                pred_out = PREDICTION_DIR / "predictions.csv"
                results.to_csv(pred_out, index=False)
                st.session_state["latest_detection_results"] = results
                st.session_state["latest_detection_mode"] = actual_mode
                st.success(f"Detection completed in {results.attrs.get('prediction_seconds', 0.0):.3f}s and saved to `{pred_out}`.")

        if "latest_detection_results" in st.session_state:
            results = st.session_state["latest_detection_results"]
            res_mode = st.session_state.get("latest_detection_mode", actual_mode)
            st.caption(f"Showing results from latest `{res_mode.upper()}` detection run.")
            summary = summarize_predictions(results)

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Total Records", f"{summary['total_records']:,}")
            k2.metric("Normal Records", f"{summary['normal_records']:,}")
            k3.metric("Attack Records", f"{summary['attack_records']:,}")
            k4.metric("Attack Percentage", f"{summary['attack_percentage']:.2f}%")
            k5.metric("Mean Confidence", f"{summary['mean_confidence']*100:.2f}%")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Prediction Class Distribution")
                st.bar_chart(results["predicted_class"].value_counts())
            with col2:
                st.markdown("#### Prediction Confidence Distribution")
                fig, ax = plt.subplots(figsize=(6, 3.5), facecolor="#0f172a")
                ax.set_facecolor("#0f172a")
                ax.hist(results["confidence"], bins=25, color="#22d3ee", edgecolor="#0f172a", alpha=0.85)
                ax.set_xlabel("Confidence Score", color="#cbd5e1")
                ax.set_ylabel("Records", color="#cbd5e1")
                ax.tick_params(colors="#cbd5e1")
                for spine in ax.spines.values():
                    spine.set_color("#334155")
                st.pyplot(fig)
                plt.close(fig)

            base_cols = [
                "record_index", "protocol_type", "service", "flag", "label",
                "predicted_class", "predicted_binary", "attack_probability",
                "prob_Normal", "prob_DoS", "prob_Probe", "prob_R2L", "prob_U2R",
                "confidence", "sequence_window_mode",
            ]
            display_cols = [c for c in base_cols if c in results.columns]
            st.markdown("#### Detailed Record Predictions (Top 200 Rows)")
            st.dataframe(results[display_cols].head(200), use_container_width=True, hide_index=True)

            csv_bytes = results.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Full Predictions CSV",
                data=csv_bytes,
                file_name="predictions.csv",
                mime="text/csv",
                type="primary",
            )


# ============================================================
# PAGE 6: TRAFFIC MONITORING
# ============================================================

elif page == "Traffic Monitoring":
    st.subheader("Traffic Distribution & Performance Drift Monitoring")

    st.info(
        "Distinction Notice: Two-sample Kolmogorov-Smirnov (KS) tests detect **feature distribution drift** "
        "(covariate shift). Distribution shift alone does not prove concept drift or accuracy degradation "
        "unless verified ground-truth labels demonstrate degraded performance."
    )

    mon_source = st.radio(
        "Monitoring Experiment Mode",
        [
            "Controlled Historical Window (KDDTrain+ Reference vs KDDTest+ Window)",
            "Upload Reference & Observation Files (TXT / CSV)",
        ],
        horizontal=True,
    )

    col_m1, col_m2, col_m3 = st.columns(3)
    with col_m1:
        p_thresh = st.number_input("KS P-value Significance Threshold", 0.001, 0.200, float(KS_P_VALUE_THRESHOLD), format="%.3f")
    with col_m2:
        drift_ratio_thresh = st.slider("Alert Drift Feature Ratio Threshold", 0.05, 0.80, float(DRIFT_FEATURE_RATIO_THRESHOLD), 0.05)
    with col_m3:
        window_size = st.number_input("Controlled Window Size (rows)", 100, 22544, 5000, step=500)

    ref_df = obs_df = None
    batch_label = "observation_window"

    if mon_source.startswith("Controlled"):
        if TRAIN_FILE.exists() and TEST_FILE.exists():
            full_tr = load_cached_nsl_kdd(str(TRAIN_FILE))
            full_te = load_cached_nsl_kdd(str(TEST_FILE))
            eff_window = min(int(window_size), len(full_te))
            max_start = max(0, len(full_te) - eff_window)
            start_idx = st.slider("KDDTest+ Observation Window Start Offset", 0, max_start, 0, step=250) if max_start > 0 else 0
            ref_df = full_tr.sample(n=min(15000, len(full_tr)), random_state=42).reset_index(drop=True)
            obs_df = full_te.iloc[start_idx : start_idx + eff_window].reset_index(drop=True)
            batch_label = f"KDDTest+[{start_idx}:{start_idx + len(obs_df)}]"
        else:
            st.error("Missing NSL-KDD files in `dataset/original/`.")
    else:
        up_col1, up_col2 = st.columns(2)
        with up_col1:
            ref_up = st.file_uploader("Reference Batch (TXT/CSV)", type=["txt", "csv"], key="mon_ref")
        with up_col2:
            obs_up = st.file_uploader("Observation Batch (TXT/CSV)", type=["txt", "csv"], key="mon_obs")
        if ref_up and obs_up:
            p_r = OUTPUT_DIR / "reference.txt"
            p_o = OUTPUT_DIR / "new.txt"
            p_r.write_bytes(ref_up.getvalue())
            p_o.write_bytes(obs_up.getvalue())
            try:
                ref_df = load_nsl_kdd(p_r, require_label=False)
                obs_df = load_nsl_kdd(p_o, require_label=False)
                batch_label = obs_up.name
            except Exception as exc:
                st.error(f"Validation failed: {exc}")

    if ref_df is not None and obs_df is not None and st.button("Run Drift & Performance Analysis", type="primary"):
        bundle = load_saved_model(MODEL_DIR) if model_exists() else None
        base_metrics = read_json_if_exists(MODEL_DIR / "metrics.json")
        with st.spinner("Computing KS tests, categorical shifts, prediction confidence, and metrics..."):
            mon_res = monitor_traffic_batch(
                ref_df,
                obs_df,
                bundle=bundle,
                baseline_metrics=base_metrics,
                p_threshold=float(p_thresh),
                drift_ratio_threshold=float(drift_ratio_thresh),
                save_history=True,
                batch_name=batch_label,
            )
        st.session_state["latest_mon_result"] = mon_res
        st.session_state["latest_mon_ref"] = ref_df
        st.session_state["latest_mon_obs"] = obs_df

    if "latest_mon_result" in st.session_state:
        mon_res = st.session_state["latest_mon_result"]
        s = mon_res["summary"]
        ks_rep = mon_res["numeric_report"]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Overall Drift Status", s["overall_status"])
        k2.metric("Drifting Features", f"{s['drifting_features_count']} / {s['monitored_features_count']}")
        k3.metric("Drift Percentage", f"{s['drift_percentage']:.1f}%")
        k4.metric("Observation Volume", f"{s['observation_volume']:,}")

        if "prediction_summary" in s:
            ps = s["prediction_summary"]
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Predicted Attack %", f"{ps['attack_percentage']:.2f}%")
            p2.metric("Mean Confidence", f"{ps['mean_confidence']*100:.2f}%")
            p3.metric("Low-Confidence Rate", f"{ps['low_confidence_percentage']:.2f}%")
            p4.metric(
                "Observed Accuracy (if labelled)",
                f"{s['observed_accuracy']*100:.2f}%" if "observed_accuracy" in s else "Unlabelled",
            )

        st.markdown("#### Feature-Wise KS Drift Report")
        st.dataframe(ks_rep, use_container_width=True, hide_index=True)

        if not ks_rep.empty:
            feat_choice = st.selectbox("Inspect Feature Distribution Shift", ks_rep["feature"].tolist())
            r_vals = pd.to_numeric(st.session_state["latest_mon_ref"][feat_choice], errors="coerce").dropna()
            o_vals = pd.to_numeric(st.session_state["latest_mon_obs"][feat_choice], errors="coerce").dropna()
            if len(r_vals) > 0 and len(o_vals) > 0:
                fig, ax = plt.subplots(figsize=(8.5, 3.6), facecolor="#0f172a")
                ax.set_facecolor("#0f172a")
                ax.hist(r_vals, bins=30, alpha=0.55, density=True, color="#22d3ee", label="Reference")
                ax.hist(o_vals, bins=30, alpha=0.55, density=True, color="#f59e0b", label="Observation")
                ax.set_title(f"Distribution Shift: {feat_choice}", color="#f8fafc", fontsize=11, fontweight="bold")
                ax.tick_params(colors="#cbd5e1")
                for spine in ax.spines.values():
                    spine.set_color("#334155")
                ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#f8fafc")
                st.pyplot(fig)
                plt.close(fig)

        st.markdown("#### Categorical Distribution Comparison (TVD)")
        st.dataframe(mon_res["categorical_report"], use_container_width=True, hide_index=True)

    mon_hist = load_monitoring_history()
    if mon_hist:
        st.markdown("#### Monitoring History")
        hist_df = pd.DataFrame(mon_hist)
        cols = [
            c for c in [
                "timestamp", "batch_name", "observation_volume",
                "drifting_features_count", "drift_percentage", "overall_status",
                "observed_accuracy", "observed_f1_score",
            ]
            if c in hist_df.columns
        ]
        st.dataframe(hist_df[cols], use_container_width=True, hide_index=True)


# ============================================================
# PAGE 7: ADAPTIVE MODEL UPDATE
# ============================================================

elif page == "Adaptive Model Update":
    st.subheader("Closed-Loop Adaptive Model Retraining & Acceptance Gate")

    if not model_exists() or not TRAIN_FILE.exists():
        st.error("Initial trained model and `KDDTrain+.txt` are required before running adaptive updates.")
    else:
        st.warning(
            "Strict Ground-Truth Policy: Adaptive retraining ONLY accepts newly verified labelled records. "
            "Predictions alone are never used as training labels."
        )

        adap_mode = st.selectbox(
            "Target Model Mode to Update",
            available_modes if available_modes else [active_info.get("mode", "binary")],
        )
        cur_bundle = load_saved_model(MODEL_DIR, mode=adap_mode if adap_mode in available_modes else None)
        cur_info = cur_bundle["info"]
        cur_metrics = cur_bundle.get("metrics") or {}

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current Mode", (cur_info.get("mode") or "binary").upper())
        c2.metric("Model Version", cur_info.get("model_version") or "initial")
        c3.metric("Current Top-K", f"{cur_info.get('top_k', '-')}")
        c4.metric("Current F1", f"{cur_metrics.get('f1_score', 0.0)*100:.2f}%" if cur_metrics else "—")

        data_src = st.radio(
            "Adaptive Data Source",
            [
                "Upload Newly Verified Labelled Batch (TXT / CSV)",
                "Controlled Experiment (First 50% KDDTest+ as New Labelled Batch vs Second 50% Validation)",
            ],
            horizontal=True,
        )

        new_df = val_df = None
        if data_src.startswith("Upload"):
            u1, u2 = st.columns(2)
            with u1:
                new_up = st.file_uploader("New Verified Labelled Batch (42 or 43 cols)", type=["txt", "csv"], key="adap_new")
            with u2:
                val_up = st.file_uploader("Optional Separate Validation Batch", type=["txt", "csv"], key="adap_val")
            if new_up is not None:
                p_new = OUTPUT_DIR / "update_batch.txt"
                p_new.write_bytes(new_up.getvalue())
                try:
                    new_df = load_nsl_kdd(p_new, require_label=True)
                    st.success(f"Validated {len(new_df):,} newly labelled records.")
                except Exception as exc:
                    st.error(f"Validation failed: {exc}")
            if val_up is not None:
                p_val = OUTPUT_DIR / "validation_batch.txt"
                p_val.write_bytes(val_up.getvalue())
                try:
                    val_df = load_nsl_kdd(p_val, require_label=True)
                    st.success(f"Validated {len(val_df):,} separate validation records.")
                except Exception as exc:
                    st.error(f"Validation batch error: {exc}")
        else:
            if TEST_FILE.exists():
                full_te = load_cached_nsl_kdd(str(TEST_FILE))
                mid = len(full_te) // 2
                new_df = full_te.iloc[:mid].reset_index(drop=True)
                val_df = full_te.iloc[mid:].reset_index(drop=True)
                st.info(f"Controlled split ready: {len(new_df):,} new labelled records | {len(val_df):,} held-out validation records.")

        max_feat_bound = max(5, int(cur_info.get("total_processed_features", 122)))
        default_upd_k = min(max_feat_bound, max(5, int(cur_info.get("top_k", TOP_K_FEATURES))))

        col_u1, col_u2, col_u3 = st.columns(3)
        with col_u1:
            upd_topk = st.number_input("Updated Top-K Features", 5, max_feat_bound, default_upd_k)
        with col_u2:
            upd_epochs = st.number_input("Adaptive Retraining Epochs", 2, 60, 25)
        with col_u3:
            max_drop = st.number_input("Max Allowed Historical Regression", 0.005, 0.100, float(MAX_PERFORMANCE_DROP), format="%.3f")

        if new_df is not None and st.button("Execute Adaptive Retraining & Acceptance Check", type="primary"):
            orig_train = load_cached_nsl_kdd(str(TRAIN_FILE))
            with st.spinner("Running drift diagnostics, RF re-selection, LSTM retraining, and acceptance evaluation..."):
                upd_res = adaptive_retrain(
                    new_labelled_df=new_df,
                    reference_train_df=orig_train,
                    validation_df=val_df,
                    model_dir=MODEL_DIR,
                    mode=adap_mode,
                    top_k=int(upd_topk),
                    epochs=int(upd_epochs),
                    max_performance_drop=float(max_drop),
                )
            st.session_state["last_adaptive_result"] = upd_res

        if "last_adaptive_result" in st.session_state:
            upd = st.session_state["last_adaptive_result"]
            if upd["accepted"]:
                st.success(f"Status: **{upd['status']}** — Updated model met all validation & regression criteria and is now active.")
            else:
                st.warning(f"Status: **{upd['status']}** — Previous model was preserved. Reasons: {'; '.join(upd['rejection_reasons'])}")

            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Update Duration", f"{upd['update_seconds']:.2f}s")
            a2.metric("New Val Acc (Before → After)", f"{upd['before_metrics']['accuracy']*100:.2f}% → {upd['metrics']['accuracy']*100:.2f}%")
            a3.metric("New Val Macro F1 (Before → After)", f"{upd['before_metrics']['macro_f1']*100:.2f}% → {upd['metrics']['macro_f1']*100:.2f}%")
            a4.metric("Hist Val Macro F1 Delta", f"{(upd['after_hist_metrics']['macro_f1'] - upd['before_hist_metrics']['macro_f1'])*100:+.2f}%")

            st.markdown("#### Before vs After Adaptive Retraining Comparison")
            st.dataframe(upd["comparison_table"], use_container_width=True, hide_index=True)

            comp_plot_path = PLOTS_DIR / f"initial_vs_updated_comparison_{upd['summary']['mode']}.png"
            if comp_plot_path.exists():
                st.image(str(comp_plot_path), use_container_width=True)

            st.markdown("#### Selected Features Before vs After")
            f1, f2, f3 = st.columns(3)
            f1.write(f"**Retained ({len(upd['selected_features']) - len(upd['added_features'])}):**")
            f1.json([f for f in upd["selected_features"] if f not in upd["added_features"]])
            f2.write(f"**Added ({len(upd['added_features'])}):**")
            f2.json(upd["added_features"])
            f3.write(f"**Removed ({len(upd['removed_features'])}):**")
            f3.json(upd["removed_features"])


# ============================================================
# PAGE 8: MODEL EVALUATION
# ============================================================

elif page == "Model Evaluation":
    st.subheader("Comprehensive Model Evaluation & Baseline Comparisons")

    eval_mode = st.selectbox(
        "Select Evaluated Model Mode",
        available_modes if available_modes else ["binary"],
    )
    metrics_path = MODEL_DIR / f"metrics_{eval_mode}.json"
    if not metrics_path.exists():
        metrics_path = MODEL_DIR / "metrics.json"

    m = read_json_if_exists(metrics_path)
    if m is None:
        st.info("Train a model first to view evaluation metrics and plots.")
    else:
        class_names = m.get("class_names", get_class_names(eval_mode))
        eval_scope = m.get("evaluated_on", "KDDTest+")
        st.caption(f"Evaluation Scope: `{eval_scope}` | Mode: `{eval_mode.upper()}`")

        r1c1, r1c2, r1c3, r1c4, r1c5 = st.columns(5)
        r1c1.metric("Accuracy", f"{m['accuracy']*100:.2f}%")
        r1c2.metric("Precision", f"{m['precision']*100:.2f}%")
        r1c3.metric("Recall", f"{m['recall']*100:.2f}%")
        r1c4.metric("F1-Score", f"{m['f1_score']*100:.2f}%")
        r1c5.metric("False Alarm Rate", f"{m['false_alarm_rate']*100:.2f}%")

        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(5)
        r2c1.metric("Macro F1", f"{m.get('macro_f1', m['f1_score'])*100:.2f}%")
        r2c2.metric("Weighted F1", f"{m.get('weighted_f1', m['f1_score'])*100:.2f}%")
        r2c3.metric("ROC-AUC", f"{m['roc_auc']:.4f}" if m.get("roc_auc") is not None else "N/A")
        r2c4.metric("Training Time", f"{m.get('training_seconds', 0.0):.2f}s" if m.get("training_seconds") else "—")
        r2c5.metric("Prediction Time", f"{m.get('prediction_seconds', 0.0):.3f}s" if m.get("prediction_seconds") else "—")

        if m.get("update_seconds") is not None:
            st.metric("Last Adaptive Update Duration", f"{m['update_seconds']:.2f}s")

        t_cm, t_pc, t_roc, t_cmp = st.tabs([
            "Confusion Matrix & Report",
            "Per-Class Performance",
            "ROC Curves",
            "RF Baseline & Initial vs Updated",
        ])

        with t_cm:
            fig_cm = plot_confusion_matrix(m["confusion_matrix"], class_names, title=f"Confusion Matrix ({eval_mode.title()})")
            st.pyplot(fig_cm)
            plt.close(fig_cm)

            st.markdown("#### Detailed Classification Report")
            rep_df = pd.DataFrame(m["classification_report"]).transpose()
            st.dataframe(rep_df, use_container_width=True)

        with t_pc:
            if "per_class" in m and m["per_class"]:
                pc_df = pd.DataFrame.from_dict(m["per_class"], orient="index")
                st.dataframe(pc_df, use_container_width=True)
                fig_pc = plot_per_class_metrics(m, title=f"Per-Class Metrics ({eval_mode.title()})")
                st.pyplot(fig_pc)
                plt.close(fig_pc)

        with t_roc:
            roc_img = PLOTS_DIR / f"roc_curves_{eval_mode}.png"
            if roc_img.exists():
                st.image(str(roc_img), use_container_width=True)
            else:
                st.info("Run training on this mode to generate ROC curves.")

        with t_cmp:
            rf_vs_lstm_csv = EVALUATION_DIR / f"rf_vs_lstm_comparison_{eval_mode}.csv"
            if rf_vs_lstm_csv.exists():
                st.markdown("#### Random Forest Baseline vs Hybrid RF-LSTM (KDDTest+)")
                df_cmp = pd.read_csv(rf_vs_lstm_csv)
                st.dataframe(df_cmp, use_container_width=True, hide_index=True)
                cmp_img = PLOTS_DIR / f"rf_vs_lstm_comparison_{eval_mode}.png"
                if cmp_img.exists():
                    st.image(str(cmp_img), use_container_width=True)

            init_vs_upd_csv = EVALUATION_DIR / f"initial_vs_updated_comparison_{eval_mode}.csv"
            if init_vs_upd_csv.exists():
                st.markdown("#### Initial vs Adaptively Updated Model")
                st.dataframe(pd.read_csv(init_vs_upd_csv), use_container_width=True, hide_index=True)
                upd_img = PLOTS_DIR / f"initial_vs_updated_comparison_{eval_mode}.png"
                if upd_img.exists():
                    st.image(str(upd_img), use_container_width=True)


# ============================================================
# PAGE 9: PROJECT ARCHITECTURE
# ============================================================

elif page == "Project Architecture":
    st.subheader("System Architecture & Operational Flowcharts")

    st.caption(
        "These interactive diagrams reflect the exact implemented modules inside `src/` "
        "(M1 Data Loader → M2 Preprocessing → M3 RF Feature Selection → M4 LSTM Classifier → "
        "M5 Intrusion Detection → M6 Monitoring & KS Drift → M7 Adaptive Retraining Gate)."
    )

    tab_arch, tab_train, tab_pred, tab_adap = st.tabs([
        "End-to-End Architecture",
        "Training Pipeline",
        "Prediction Pipeline",
        "Adaptive Update Loop",
    ])

    with tab_arch:
        render_mermaid("""
flowchart TD
    A["NSL-KDD Dataset Acquisition<br/>src/data_loader.py"] --> B["Data Validation & Schema Check<br/>41/42/43 Cols + Multiclass Mapping"]
    B --> C["Train/Val Split Before Fitting<br/>85% Fit / 15% Val | Untouched KDDTest+"]
    C --> D["Preprocessing<br/>src/preprocessing.py<br/>OneHotEncoder + MinMaxScaler"]
    D --> E["Random Forest Training & MDI Scoring<br/>src/feature_selection.py"]
    E --> F["Top-K Feature Selection<br/>Selected vs Rejected Mask"]
    F --> G["LSTM Sequence Preparation<br/>src/lstm_model.py<br/>3D Tensors with Causal Left Padding"]
    G --> H["LSTM Classifier Training<br/>EarlyStopping + ReduceLROnPlateau + Checkpoint"]
    H --> I["Model Evaluation<br/>src/evaluation.py<br/>Accuracy, F1, Macro F1, FAR, ROC-AUC"]
    H --> J["Intrusion Prediction<br/>src/detection.py<br/>1-to-1 Aligned Predictions"]
    J --> K["Traffic & Performance Monitoring<br/>src/monitoring.py<br/>KS Tests + Confidence + Labelled Perf"]
    K --> L{"Significant Drift?"}
    L -- NO --> J
    L -- YES --> M["Request Verified Labelled Data<br/>Never Use Unlabelled Predictions"]
    M --> N["Preprocess New + Stratified Replay<br/>src/adaptive_update.py"]
    N --> O["Update RF & Recalculate Feature Ranks"]
    O --> P["Retrain LSTM & Evaluate Candidate"]
    P --> Q{"Passes Acceptance<br/>& Regression Criteria?"}
    Q -- YES --> R["Deploy Updated Model<br/>Backup Previous Artifacts"]
    Q -- NO --> S["Reject Candidate<br/>Preserve Previous Model"]
    R --> J
    S --> J
        """, height=760)

    with tab_train:
        render_mermaid("""
flowchart LR
    T1["KDDTrain+.txt<br/>125,973 rows"] --> T2["Stratified Split<br/>Fit 85% / Val 15%"]
    T2 --> T3["Fit ColumnTransformer on Fit Only<br/>Median Impute + MinMax + OHE"]
    T3 --> T4["Train Random Forest<br/>Gini Importance Ranking"]
    T4 --> T5["Select Top-K Features<br/>Save Selected & Rejected CSVs"]
    T5 --> T6["Reshape 3D Windows<br/>batch, seq_len, top_k"]
    T6 --> T7["Train LSTM<br/>Smoothed Class Weights + Adam"]
    T7 --> T8["Evaluate on Untouched KDDTest+<br/>22,544 Aligned Predictions"]
    T8 --> T9["Save Artifacts & Plots<br/>models/ & outputs/"]
        """, height=340)

    with tab_pred:
        render_mermaid("""
flowchart LR
    P1["Upload TXT/CSV<br/>41, 42, or 43 Cols"] --> P2["load_nsl_kdd<br/>Schema & Numeric Check"]
    P2 --> P3["transform_frame<br/>Saved MinMax + OHE"]
    P3 --> P4["select_columns<br/>Exact Saved Top-K Order"]
    P4 --> P5["make_windows<br/>pad_initial=True → N Windows"]
    P5 --> P6["predict_lstm<br/>Softmax Probabilities"]
    P6 --> P7["1-to-1 Aligned DataFrame<br/>predicted_class + confidence + CSV"]
        """, height=320)

    with tab_adap:
        render_mermaid("""
flowchart TD
    U1["Drift Alert from KS Monitor"] --> U2["Ingest Analyst-Verified Labelled Batch"]
    U2 --> U3["Validate Ground-Truth Labels"]
    U3 --> U4["Evaluate Active Model BEFORE Update<br/>Historical Val + New Val"]
    U4 --> U5["Combine Stratified Replay + New Train Slice"]
    U5 --> U6["Refit Preprocessor + RF Importance + Top-K"]
    U6 --> U7["Retrain LSTM with Combined Validation"]
    U7 --> U8["Evaluate Candidate AFTER Update"]
    U8 --> U9{"Hist Regression ≤ 2%<br/>AND New/Combined Improved?"}
    U9 -- YES --> U10["Backup Previous & Deploy Updated Model"]
    U9 -- NO --> U11["Keep Previous Model Intact"]
        """, height=520)