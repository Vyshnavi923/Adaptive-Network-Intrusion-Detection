import json, time
from pathlib import Path
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from config import TRAIN_FILE, TEST_FILE, MODEL_DIR, OUTPUT_DIR, TOP_K_FEATURES, SEQUENCE_LENGTH, EPOCHS, KS_P_VALUE_THRESHOLD
from src.data_loader import load_nsl_kdd
from src.pipeline import train_initial, load_saved_model
from src.monitoring import compare_numeric_distributions
from src.detection import predict_frame
from src.evaluation import calculate_metrics
from src.data_loader import binary_labels
from src.lstm_model import make_windows

st.set_page_config(page_title="Adaptive NIDS", page_icon="🛡️", layout="wide")
st.title("🛡️ Adaptive Network Intrusion Detection System")
st.caption("NSL-KDD | Random Forest feature selection + LSTM classification | Offline adaptive experiment")

page = st.sidebar.radio("Navigation", [
    "Dashboard", "Dataset", "Model Training", "Intrusion Detection",
    "Drift Monitoring", "Adaptive Update", "Evaluation"
])

def model_exists():
    return (MODEL_DIR / "lstm_model.keras").exists()

if page == "Dashboard":
    st.subheader("System overview")
    a, b, c = st.columns(3)
    a.metric("Dataset", "NSL-KDD")
    b.metric("Input attributes", "41")
    c.metric("Model status", "Trained" if model_exists() else "Not trained")
    st.info("This prototype analyses historical NSL-KDD records. It does not capture live network packets.")
    st.markdown("**Workflow:** Data acquisition → preprocessing → RF feature selection → LSTM classification → detection → monitoring → adaptive update.")

elif page == "Dataset":
    st.subheader("Dataset validation")
    st.write("Expected files:")
    st.code(f"{TRAIN_FILE}\n{TEST_FILE}")
    if TRAIN_FILE.exists():
        train = load_nsl_kdd(TRAIN_FILE)
        st.success(f"Training file loaded: {train.shape[0]:,} rows × {train.shape[1]} columns")
        st.dataframe(train.head(10), use_container_width=True)
        st.write("Training labels")
        st.bar_chart(train["label"].value_counts().head(15))
    else:
        st.warning("Place KDDTrain+.txt in dataset/original/.")
    if TEST_FILE.exists():
        test = load_nsl_kdd(TEST_FILE)
        st.success(f"Test file loaded: {test.shape[0]:,} rows × {test.shape[1]} columns")
    else:
        st.warning("Place KDDTest+.txt in dataset/original/.")

elif page == "Model Training":
    st.subheader("Train hybrid RF–LSTM model")
    top_k = st.number_input("Top features selected by Random Forest", 5, 100, TOP_K_FEATURES)
    seq = st.number_input("LSTM row-window length", 2, 20, SEQUENCE_LENGTH)
    epochs = st.number_input("Training epochs", 1, 100, EPOCHS)
    st.warning("LSTM windows follow file row order. NSL-KDD does not establish that this is chronological traffic.")
    if st.button("Train model", type="primary"):
        if not TRAIN_FILE.exists() or not TEST_FILE.exists():
            st.error("Dataset files are missing. Check dataset/original/.")
        else:
            with st.spinner("Training Random Forest and LSTM. This may take a few minutes..."):
                result = train_initial(TRAIN_FILE, TEST_FILE, MODEL_DIR, int(top_k), int(seq), int(epochs))
            st.success(f"Training and test evaluation completed in {result['training_seconds']:.1f} seconds.")
            st.json({k: v for k, v in result["metrics"].items() if k != "classification_report"})
            st.dataframe(result["importance"].head(20).rename("importance"), use_container_width=True)
            st.write("Selected features:", result["selected_features"])

elif page == "Intrusion Detection":
    st.subheader("Classify a new NSL-KDD-format batch")
    uploaded = st.file_uploader("Upload headerless NSL-KDD TXT/CSV (43 columns)", type=["txt", "csv"])
    if uploaded:
        temp = OUTPUT_DIR / "uploaded_batch.txt"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        temp.write_bytes(uploaded.getvalue())
        try:
            frame = load_nsl_kdd(temp)
            st.write(f"Loaded {len(frame):,} records.")
            if st.button("Run intrusion detection"):
                if not model_exists():
                    st.error("Train the model first.")
                else:
                    bundle = load_saved_model(MODEL_DIR)
                    info = bundle["info"]
                    results = predict_frame(frame, bundle["preprocessor"], bundle["feature_names"],
                        bundle["selected_features"], bundle["lstm_model"], info["sequence_length"])
                    st.dataframe(results[["predicted_class", "attack_probability"]].head(100), use_container_width=True)
                    st.bar_chart(results["predicted_class"].value_counts())
                    results.to_csv(OUTPUT_DIR / "predictions" / "predictions.csv", index=False)
                    st.success("Predictions saved to outputs/predictions/predictions.csv")
        except Exception as e:
            st.error(f"Could not read or process this file: {e}")

elif page == "Drift Monitoring":
    st.subheader("Traffic distribution monitoring")
    ref_file = st.file_uploader("Reference batch (NSL-KDD format)", type=["txt", "csv"], key="ref")
    new_file = st.file_uploader("New batch (NSL-KDD format)", type=["txt", "csv"], key="new")
    threshold = st.number_input("KS p-value threshold", 0.001, 0.20, KS_P_VALUE_THRESHOLD, format="%.3f")
    if ref_file and new_file and st.button("Compare distributions"):
        ref_path, new_path = OUTPUT_DIR / "reference.txt", OUTPUT_DIR / "new.txt"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ref_path.write_bytes(ref_file.getvalue())
        new_path.write_bytes(new_file.getvalue())
        ref, new = load_nsl_kdd(ref_path), load_nsl_kdd(new_path)
        report, drift = compare_numeric_distributions(ref, new, threshold)
        st.dataframe(report, use_container_width=True)
        st.warning("Potential feature-distribution change detected. This is not proof of an attack." if drift else "No feature met the selected significance threshold.")
        st.caption("Exploratory KS tests are performed feature by feature; consider multiple-testing correction and effect-size thresholds before final reporting.")

elif page == "Adaptive Update":
    st.subheader("Offline adaptive model update")
    st.warning("Only use newly verified labelled records for supervised retraining. Do not use the final test set as update data.")
    new_file = st.file_uploader("New verified labelled NSL-KDD batch", type=["txt", "csv"], key="update")
    validation_file = st.file_uploader("Separate labelled validation batch", type=["txt", "csv"], key="valid")
    if new_file and validation_file and st.button("Run adaptive update", type="primary"):
        if not model_exists() or not TRAIN_FILE.exists():
            st.error("Train the initial model and ensure the original training file exists.")
        else:
            from src.adaptive_update import adaptive_retrain
            from config import MODEL_DIR
            p1, p2 = OUTPUT_DIR / "update_batch.txt", OUTPUT_DIR / "validation_batch.txt"
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            p1.write_bytes(new_file.getvalue()); p2.write_bytes(validation_file.getvalue())
            new_df, val_df = load_nsl_kdd(p1), load_nsl_kdd(p2)
            original_train = load_nsl_kdd(TRAIN_FILE)
            with st.spinner("Retraining and evaluating updated model..."):
                updated = adaptive_retrain(new_df, original_train, val_df,
                    top_k=TOP_K_FEATURES, sequence_length=SEQUENCE_LENGTH, epochs=EPOCHS)
            st.json({k:v for k,v in updated["metrics"].items() if k != "classification_report"})
            st.info("This run evaluates an updated candidate. Review its performance on old and changed patterns before replacing the active model.")
            st.warning("This starter implementation does not automatically replace the active model; acceptance criteria and old-pattern regression checks must be completed before deployment.")

elif page == "Evaluation":
    st.subheader("Model evaluation")
    metrics_path = MODEL_DIR / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%")
        c2.metric("Precision", f"{metrics['precision']*100:.2f}%")
        c3.metric("Recall", f"{metrics['recall']*100:.2f}%")
        c4.metric("F1-score", f"{metrics['f1_score']*100:.2f}%")
        st.metric("False Alarm Rate", f"{metrics['false_alarm_rate']*100:.2f}%")
        cm = metrics["confusion_matrix"]
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Normal","Attack"], yticklabels=["Normal","Attack"], ax=ax)
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
        st.pyplot(fig)
        st.json(metrics["classification_report"])
    else:
        st.info("Train the model to generate evaluation metrics.")
