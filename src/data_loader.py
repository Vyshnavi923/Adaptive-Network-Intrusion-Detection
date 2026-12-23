from pathlib import Path
import numpy as np
import pandas as pd


# ============================================================
# NSL-KDD FEATURE DEFINITIONS
# ============================================================

FEATURES = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

COLUMNS_41 = FEATURES
COLUMNS_42 = FEATURES + ["label"]
COLUMNS = FEATURES + ["label", "difficulty"]

CATEGORICAL_FEATURES = [
    "protocol_type",
    "service",
    "flag",
]

NUMERIC_FEATURES = [
    feature for feature in FEATURES if feature not in CATEGORICAL_FEATURES
]

# ============================================================
# MULTICLASS ATTACK CATEGORY MAPPING (Tavallaee et al., 2009)
# ============================================================

MULTICLASS_CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
BINARY_CLASSES = ["Normal", "Attack"]

MULTICLASS_TO_ID = {name: idx for idx, name in enumerate(MULTICLASS_CLASSES)}
ID_TO_MULTICLASS = {idx: name for idx, name in enumerate(MULTICLASS_CLASSES)}

ATTACK_CATEGORY_MAP = {
    # Normal
    "normal": "Normal",
    # DoS (Denial of Service)
    "apache2": "DoS",
    "back": "DoS",
    "land": "DoS",
    "mailbomb": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "processtable": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "udpstorm": "DoS",
    "worm": "DoS",
    # Probe (Surveillance and Probing)
    "ipsweep": "Probe",
    "mscan": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "saint": "Probe",
    "satan": "Probe",
    # R2L (Remote to Local)
    "ftp_write": "R2L",
    "guess_passwd": "R2L",
    "httptunnel": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "named": "R2L",
    "phf": "R2L",
    "sendmail": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    # U2R (User to Root)
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "ps": "U2R",
    "rootkit": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
}

_LABEL_HEADER_ALIASES = {"label", "class", "attack", "attack_type", "attack_cat", "target"}
_DIFFICULTY_HEADER_ALIASES = {"difficulty", "difficulty_level", "level", "score"}


# ============================================================
# HEADER NORMALIZATION
# ============================================================

def normalize_column_name(value):
    return str(value).strip().lower()


def _detect_and_strip_header(df):
    """Strip a matching NSL-KDD header row for 41, 42, or 43 columns if present."""
    col_count = df.shape[1]
    if col_count not in {41, 42, 43} or df.empty:
        return df

    first_row = [normalize_column_name(v) for v in df.iloc[0].tolist()]
    expected_41 = [normalize_column_name(v) for v in COLUMNS_41]

    if first_row[:41] != expected_41:
        return df

    if col_count == 41:
        return df.iloc[1:].reset_index(drop=True)
    if col_count == 42 and first_row[41] in _LABEL_HEADER_ALIASES:
        return df.iloc[1:].reset_index(drop=True)
    if (
        col_count == 43
        and first_row[41] in _LABEL_HEADER_ALIASES
        and first_row[42] in _DIFFICULTY_HEADER_ALIASES
    ):
        return df.iloc[1:].reset_index(drop=True)

    return df


# ============================================================
# DATASET LOADER
# ============================================================

def load_nsl_kdd(path, require_label=True):
    """
    Load NSL-KDD TXT or CSV files.

    Supported formats:
        1. Headerless/headered NSL-KDD TXT / CSV (43 cols: 41 features + label + difficulty).
        2. Headerless/headered NSL-KDD CSV (42 cols: 41 features + label).
        3. Headerless/headered inference CSV/TXT (41 features only) when require_label=False.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")

    if path.stat().st_size == 0:
        raise ValueError("Dataset file is empty.")

    try:
        df = pd.read_csv(
            path,
            sep=",",
            header=None,
            dtype=str,
            encoding="utf-8-sig",
            keep_default_na=False,
            skipinitialspace=True,
            on_bad_lines="error",
            engine="c",
        )
    except Exception as exc:
        raise ValueError(f"Unable to parse dataset: {exc}") from exc

    if df.empty:
        raise ValueError("No records found.")

    df = _detect_and_strip_header(df)

    col_count = df.shape[1]
    allowed_counts = {42, 43} if require_label else {41, 42, 43}

    if col_count not in allowed_counts:
        expected_msg = (
            "42 or 43 columns (41 features + label [+ optional difficulty])"
            if require_label
            else "41, 42, or 43 columns (41 features [+ optional label, difficulty])"
        )
        raise ValueError(
            "Invalid NSL-KDD dataset structure.\n"
            f"Expected {expected_msg}, received {col_count}."
        )

    if df.empty:
        raise ValueError("Dataset contains a header but no records.")

    if col_count == 43:
        assigned_cols = COLUMNS
    elif col_count == 42:
        assigned_cols = COLUMNS_42
    else:
        assigned_cols = COLUMNS_41

    df.columns = assigned_cols

    empty_rows = (df == "").any(axis=1)
    if empty_rows.any():
        bad_indices = (df.index[empty_rows] + 1).tolist()[:10]
        raise ValueError(f"Empty fields detected in records: {bad_indices}")

    numeric_cols_to_check = list(NUMERIC_FEATURES)
    if "difficulty" in df.columns:
        numeric_cols_to_check.append("difficulty")

    for column in numeric_cols_to_check:
        converted = pd.to_numeric(df[column], errors="coerce")
        arr = converted.to_numpy(dtype=np.float64)
        invalid = np.isnan(arr)
        if invalid.any():
            bad_indices = (df.index[invalid] + 1).tolist()[:10]
            raise ValueError(
                f"Invalid numeric values in '{column}'. Records: {bad_indices}"
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Infinite values found in '{column}'.")
        df[column] = converted

    for column in CATEGORICAL_FEATURES:
        df[column] = df[column].astype(str).str.strip().str.lower()
        if df[column].eq("").any():
            bad_indices = (df.index[df[column].eq("")] + 1).tolist()[:10]
            raise ValueError(f"Empty categorical fields in '{column}'. Records: {bad_indices}")

    if "label" in df.columns:
        df["label"] = (
            df["label"]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.rstrip(".")
        )
        if df["label"].isin(["", "nan", "none", "<na>"]).any():
            raise ValueError("Missing or invalid labels found.")

    if "difficulty" in df.columns and (df["difficulty"] < 0).any():
        raise ValueError("Negative difficulty values detected.")

    return df.reset_index(drop=True)


# ============================================================
# LABEL CONVERSION (BINARY AND MULTICLASS)
# ============================================================

def _normalize_labels(labels):
    normalized = (
        pd.Series(labels)
        .astype(str)
        .str.strip()
        .str.lower()
        .str.rstrip(".")
    )
    if normalized.isin(["", "nan", "none", "<na>"]).any():
        raise ValueError("Empty or missing labels cannot be converted.")
    return normalized


def binary_labels(labels):
    """Convert NSL-KDD labels into binary classes: Normal = 0, Attack = 1."""
    normalized = _normalize_labels(labels)
    return (normalized != "normal").astype("int32")


def attack_category_labels(labels, allow_unknown=False):
    """
    Map raw NSL-KDD attack labels to the 5 standard categories:
    Normal, DoS, Probe, R2L, U2R.
    """
    normalized = _normalize_labels(labels)
    mapped = normalized.map(ATTACK_CATEGORY_MAP)
    if mapped.isna().any():
        unknown = sorted(normalized[mapped.isna()].unique().tolist())
        if allow_unknown:
            mapped = mapped.fillna("Unknown")
        else:
            raise ValueError(
                f"Unrecognized NSL-KDD attack labels for multiclass mapping: {unknown}"
            )
    return mapped


def multiclass_labels(labels):
    """
    Convert NSL-KDD labels into integer class IDs:
    Normal=0, DoS=1, Probe=2, R2L=3, U2R=4.
    """
    categories = attack_category_labels(labels, allow_unknown=False)
    return categories.map(MULTICLASS_TO_ID).astype("int32")


def encode_targets(labels, mode="binary"):
    """Encode NSL-KDD labels according to classification mode ('binary' or 'multiclass')."""
    if mode == "binary":
        return binary_labels(labels)
    if mode == "multiclass":
        return multiclass_labels(labels)
    raise ValueError(f"Unsupported classification mode: {mode}. Expected 'binary' or 'multiclass'.")


def get_class_names(mode="binary"):
    if mode == "binary":
        return list(BINARY_CLASSES)
    if mode == "multiclass":
        return list(MULTICLASS_CLASSES)
    raise ValueError(f"Unsupported classification mode: {mode}.")


# ============================================================
# DATASET SUMMARY & QUALITY REPORT
# ============================================================

def dataset_summary(df):
    has_label = "label" in df.columns
    summary = {
        "records": int(len(df)),
        "features": int(len(FEATURES)),
        "columns": int(len(df.columns)),
        "has_label": bool(has_label),
        "has_difficulty": bool("difficulty" in df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "feature_duplicate_rows": (
            int(df.duplicated(subset=FEATURES).sum())
            if all(c in df.columns for c in FEATURES)
            else 0
        ),
    }
    if has_label:
        binary = binary_labels(df["label"])
        categories = attack_category_labels(df["label"], allow_unknown=True)
        summary.update({
            "normal_records": int((binary == 0).sum()),
            "attack_records": int((binary == 1).sum()),
            "attack_percentage": float((binary == 1).mean() * 100.0),
            "unique_labels": int(df["label"].nunique()),
            "category_counts": {k: int(v) for k, v in categories.value_counts().to_dict().items()},
            "top_labels": {k: int(v) for k, v in df["label"].value_counts().head(15).to_dict().items()},
        })
    return summary


def dataset_quality_report(df):
    """Detailed data quality diagnostics for Dataset Explorer and reporting artifacts."""
    report = dataset_summary(df)
    missing_per_col = {col: int(count) for col, count in df.isna().sum().items() if count > 0}
    report["missing_columns"] = missing_per_col
    report["numeric_feature_count"] = len(NUMERIC_FEATURES)
    report["categorical_feature_count"] = len(CATEGORICAL_FEATURES)
    report["categorical_cardinalities"] = {
        col: int(df[col].nunique()) for col in CATEGORICAL_FEATURES if col in df.columns
    }
    if "difficulty" in df.columns:
        report["difficulty_min"] = float(df["difficulty"].min())
        report["difficulty_max"] = float(df["difficulty"].max())
        report["difficulty_mean"] = float(df["difficulty"].mean())
    return report