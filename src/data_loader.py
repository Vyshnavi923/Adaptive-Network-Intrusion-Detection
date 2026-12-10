import pandas as pd

FEATURES = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate"
]
COLUMNS = FEATURES + ["label", "difficulty"]

def load_nsl_kdd(path):
    """Load a standard headerless NSL-KDD TXT file (41 features + label + difficulty)."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    if df.shape[1] != 43:
        raise ValueError(f"Expected 43 columns; found {df.shape[1]}. Check that this is the raw NSL-KDD TXT file.")
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values. Inspect the source file before training.")
    df["label"] = df["label"].astype(str).str.strip().str.lower().str.rstrip(".")
    return df

def binary_labels(labels):
    """Normal=0; every known attack label=1."""
    return (labels.astype(str).str.strip().str.lower().str.rstrip(".") != "normal").astype("int32")
