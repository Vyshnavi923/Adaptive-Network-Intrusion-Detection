from pathlib import Path

# ============================================================
# PROJECT DIRECTORIES
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "dataset" / "original"
PROCESSED_DATA_DIR = ROOT / "dataset" / "processed"

TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"
TEST_FILE = DATA_DIR / "KDDTest+.txt"

MODEL_DIR = ROOT / "models"
PREPROCESSING_MODEL_DIR = MODEL_DIR / "preprocessing"
RF_MODEL_DIR = MODEL_DIR / "random_forest"
LSTM_MODEL_DIR = MODEL_DIR / "lstm"
BACKUP_MODEL_DIR = MODEL_DIR / "previous_backup"

OUTPUT_DIR = ROOT / "outputs"
EVALUATION_DIR = OUTPUT_DIR / "evaluation"
PREDICTION_DIR = OUTPUT_DIR / "predictions"
MONITORING_DIR = OUTPUT_DIR / "monitoring"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "reports"
ADAPTIVE_DIR = OUTPUT_DIR / "adaptive"

# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_STATE = 42

# ============================================================
# DATASET CONFIGURATION
# ============================================================

EXPECTED_FEATURE_COUNT = 41
EXPECTED_COLUMN_COUNT = 43

TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

MULTICLASS_CLASSES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
BINARY_CLASSES = ["Normal", "Attack"]

# ============================================================
# RANDOM FOREST CONFIGURATION
# ============================================================

RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 20
RF_MIN_SAMPLES_SPLIT = 2
RF_MIN_SAMPLES_LEAF = 1
RF_CLASS_WEIGHT = "balanced_subsample"

TOP_K_FEATURES = 20
TOP_K_CANDIDATES = [10, 15, 20, 25, 30, 41, 60]

# ============================================================
# LSTM CONFIGURATION
# ============================================================

SEQUENCE_LENGTH = 5

LSTM_UNITS = 64
LSTM_DENSE_UNITS = 32

DROPOUT = 0.3

EPOCHS = 30
BATCH_SIZE = 128

LEARNING_RATE = 0.001

EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3

CLASS_WEIGHT_SMOOTH_POWER = 0.5
CLASS_WEIGHT_MAX = 25.0

# ============================================================
# CLASSIFICATION
# ============================================================

DEFAULT_THRESHOLD = 0.5
DEFAULT_CLASSIFICATION_MODE = "binary"

# ============================================================
# DRIFT MONITORING
# ============================================================

KS_P_VALUE_THRESHOLD = 0.05
DRIFT_FEATURE_RATIO_THRESHOLD = 0.25
LOW_CONFIDENCE_THRESHOLD = 0.70

# ============================================================
# ADAPTIVE LEARNING
# ============================================================

MIN_ADAPTIVE_SAMPLES = 20
RECOMMENDED_ADAPTIVE_SAMPLES = 200
ADAPTIVE_VALIDATION_SIZE = 0.2
ADAPTIVE_REPLAY_MAX_SAMPLES = 35000
MAX_PERFORMANCE_DROP = 0.02

# ============================================================
# OUTPUT DIRECTORIES
# ============================================================

for directory in [
    DATA_DIR,
    PROCESSED_DATA_DIR,
    MODEL_DIR,
    PREPROCESSING_MODEL_DIR,
    RF_MODEL_DIR,
    LSTM_MODEL_DIR,
    BACKUP_MODEL_DIR,
    OUTPUT_DIR,
    EVALUATION_DIR,
    PREDICTION_DIR,
    MONITORING_DIR,
    PLOTS_DIR,
    REPORT_DIR,
    ADAPTIVE_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)