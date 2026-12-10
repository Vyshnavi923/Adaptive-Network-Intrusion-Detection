from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "dataset" / "original"
TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"
TEST_FILE = DATA_DIR / "KDDTest+.txt"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

RANDOM_STATE = 42
TOP_K_FEATURES = 20
SEQUENCE_LENGTH = 5
LSTM_UNITS = 64
DROPOUT = 0.30
EPOCHS = 10
BATCH_SIZE = 128
KS_P_VALUE_THRESHOLD = 0.05
