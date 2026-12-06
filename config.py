"""Global configuration for the Fashion-MNIST vision benchmark project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
METRIC_DIR = OUTPUT_DIR / "metrics"
MODEL_DIR = OUTPUT_DIR / "models"

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]
NUM_CLASSES = len(CLASS_NAMES)
IMAGE_SHAPE = (28, 28, 1)

SEED = 42
VALIDATION_RATIO = 0.1
BATCH_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 1e-3

MODEL_PATH = MODEL_DIR / "cnn_fashion_mnist.keras"
HISTORY_PATH = METRIC_DIR / "cnn_history.json"
METRICS_PATH = METRIC_DIR / "metrics.json"
CNN_PRED_PATH = METRIC_DIR / "cnn_predictions.npz"
BASELINE_PRED_PATH = METRIC_DIR / "baseline_predictions.npz"


def ensure_dirs() -> None:
    """Create every output directory used by the pipeline."""
    for path in (DATA_DIR, OUTPUT_DIR, FIG_DIR, METRIC_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)