import os

# Folders
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

PATH_FILE = os.path.join(DATA_DIR, "dataset_path.txt")
SPLIT_FILE = os.path.join(DATA_DIR, "split.csv")

SAMPLE_SIZE = 2000      # 2000 images sample
TEST_SIZE = 0.2         # 80:20 split → 1600 train, 400 test
RANDOM_STATE = 42

RF_IMG_SIZE = 64        # Random Forest  64x64
CNN_IMG_SIZE = 224      # MobileNetV2 ke  224x224

EPOCHS = 10
BATCH_SIZE = 32
# Advanced experiment settings
ADV_SAMPLE_SIZE = 6000          # bigger sample -> more malignant cases
ADV_SPLIT_FILE = os.path.join(DATA_DIR, "split_advanced.csv")