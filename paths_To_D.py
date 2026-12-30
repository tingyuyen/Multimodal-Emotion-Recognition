# paths.py
# -------------------------------------------------
# 固定在D巢建資料，不然到時用EXE執行會不知建哪裡
# -------------------------------------------------
import os

# ===== 固定專案根目錄 =====
PROJECT_ROOT = r"D:\EmotionProject"

# ===== 一般資料夾 =====
DATASET_DIR    = os.path.join(PROJECT_ROOT, "dataset")
MAIN_AUDIO_FILE_PATH = os.path.join(PROJECT_ROOT, "AudioRecordings_File")

# ===== Dataset 子資料夾（情緒類別）=====
DATASET_ANGRY_DIR = os.path.join(DATASET_DIR, "angry")
DATASET_PEACE_DIR = os.path.join(DATASET_DIR, "peace")

# ===== 檔案路徑 =====
X_PATH     = os.path.join(PROJECT_ROOT, "X_embeddings.npy")
Y_PATH     = os.path.join(PROJECT_ROOT, "y_labels.npy")
MODEL_PATH = os.path.join(PROJECT_ROOT, "emotion_classifier.pkl")

def ensure_dirs():
    """
    啟動時自動建立所有必要資料夾
    已存在的資料夾不會被影響
    """
    dirs = [
        PROJECT_ROOT,
        MAIN_AUDIO_FILE_PATH,
        DATASET_DIR,
        DATASET_ANGRY_DIR,
        DATASET_PEACE_DIR,
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)

# ===== import paths 時就確保完成 =====
ensure_dirs()