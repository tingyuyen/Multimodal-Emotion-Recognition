#把語音 .wav → 轉成語音特徵 embedding → 存成 .npy，讓模型能讀取與訓練

import os
import numpy as np
from Wav2Vec2 import AudioEmbeddingExtractor
from paths_To_D import (
    PROJECT_ROOT, #"D:\EmotionProject"
    MAIN_AUDIO_FILE_PATH,
    DATASET_DIR,
    DATASET_ANGRY_DIR,
    DATASET_PEACE_DIR,
    X_PATH,
    Y_PATH,
    MODEL_PATH
)

class Train_Wav_to_npy:
    def __init__(self,msg_queue):
        self.msg_queue=msg_queue

    def _has_wav(self, folder):
        """檢查資料夾內是否有 wav"""
        return any(
            f.lower().endswith(".wav")
            for f in os.listdir(folder)
        )
    
    def Start_Wav_To_npy(self):
        has_angry = self._has_wav(DATASET_ANGRY_DIR)
        has_peace = self._has_wav(DATASET_PEACE_DIR)

        if not has_angry and not has_peace:
            self.msg_queue.put(
                f"未找到任何 .wav 檔案，請先放入語音資料後再執行取特徵\n檢查路徑：\n- {DATASET_ANGRY_DIR}\n- {DATASET_PEACE_DIR}"
            )
            return 
        self.msg_queue.put("已偵測到語音資料，開始取特徵...")


        #root = "dataset"
        root = DATASET_DIR
        extractor = AudioEmbeddingExtractor()
        X = []
        y = []
        self.msg_queue.put(f"開始取特徵 .Wav --> .npy：")     
        for label_name in ["peace", "angry" ]:##,"silence"
            if label_name == "peace" :
                label = 0
            elif label_name == "angry" :
                label = 1
            ##else :
                ##label = 2
            folder = os.path.join(root, label_name)

            self.msg_queue.put(f"處理中：{label_name}")
            
            for file in os.listdir(folder):
                if file.endswith(".wav"):
                    path = os.path.join(folder, file)
                    emb = extractor.get_embedding(path)
                    if emb is not None:
                        X.append(emb.squeeze(0).numpy())
                        y.append(label)

        X = np.array(X, dtype=object)
        y = np.array(y)

        np.save(X_PATH, X)
        np.save(Y_PATH, y)

        self.msg_queue.put("取特徵完畢 \n產生X_embeddings.npy 和 y_labels.npy！")
        
