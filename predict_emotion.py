import numpy as np
import joblib
import os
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
class EmotionPredictor:
    def __init__(self, model_path=MODEL_PATH):
        self.model_path = model_path
        self.model = None

        # 確認個人化 MLP 模型檔案是否存在
        if os.path.exists(self.model_path):
            # 確認模型檔案不是空檔案
            if os.path.getsize(self.model_path) > 0:
                try:
                    # 載入已訓練完成的 MLP 情緒分類模型
                    self.model = joblib.load(self.model_path)
                    print("情緒模型已載入")
                except Exception as e:
                    print(f"模型載入失敗：{e}")
                    self.model = None
            else:
                print("模型檔案為 0, 視為未訓練")
        else:
            print("尚未找到模型檔案，請先訓練")

    def predict(self, emb):
        # ② emb.squeeze(0) → 把第 0 維去掉 (1, 228, 1024) → (228, 1024)
        # ③ mean(axis=0)   → 對 228 個時間片做平均 → 得到 (1024,)
        # ④ reshape(1, -1) → 模型需要 2D → (1, 1024)
        ##先拿掉emb_np = emb.squeeze(0).mean(axis=0).reshape(1, -1)  # (1, 1024)

        # 移除批次維度，取得音訊時間序列特徵
        emb = emb.squeeze(0)              
        # 計算各特徵維度的平均值與標準差
        emb_mean = emb.mean(axis=0)
        emb_std  = emb.std(axis=0)
        # 合併為 2048 維特徵向量，並調整為模型輸入格式
        emb_np = np.concatenate([emb_mean, emb_std]).reshape(1, -1)
        
        # 使用個人化 MLP 模型預測音訊情緒類別，如 0=和平 1=生氣 2=靜音
        pred = self.model.predict(emb_np)[0]        
        # 取得各情緒類別的預測機率
        prob = self.model.predict_proba(emb_np)[0]
        # 回傳情緒分類結果與各類別機率
        return pred, prob
