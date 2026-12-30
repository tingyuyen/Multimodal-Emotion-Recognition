#把從 WAV 取出的 embedding(.npy)，拿去訓練分類模型（MLP），並把訓練好的模型存成 .pkl。

import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
from paths_To_D import (
    PROJECT_ROOT, #"D:\EmotionProject"
    DATASET_DIR,
    DATASET_ANGRY_DIR,
    DATASET_PEACE_DIR,
    X_PATH,
    Y_PATH,
    MODEL_PATH
)

class TrainMLP:
    def __init__(self,msg_queue):
        self.msg_queue=msg_queue
        

    def Train_MLP(self):
        try:
            if not os.path.exists(X_PATH):
                self.msg_queue.put("找不到X_embeddings.npy，請先執行特徵萃取")
                return
        
            # 讀取 Wav2Vec2 擷取的音訊特徵與情緒標籤
            X = np.load(X_PATH, allow_pickle=True)   # (N, T, 1024)
            y = np.load(Y_PATH, allow_pickle=True)

            self.msg_queue.put(f"原始 X shape: {X.shape}")
            self.msg_queue.put(f"原始 y shape: {y.shape}")

            # 將音訊特徵轉換為固定長度向量
            def build_feature(x):
                """
                x: (T, 1024)
                return: (2048,)
                """
                x = np.asarray(x, dtype=np.float32) 
                # 計算各特徵維度的平均值與標準差
                mean = x.mean(axis=0)
                std  = x.std(axis=0)
                # 合併為 2048 維特徵向量
                return np.concatenate([mean, std])
            # 對所有音訊資料進行特徵轉換
            X_feat = np.array([build_feature(x) for x in X])

            self.msg_queue.put(f"特徵後 X shape: {X_feat.shape}")   # (N, 2048)

            # 將資料分為 80% 訓練集與 20% 測試集
            X_train, X_test, y_train, y_test = train_test_split(
                X_feat,
                y,
                test_size=0.2,          # 測試資料占 20%
                random_state=42,        # 固定隨機種子，確保結果可重現
                stratify=y              # 維持訓練集與測試集的類別比例
            )

            # 建立多層感知器（MLP）情緒分類模型
            clf = MLPClassifier(
                hidden_layer_sizes=(256, 64),       # 兩層隱藏層，分別為 256、64 個神經元
                activation='relu',                  # 使用 ReLU 啟動函數
                solver='adam',                      # 使用 Adam 最佳化演算法
                max_iter=500,                       # 最大訓練迭代次數
                random_state=42                     # 固定隨機種子
            )

            self.msg_queue.put("開始訓練模型，處理中...")
            
            # 使用訓練資料建立情緒分類模型
            clf.fit(X_train, y_train)

            # 使用測試資料進行情緒分類預測
            y_pred = clf.predict(X_test)
            # 計算模型分類準確率
            acc = accuracy_score(y_test, y_pred)

            # 輸出模型準確率與分類評估報告
            self.msg_queue.put(f"\n模型準確度：{acc:.4f}")
            self.msg_queue.put("\n分類報告：")
            self.msg_queue.put(classification_report(y_test, y_pred, digits=4))

            # 儲存訓練完成的 MLP 模型
            joblib.dump(clf, MODEL_PATH)
            self.msg_queue.put("\n模型已儲存 -> emotion_classifier.pkl \n一鍵訓練完成")

        except Exception as e:
            self.msg_queue.put(f"MLP 訓練失敗：{e}")
            raise
    