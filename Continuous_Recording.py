# --------------------------------------------------------------------------------
# Project: 錄音功能and存檔至AudioRecordings_File
# Author: Tingyu
# 2025/11/24 測試連續錄音成功
# 2025/11/29 音檔拆段紀錄，路徑:AudioRecordings_File/年月日時分秒/音檔(File_1,File_2...)
# 2025/12/10 每段存檔後取embedding
# --------------------------------------------------------------------------------
import sounddevice as sd
import soundfile as sf
import numpy as np
import threading
import datetime 
import os
import queue                  # UI 與背景工作之間的訊息傳遞

from Word_discern import WordDiscern
from Wav2Vec2 import AudioEmbeddingExtractor
from predict_emotion import EmotionPredictor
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
SAMPLERATE=48000 #取樣率 每秒錄多少點(看麥克風規格)
CHANNELS=1


class ContinuousRecording:
    def __init__(self,msg_queue):
        self.samplerate=SAMPLERATE
        self.channels=CHANNELS
        self.stream=None
        self.running=False

        # 初始化個人化 MLP 音訊情緒分類模型
        self.predictor = EmotionPredictor()
        self.msg_queue=msg_queue

        
        self.extractor = AudioEmbeddingExtractor()
        self.filecount=1
        self.embeddingcount=0
        
        # 初始化文字情緒辨識模組
        self.word_discern = WordDiscern()

    def CallBack(self, indata, frames, time, status):
        if status: #只要 sounddevice 回傳「不乾淨的音訊」，status 變成 非空值（True），
            self.msg_queue.put("錄音錯誤",status)
        if not self.running:
            return 

        # 儲存當前錄音片段
        filename = os.path.join(self.session_path, "File_"+f"{self.filecount}.wav")
        self.filecount+=1
        

        sf.write(filename, indata, self.samplerate)

        # 呼叫文字情緒辨識模組，分析錄音內容
        word_result = self.word_discern.analyze_audio(filename)
        # 顯示語音轉錄文字
        self.msg_queue.put("\n【Step 1 ｜單模態情緒辨識】 ")
        self.msg_queue.put(f"偵測文字：{word_result['text']}")

        # 顯示文字情緒分類結果與信心分數
        self.msg_queue.put(
            f"\n文字辨識結果：{word_result['label']}  "
            f"(信心度: {word_result['score']:.3f})"
        )


        emb = self.Wav2Vec2Funtion(filename)
        if emb is None:
            self.msg_queue.put(f"embedding shape:讀取失敗")
        else:
            self.embeddingcount+=1

        # 使用個人化 MLP 模型進行情緒分類預測
        pred, prob = self.predictor.predict(emb)

        label_dict = {
            0: "情緒平穩",
            1: "情緒上升",
            ##2: "無聲"
        }
        # 取得模型預測的情緒類別
        label_text = label_dict.get(pred, "未知")

        # 判斷模型預測信心度是否達到 0.7 ，顯示情緒類別與信心分數
        if prob[pred] >= 0.7:
            self.msg_queue.put(f"情緒辨識結果：{label_text}  (信心度: {prob[pred]:.3f})")
        else:
            self.msg_queue.put(f"情緒辨識結果：辨識不明確")

        # 設定文字情緒與音訊情緒的融合權重
        word_weight = 0.5
        emotion_weight = 0.5

        # 將文字憤怒機率轉換為 0～100 分
        word_score = word_result["anger_score"] * 100

        # 情緒分數：統一成情緒上升程度
        if label_text == "情緒上升":
            emotion_score = prob[pred] * 100
        elif label_text == "情緒平穩":
            emotion_score = (1 - prob[pred]) * 100
        else:
            emotion_score = 0

        final_score = (
            word_score * word_weight
            + emotion_score * emotion_weight
        )

        # 根據多模態融合分數判斷情緒風險程度
        if final_score >= 75:
            final_result = "風險衝突---高!!"
        elif final_score >= 50:
            final_result = "風險衝突---中"
        else:
            final_result = "風險衝突---低"
        # 顯示多模態情緒分數與最終判斷結果
        self.msg_queue.put("\n【Step 2 ｜多模態融合辨識】")
        self.msg_queue.put(
            f"文字憤怒程度：{word_score:.1f} / 100\n"
            f"音訊情緒上升程度：{emotion_score:.1f} / 100"
        )
        self.msg_queue.put(f"多模態融合分數：{final_score:.1f}  \n\n最終辨識結果:{final_result}")

        ##self.msg_queue.put(f"(當前累計:{self.embeddingcount}筆)")
        self.msg_queue.put("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n")   

    def Start_Stream(self, blocksize):
        if self.running:
            self.msg_queue.put("錄音進行中")
            return
        
        # 自動建立錄音資料夾 AudioRecordings_File/年月日時分秒/錄音檔
        self.session_path = os.path.join(MAIN_AUDIO_FILE_PATH, datetime.datetime.now().strftime("%Y%m%d_%H%M%S"))
        os.makedirs(self.session_path)
        self.msg_queue.put("\n開始即時錄音")
        self.running=True
        self.stream=sd.InputStream(blocksize=blocksize,callback=self.CallBack)  
        self.stream.start()

        # 讓錄音在背景執行
        threading.Thread(target=self.Keep_Alive, daemon=True).start()
    
    def Keep_Alive(self):
        while self.running:
            sd.sleep(100) 
            

    def Stop_Stream(self):
        if not self.running:
            self.msg_queue.put("錄音沒有進行")
            return
        
        self.running = False
        self.stream.stop()
        self.stream.close()
        self.msg_queue.put("錄音已停止!")
        self.msg_queue.put(f"總共 {self.embeddingcount} 筆")
        self.msg_queue.put("==========================")
        self.embeddingcount=0

    # Wav2Vec2 取語音特徵 embedding
    def Wav2Vec2Funtion (self,filename):
        emb = self.extractor.get_embedding(filename)
        return emb