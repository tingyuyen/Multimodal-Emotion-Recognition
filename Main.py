# --------------------------------------------------------------------------------
# Project: 即時語音偵測
# Author: Tingyu
# 2025/11/23 create Audio_Recorder.py
# 2025/11/24 create Continuous_Recording.py
# 2025/12/09 create Wav2Vec2.py
# 2025/12/11 create Wav_to_npy.py
# 2025/12/11 create train_mip.py
# 2025/12/11 create predict_emotion.py
# 2025/12/11 create generate_silence.py
# 2025/12/21 create UI
# 2026/04/21 train_mlp.py補 x = np.asarray(x, dtype=np.float32) 
#步驟:刪除資料夾中的.npy->將要訓練的語音.wav放入dataset資料夾=>執行Wav_to_npy檔案產出.npy=>刪除資料夾中的.pkl檔案=>執行train_mlp檔案=>完成
# --------------------------------------------------------------------------------
import os
import datetime 
import sounddevice as sd
import numpy as np
#UI-------------
import tkinter as tk          # GUI 視窗、按鈕、Label
import threading              # 背景執行緒（避免 UI 卡死）
import queue                  # UI 與背景工作之間的訊息傳遞
#----------------
from transformers import logging as hf_logging
from Audio_Recorder import AudioRecorder
from Continuous_Recording import ContinuousRecording
from Wav2Vec2 import AudioEmbeddingExtractor
from collections import Counter
from Wav_to_npy import Train_Wav_to_npy
from train_mlp import TrainMLP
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

os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "true"
hf_logging.set_verbosity_error()

BLOCKSIZE=144000 #取樣點 每次取多少點 越大一次給的音訊越多  例如 144000(BLOCKSIZE)/48000(SAMPLERATE)=大約3秒一次
msg_queue = queue.Queue()
rec = ContinuousRecording(msg_queue)   # 建立錄音器物件


# y = np.load("y_labels.npy")
# print(Counter(y))

#設定一段時間錄音
#rec1 = AudioRecorder()   # 建立錄音器物件
#result=rec1.RecordStart(5) 
#print (result)

def Start():
    #連續錄音    
    threading.Thread(
        target=rec.Start_Stream,
        args=(BLOCKSIZE,),
        daemon=True
    ).start()
   

def Stop():
    #input("按 Enter 停止錄音...\n") #Python 內建的互動方式。
    rec.Stop_Stream() 

def Train():
    threading.Thread(
        target=train_job,
        daemon=True
    ).start()

def train_job():

    trainer = Train_Wav_to_npy(msg_queue)
    trainer.Start_Wav_To_npy()

def Train_MLP():
    threading.Thread(
        target=train_MLPjob,
        daemon=True
    ).start()
    

def train_MLPjob():
    trainerMLP = TrainMLP(msg_queue)
    trainerMLP.Train_MLP()
    rec.predictor.load_model()

def startup_check(msg_queue):
    files = {
        X_PATH: "特徵資料 X",
        Y_PATH: "標籤資料 y",
        MODEL_PATH: "情緒模型"
    }

    all_ok = True

    for file, desc in files.items():
        if os.path.exists(file):
            size = os.path.getsize(file)
            if size > 0:
                msg = f"{desc} 存在 ({file})"
            else:
                msg = f"{desc} 存在但為 0 KB：{file}"
                all_ok = False
        else:
            msg = f"找不到 {desc}：{file}"
            all_ok = False

        msg_queue.put(msg)

    return all_ok

startup_check(msg_queue)

root = tk.Tk()   # 建立主視窗
root.title("即時語音情緒與用詞辨識系統 - Tingyu")
root.geometry("600x900")   # 視窗大小（寬 x 高）

left_frame = tk.Frame(root)
left_frame.pack(anchor="nw", padx=5, pady=5)

# 錄音控制區
record_frame = tk.LabelFrame(left_frame, text="錄音控制", padx=8, pady=8)
record_frame.pack(anchor="w", pady=5)

tk.Button(
    record_frame,
    text="開始錄音",
    command=Start
).pack(anchor="w", pady=5)

tk.Button(
    record_frame,
    text="停止錄音",
    command=Stop
).pack(anchor="w", pady=5)


# 設定區
setting_frame = tk.LabelFrame(left_frame, text="設定", padx=8, pady=8)
setting_frame.pack(anchor="w", pady=20)

tk.Button(
    setting_frame,
    text="一鍵取特徵",
    command=Train
).pack(anchor="w", pady=5)

tk.Button(
    setting_frame,
    text="訓練MLP",
    command=Train_MLP
).pack(anchor="w", pady=5)

# 「開始錄音」按鈕
#tk.Button(
#    root,
#    text="開始錄音",
#    command=Start
#).pack(anchor="w", pady=5)

# 「停止錄音」按鈕
#tk.Button(
#    root,
#    text="停止錄音",
#    command=Stop
#).pack(anchor="w", pady=15)


# 訓練 取特徵
#tk.Button(
#    root,
#    text="一鍵取特徵",
#    command=Train
#).pack(anchor="w", pady=25)

# 訓練MLP
#tk.Button(
#    root,
#    text="訓練MLP",
#    command=Train_MLP
#).pack(anchor="w", pady=35)

#---------------顯示bar
# 右上角固定顯示框
result_frame = tk.Frame(root, bd=2, relief="groove")
result_frame.place(relx=1.0, x=-10, y=10, anchor="ne")

scrollbar = tk.Scrollbar(result_frame)
scrollbar.pack(side="right", fill="y")

result_text = tk.Text(
    result_frame,
    width=48,
    height=45,
    font=("微軟正黑體", 11),
    wrap="word",
    yscrollcommand=scrollbar.set
)
result_text.pack(side="left", fill="both", expand=True)

scrollbar.config(command=result_text.yview)

result_text.insert("end", "若出現'處理中'請等待...\n")
result_text.config(state="disabled")

def poll_queue():
    try:
        while True:
            msg = msg_queue.get_nowait()

            # 🔑 更新 Text（有捲軸）
            result_text.config(state="normal")
            result_text.insert("end", msg + "\n")
            result_text.see("end")   # 自動捲到最底
            result_text.config(state="disabled")

    except queue.Empty:
        pass

    root.after(100, poll_queue)
poll_queue()
#---------------顯示bar

root.mainloop()




