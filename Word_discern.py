# --------------------------------------------------------------------------------
# Project: 用詞分析功能
# Author: Tingyu
# 說明:
# 1. Whisper 將音檔轉文字
# 2. Transformers 判斷文字正負面
# --------------------------------------------------------------------------------
import whisper
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from opencc import OpenCC

cc = OpenCC('s2t')


class WordDiscern:
    def __init__(self):
        # 載入 Whisper Medium 預訓練語音辨識模型
        print("載入 Whisper 模型中...")
        self.whisper_model = whisper.load_model("medium")

        print("載入文字情緒模型中...")
        model_name = "Johnson8187/Chinese-Emotion-Small"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.text_model = AutoModelForSequenceClassification.from_pretrained(
            model_name
        )

        self.text_model.eval()
        self.label_mapping = {
            0: "平淡語氣",
            1: "關切語調",
            2: "開心語調",
            3: "憤怒語調",
            4: "悲傷語調",
            5: "疑問語調",
            6: "驚奇語調",
            7: "厭惡語調"
        }

    def analyze_audio(self, audio_file):

        # 使用 Whisper 將錄音檔轉換為中文文字
        result = self.whisper_model.transcribe(
            audio_file,
            language="zh",                      # 指定辨識語言為中文
            task="transcribe",                  # 執行語音轉文字
            temperature=0,                      # 採用確定性解碼設定
            fp16=False,                         # 使用 FP32 運算
            condition_on_previous_text=False    # 不參考前段轉錄文字
        )

        # 取得辨識文字，並去除前後空白
        text = result["text"].strip()
        # 使用 OpenCC 進行中文字體轉換
        text = cc.convert(text)

        if text == "":
            return {
                "text": "",
                "label": "empty",
                "score": 0,
                "anger_score": 0,
                "risk": "無偵測到語音"
            }

        # 將文字轉換為模型可處理的輸入格式
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True
        )

        # 執行文字情緒辨識
        with torch.no_grad():
            outputs = self.text_model(**inputs)

        # 將模型輸出轉換為八種情緒的機率
        probs = torch.softmax(outputs.logits, dim=-1)[0]

        # 取得最高機率的情緒類別與信心分數
        predicted_class = torch.argmax(probs).item()

        label = self.label_mapping[predicted_class]
        score = probs[predicted_class].item()

        # 取得憤怒類別的機率，作為文字憤怒分數
        anger_score = probs[3].item()

        # 顯示用
        if predicted_class == 3:
            risk = "高風險"
        else:
            risk = "低風險"

        return {
            "text": text,
            "label": label,
            "score": score,
            "anger_score": anger_score,
            "risk": risk
        }