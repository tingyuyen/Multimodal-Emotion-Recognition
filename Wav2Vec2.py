# --------------------------------------------------------------------------------
# Project: Wav2Vec2Model取語音特徵->embedding
# Author: Tingyu
# 2025/12/09 測試成功
#torch.Size([1, 228, 1024])1 = batch size（你一次只處理一段音訊）, 228 = 模型切出 228 個 frame, 1024 = 每個 frame 的語音特徵向量維度
# --------------------------------------------------------------------------------
import torch
import soundfile as sf
import librosa    
import warnings

from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model


class AudioEmbeddingExtractor: 
    
    def __init__(self, model_name="facebook/wav2vec2-large-xlsr-53"): 
        try: 
            # 載入 Wav2Vec2 語音特徵前處理器
            self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
            # 載入 Wav2Vec2 預訓練語音模型
            self.model = Wav2Vec2Model.from_pretrained(model_name)
            self.model.eval()
            
        except Exception as e: 
            print("模型載入失敗:", e) 
            raise e
        
    def get_embedding(self, audio_path): 
        try:
        # 讀取音訊（保持原本取樣率）waveform = 音檔的內容 ,sr = 音檔的取樣率
            waveform, sr = librosa.load(audio_path, sr=None)
        except Exception as e:
            print("音訊讀取失敗:", audio_path)
            print("Error:", e)
            return None

        # 如果音訊不是 16000Hz → 重採樣
        # 模型 Wav2Vec2 是在 16 kHz 的資料上訓練的，所以設16000
        if sr != 16000:
            waveform = librosa.resample(waveform, orig_sr=sr, target_sr=16000)
            sr = 16000

        # 把 waveform（numpy 陣列）轉成 PyTorch 能用的 tensor
        waveform = torch.tensor(waveform, dtype=torch.float32)

        try:
            # 將音訊資料轉換為 Wav2Vec2 模型輸入格式
            inputs = self.processor(waveform, sampling_rate=sr, return_tensors="pt")

            # 抽取 embedding(語音特徵擷取)
            with torch.no_grad():
                # 把整理好的聲音（inputs）丟進 Wav2Vec2 裡
                outputs = self.model(**inputs)

            # 拿到 Wav2Vec2 的最後一層特徵
            return outputs.last_hidden_state

        except Exception as e:
            print("embedding 產生失敗:", e)
            return None