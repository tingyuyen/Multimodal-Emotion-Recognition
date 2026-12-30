# Multimodal-Emotion-Recognition
My master's thesis research project: A comparative study of audio, text, and multimodal emotion recognition using deep learning.

## 音訊、文字與多模態融合於情緒辨識之效能比較研究

### 一、專案簡介

本專案為碩士論文研究之實作系統，使用 Python 開發，整合文字情緒辨識、音訊情緒辨識及多模態融合技術，比較不同情緒辨識方法在各種情緒情境下的表現。

### 二、系統功能

- 即時語音錄製與處理
- 語音轉文字及文字情緒辨識
- 音訊特徵萃取與情緒分類
- 多模態情緒分數融合
- 衝突風險等級判定

### 三、使用技術與模型

| 功能 | 技術與模型 |
|---|---|
| 開發平台 | Python |
| 語音轉文字 | Whisper Medium |
| 文字情緒辨識 | Johnson8187/Chinese-Emotion-Small |
| 音訊特徵萃取 | Wav2Vec2 Large XLSR-53 |
| 音訊情緒分類 | MLP Classifier |
| 多模態融合 | Weighted Fusion |

本研究採用等權重加權融合方式，將文字憤怒分數與音訊情緒上升分數進行整合，文字與音訊權重各為 0.5。

### 四、執行環境與相關套件

- 作業系統：Windows
- 開發語言：Python
- 開發工具：Visual Studio Code
- 音訊處理工具：FFmpeg

主要 Python 套件及版本如下：

| 套件名稱 | 版本 |
|---|---|
| torch | 2.12.1 |
| torchaudio | 2.9.1 |
| transformers | 4.44.2 |
| openai-whisper | 20250625 |
| scikit-learn | 1.7.2 |
| numpy | 2.3.5 |
| scipy | 1.16.3 |
| librosa | 0.11.0 |
| sounddevice | 0.5.3 |
| soundfile | 0.13.1 |
| joblib | 1.5.2 |
| opencc-python-reimplemented | 0.1.7 |
| huggingface_hub | 0.36.2 |
| tokenizers | 0.19.1 |
| safetensors | 0.8.0 |

### 五、專案下載與設定

1. 於 GitHub 專案首頁點擊 **Code → Download ZIP**，下載程式原始碼。
2. 前往 [GitHub Releases 下載頁面](https://github.com/tingyuyen/Multimodal-Emotion-Recognition/releases)。
3. 於最新版本下方的 **Assets** 區域下載「預設已訓練模型」壓縮檔。
4. 於 D 槽建立 `EmotionProject` 資料夾。
5. 將程式原始碼及模型資料解壓縮，依照下方資料夾結構放置。
6. 安裝所需 Python 套件及相關執行環境。

### 六、專案資料夾結構

```text
D:\EmotionProject\
├── AudioRecordings_File/
├── dataset/
├── emotion_classifier.pkl
├── X_embeddings.npy
├── y_labels.npy
└── EmotionProject_tingyu/
    └── Project_Tingyu/
        ├── AudioRecordings_File/
        ├── dataset/
        ├── Audio_Recorder.py
        ├── Continuous_Recording.py
        ├── generate_silence.py
        ├── Main.py
        ├── paths_To_D.py
        ├── predict_emotion.py
        ├── train_mlp.py
        ├── Wav_to_npy.py
        ├── Wav2Vec2.py
        └── Word_discern.py
```

若使用其他磁碟或資料夾，請同步修改程式中的相關路徑設定。

### 七、訓練資料與模型說明

由於訓練特徵資料檔案較大，因此將相關資料及已訓練完成的模型存放於 GitHub Releases。

| 檔案名稱 | 說明 |
|---|---|
| emotion_classifier.pkl | 已訓練完成的 MLP 情緒分類模型 |
| X_embeddings.npy | Wav2Vec2 萃取之音訊特徵資料 |
| y_labels.npy | 音訊情緒分類標籤 |

[下載訓練資料與模型（Releases）](https://github.com/tingyuyen/Multimodal-Emotion-Recognition/releases)

### 八、系統執行

完成資料夾配置及相關套件安裝後，開啟 `Project_Tingyu` 資料夾，執行主程式：

```bash
python Main.py
```

首次執行時，可能需要連接網路下載相關預訓練模型。

### 九、專案用途

本專案主要供碩士論文研究、學術實驗及情緒辨識相關技術探討使用。

系統所輸出之衝突風險等級為模型分數之判定結果，並不代表實際衝突發生機率。

