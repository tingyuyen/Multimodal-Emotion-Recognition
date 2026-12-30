# Multimodal-Emotion-Recognition
My master's thesis research project: A comparative study of audio, text, and multimodal emotion recognition using deep learning.
# Multimodal Emotion Recognition

## 音訊、文字與多模態融合於情緒辨識之效能比較研究

### 一、研究簡介（Introduction）

本專案為碩士論文之研究實作，主要探討音訊情緒辨識、文字情緒辨識及多模態情緒融合在不同情緒情境下的辨識表現。

本研究以 Python 作為開發平台，結合深度學習與機器學習技術，透過語音特徵及文字語意分析，探討不同情緒辨識方法之差異、優勢與限制，並進一步分析多模態融合應用於人際溝通及衝突風險辨識之可行性。

### 二、研究目的（Research Objectives）

- 建立以語音特徵為基礎的音訊情緒辨識模型。
- 建立以文字語意為基礎的文字情緒辨識流程。
- 整合音訊與文字情緒資訊，建立多模態情緒辨識系統。
- 比較單模態與多模態情緒辨識之表現。
- 探討文字語意與說話語氣不一致時對辨識結果的影響。

### 三、系統架構（System Architecture）

系統主要分為以下五個階段：

1. 即時語音錄製與音訊切段。
2. 語音轉文字及文字情緒辨識。
3. 音訊特徵萃取及情緒分類。
4. 文字與音訊情緒分數融合。
5. 情緒辨識結果與衝突風險呈現。

### 四、使用技術與模型（Technologies and Models）

| 功能 | 使用技術 | 說明 |
|---|---|---|
| 系統開發 | Python | 系統開發與資料處理 |
| 語音轉文字 | Whisper Medium | 將語音轉換為文字 |
| 文字情緒辨識 | Johnson8187/Chinese-Emotion-Small | 中文文字情緒分類 |
| 音訊特徵萃取 | Wav2Vec2 Large XLSR-53 | 萃取音訊深度特徵 |
| 音訊情緒分類 | MLP Classifier | 自行訓練之音訊情緒分類模型 |
| 多模態融合 | Weighted Fusion | 文字與音訊情緒分數整合 |
| 模型訓練 | Scikit-learn | 機器學習模型訓練與評估 |
| 深度學習 | PyTorch、Transformers | 預訓練模型載入與推論 |

### 五、多模態融合方法（Multimodal Fusion）

本研究採用等權重加權融合（Weighted Fusion）方法，將文字憤怒分數與音訊情緒上升分數進行整合。

- 文字情緒權重：0.5
- 音訊情緒權重：0.5

融合公式：

Fusion Score = 0.5 × Text Score + 0.5 × Audio Score

系統依據最終融合分數，將衝突風險分為以下三種等級：

- 低衝突風險（Low Risk）
- 中衝突風險（Medium Risk）
- 高衝突風險（High Risk）

### 六、實驗設計（Experimental Design）

本研究依據文字語意與說話語氣的情緒差異，設計四種實驗情境，每組包含10筆語音資料，共計40筆實驗資料。

| 實驗組別 | 文字語意 | 說話語氣 | 資料筆數 |
|---|---|---|---:|
| Group A | 平穩 | 平穩 | 10 |
| Group B | 平穩 | 生氣 | 10 |
| Group C | 生氣 | 平穩 | 10 |
| Group D | 生氣 | 生氣 | 10 |
| 合計 | — | — | 40 |

透過不同情緒組合，比較文字、音訊及多模態融合的辨識結果，並分析不同模態之間的互補性與限制。

### 七、專案檔案說明（Project Structure）

| 檔案名稱 | 功能說明 |
|---|---|
| Main.py | 系統主程式 |
| Audio_Recorder.py | 音訊錄製 |
| Continuous_Recording.py | 連續語音錄製與處理 |
| Word_discern.py | 語音轉文字及文字情緒辨識 |
| Wav2Vec2.py | 音訊特徵萃取 |
| Wav_to_npy.py | 音訊特徵轉換與儲存 |
| train_mlp.py | MLP 情緒分類模型訓練 |
| predict_emotion.py | 音訊情緒預測 |
| emotion_classifier.pkl | 訓練完成之情緒分類模型 |
| generate_silence.py | 靜音音訊產生 |
| paths_To_D.py | 專案路徑相關處理 |

### 八、專案取得（Installation）

可透過 GitHub 下載本專案，或使用以下 Git 指令：

`git clone https://github.com/tingyuyen/Multimodal-Emotion-Recognition.git`

執行前須依照實際環境安裝相關 Python 套件，並確認模型檔案、資料夾及程式路徑設定正確。

### 九、研究限制與未來方向（Limitations and Future Work）

- 增加實驗資料量及不同說話者的語音資料。
- 改善文字語意與說話語氣不一致時的辨識表現。
- 探討動態權重及其他多模態融合方法。
- 評估不同情緒辨識模型之效能。
- 探討系統於實際人際溝通情境中的應用。

### 十、專案用途（Purpose）

本專案主要作為碩士論文研究、學術實驗及情緒辨識技術探討之用途。

系統所輸出之衝突風險等級為模型分數之判定結果，並不代表實際衝突發生機率。

---

**Author:** Ting-Yu Yen

**Project Type:** Master's Thesis Research

**Research Fields:** Artificial Intelligence, Emotion Recognition, Deep Learning, Multimodal Fusion
