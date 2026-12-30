import numpy as np
import soundfile as sf

for i in range(1, 40):
    silence = np.zeros(48000*5)   # 5秒靜音
    sf.write(f"dataset/silence/silence_{i}.wav", silence, 48000)

print("完成 40 個靜音檔案")