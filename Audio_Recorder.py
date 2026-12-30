# --------------------------------------------------------------------------------
# Project: 錄音功能and存檔至AudioRecordings_File
# Author: Tingyu
# #2025/11/23 測試錄音成功、確認麥克風可用
# --------------------------------------------------------------------------------
import sounddevice as sd
import soundfile as sf
import datetime 
import os

class AudioRecorder:
    def Initial(self, samplerate=16000, channels=1, save_dir="AudioRecordings_File"):
        self.samplerate = samplerate
        self.channels = channels
        self.save_dir = save_dir
        # 自動建立錄音資料夾
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)


    def RecordStart(self,seconds=3): 
        self.Initial()
        filename = os.path.join(self.save_dir, datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav")
        print(f"錄音中…（{seconds} 秒）")
        audio = sd.rec(int(seconds * self.samplerate), 
                       samplerate=self.samplerate, 
                       channels=self.channels)
        sd.wait()

        sf.write(filename, audio, self.samplerate)
        print(f"錄音完成！已存檔：{filename}")

        return filename


    
