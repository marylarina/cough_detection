import pyaudio
import numpy as np
import librosa
from tensorflow.keras.models import load_model
import warnings
import signal
import sys
from scipy import ndimage

warnings.filterwarnings('ignore')


class CoughDetector:
    def __init__(self, model_path, sample_rate=22050, duration=1, channels=1, chunk_size=1024):
        # Параметры из кода обучения
        self.SAMPLE_RATE = 22050
        self.DURATION = 1
        self.N_MELS = 128
        self.HOP_LENGTH = 512
        self.N_FFT = 2048
        self.MAX_TIME_STEPS = 87

        self.sample_rate = sample_rate
        self.duration = duration
        self.channels = channels
        self.chunk_size = chunk_size
        self.audio_format = pyaudio.paInt16
        self.is_recording = False
        self.should_stop = False

        print("Загрузка модели...")
        self.model = load_model(model_path)
        print("Загрузили!")
        print(f"Ожидаемая форма входных данных: {self.model.input_shape}")

        self.cough_threshold = 0.7
        self.confidence_history = []
        self.history_length = 3
        self.consecutive_detections = 0
        self.min_consecutive = 2

        self.audio = pyaudio.PyAudio()

        # Обработка сигнала Ctrl+C
        signal.signal(signal.SIGINT, self.signal_handler)

    def signal_handler(self, sig, frame):
        print("\nПрерывание записи...")
        self.should_stop = True
        self.is_recording = False

    def ensure_spectrogram_shape(self, spectrogram, target_height=128, target_width=87):
        """Скопированная функция из обучения для приведения спектрограммы к целевому размеру"""
        if spectrogram is None:
            return None

        height, width = spectrogram.shape

        if height != target_height:
            zoom_factor = target_height / height
            spectrogram = ndimage.zoom(spectrogram, (zoom_factor, 1.0))

        if width < target_width:
            pad_width = target_width - width
            spectrogram = np.pad(spectrogram, ((0, 0), (0, pad_width)),
                                 mode='constant', constant_values=-80)
        elif width > target_width:
            spectrogram = spectrogram[:, :target_width]

        return spectrogram

    def load_and_preprocess_audio(self, audio_data):
        """Скопированная функция из обучения для предобработки аудио"""
        try:
            audio_float = audio_data.astype(np.float32) / 32768.0

            if np.any(np.isnan(audio_float)) or np.any(np.isinf(audio_float)):
                print("Audio contains NaN/inf values")
                return None

            if np.max(np.abs(audio_float)) == 0:
                print("Audio is completely silent")
                return None

            target_length = self.SAMPLE_RATE * self.DURATION
            if len(audio_float) < target_length:
                audio_float = np.pad(audio_float, (0, max(0, target_length - len(audio_float))))
            else:
                audio_float = audio_float[:target_length]

            max_val = np.max(np.abs(audio_float))
            if max_val > 0:
                audio_float = audio_float / max_val
            else:
                audio_float = np.zeros_like(audio_float)

            return audio_float

        except Exception as e:
            print(f"Error preprocessing audio: {e}")
            return None

    def generate_spectrogram(self, audio):
        """Скопированная функция из обучения для генерации спектрограммы"""
        try:
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=self.SAMPLE_RATE,
                n_fft=self.N_FFT,
                hop_length=self.HOP_LENGTH,
                n_mels=self.N_MELS,
                center=False,
                pad_mode='reflect'
            )

            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

            mel_spec_db = self.ensure_spectrogram_shape(mel_spec_db)

            if mel_spec_db is None or np.any(np.isnan(mel_spec_db)) or np.any(np.isinf(mel_spec_db)):
                return None

            if mel_spec_db.shape != (self.N_MELS, self.MAX_TIME_STEPS):
                print(f"Спектрограмма неправильного формата: {mel_spec_db.shape}, вот такая нужна: {(self.N_MELS, self.MAX_TIME_STEPS)}")
                return None

            return mel_spec_db

        except Exception as e:
            print(f"Error generating spectrogram: {e}")
            return None

    def is_silence(self, audio_data, threshold=50):
        rms = np.sqrt(np.mean(audio_data.astype(np.float32) ** 2))
        return rms < threshold

    def get_class_probabilities(self, audio_chunk):
        if self.is_silence(audio_chunk):
            return {"speech": 1.0, "cough": 0.0}

        processed_audio = self.load_and_preprocess_audio(audio_chunk)
        if processed_audio is None:
            return {"speech": 1.0, "cough": 0.0}

        spectrogram = self.generate_spectrogram(processed_audio)
        if spectrogram is None:
            return {"speech": 1.0, "cough": 0.0}

        spectrogram = spectrogram[np.newaxis, ..., np.newaxis]  # (1, 128, 87, 1)

        try:
            prediction = self.model.predict(spectrogram, verbose=0)
            speech_prob = prediction[0][0]
            cough_prob = prediction[0][1]

            return {"speech": speech_prob, "cough": cough_prob}
        except Exception as e:
            print(f"Ошибка предсказания: {e}")
            return {"speech": 1.0, "cough": 0.0}

    def continuous_record_and_predict(self):
        self.is_recording = True
        self.should_stop = False

        stream = self.audio.open(
            format=self.audio_format,
            channels=self.channels,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        print(f"Порог обнаружения кашля: {self.cough_threshold:.1%}")
        print("-" * 60)

        buffer_size = int(self.sample_rate * self.duration)
        audio_buffer = np.array([], dtype=np.int16)

        chunk_samples = self.chunk_size
        analysis_counter = 0

        try:
            while self.is_recording and not self.should_stop:
                data = stream.read(chunk_samples, exception_on_overflow=False)
                audio_chunk = np.frombuffer(data, dtype=np.int16)

                audio_buffer = np.concatenate((audio_buffer, audio_chunk))

                analysis_counter += 1
                if analysis_counter >= 3 and len(audio_buffer) >= buffer_size:
                    analysis_counter = 0

                    analysis_chunk = audio_buffer[-buffer_size:]

                    probabilities = self.get_class_probabilities(analysis_chunk)
                    cough_probability = probabilities["cough"]
                    speech_probability = probabilities["speech"]

                    if self.is_silence(analysis_chunk):
                        status = "ТИШИНА"
                    elif cough_probability > self.cough_threshold:
                        status = "!!! ОБАЛДЕТЬ !!! КАШЕЛЬ !!!"
                    else:
                        status = "РЕЧЬ"

                    print(
                        f"\r{status} | Речь: {speech_probability:.3f} | Кашель: {cough_probability:.3f} ",
                        end='', flush=True)

                    overlap_samples = int(self.sample_rate * 0.3)
                    if len(audio_buffer) > buffer_size + overlap_samples:
                        audio_buffer = audio_buffer[-(buffer_size + overlap_samples):]

        except KeyboardInterrupt:
            print("\nПрерывание записи...")
        except Exception as e:
            print(f"\nОшибка: {e}")
        finally:
            stream.stop_stream()
            stream.close()
            print("\nЗапись остановлена")

    def __del__(self):
        if hasattr(self, 'audio'):
            self.audio.terminate()


def main():
    model_path = "D:\cough_detection_model_parallel.h5"

    try:
        detector = CoughDetector(model_path=model_path)

        detector.continuous_record_and_predict()

    except Exception as e:
        print(f"Ошибка инициализации: {e}")
    finally:
        if 'detector' in locals():
            detector.should_stop = True
            detector.is_recording = False


if __name__ == "__main__":
    main()
# import pyaudio
# import numpy as np
# import librosa
# from tensorflow.keras.models import load_model
# import warnings
#
# warnings.filterwarnings('ignore')
#
#
# class CoughDetector:
#     def __init__(self, model_path, sample_rate=22050, duration=2, channels=1, chunk_size=1024):
#         self.sample_rate = sample_rate
#         self.duration = duration
#         self.channels = channels
#         self.chunk_size = chunk_size
#         self.audio_format = pyaudio.paInt16
#         self.is_recording = False
#
#         print("Загрузка модели...")
#         self.model = load_model(model_path)
#         print("Загрузили!")
#
#         self.N_MELS = 128
#         self.HOP_LENGTH = 512
#         self.N_FFT = 2048
#         self.MAX_TIME_STEPS = 87
#
#         self.audio = pyaudio.PyAudio()
#
#     def preprocess_audio(self, audio_data):
#         audio_float = audio_data.astype(np.float32) / 32768.0
#
#         target_length = self.sample_rate * self.duration
#         if len(audio_float) < target_length:
#             pad_length = target_length - len(audio_float)
#             audio_float = np.pad(audio_float, (0, pad_length), mode='constant')
#         else:
#             audio_float = audio_float[:target_length]
#
#         max_val = np.max(np.abs(audio_float))
#         if max_val > 0:
#             audio_float = audio_float / max_val
#
#         return audio_float
#
#     def extract_mel_spectrogram(self, audio):
#         try:
#             mel_spec = librosa.feature.melspectrogram(
#                 y=audio,
#                 sr=self.sample_rate,
#                 n_fft=self.N_FFT,
#                 hop_length=self.HOP_LENGTH,
#                 n_mels=self.N_MELS,
#                 center=False,
#                 pad_mode='reflect'
#             )
#
#             mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
#
#             if mel_spec_db.shape[1] < self.MAX_TIME_STEPS:
#                 pad_width = self.MAX_TIME_STEPS - mel_spec_db.shape[1]
#                 mel_spec_db = np.pad(mel_spec_db, ((0, 0), (0, pad_width)),
#                                      mode='constant', constant_values=-80)
#             elif mel_spec_db.shape[1] > self.MAX_TIME_STEPS:
#                 mel_spec_db = mel_spec_db[:, :self.MAX_TIME_STEPS]
#
#             return mel_spec_db
#
#         except Exception as e:
#             print(f"Ошибка извлечения спектрограммы: {e}")
#             return None
#
#     def record_audio(self):
#         frames = []
#         total_frames = int(self.sample_rate / self.chunk_size * self.duration)
#
#         print(f"Говорите, издавайте звуки, кашляйте в течение {self.duration} секунд...")
#
#         stream = self.audio.open(
#             format=self.audio_format,
#             channels=self.channels,
#             rate=self.sample_rate,
#             input=True,
#             frames_per_buffer=self.chunk_size
#         )
#
#         for i in range(total_frames):
#             if not self.is_recording:
#                 break
#             data = stream.read(self.chunk_size)
#             frames.append(data)
#
#             if i % 10 == 0:
#                 progress = (i + 1) / total_frames * 100
#                 print(f"\rЗаписываем... {progress:.1f}%", end='', flush=True)
#
#         stream.stop_stream()
#         stream.close()
#
#         print("\rЗаписали! Определяем...")
#
#         audio_data = b''.join(frames)
#         audio_array = np.frombuffer(audio_data, dtype=np.int16)
#
#         return audio_array
#
#     def predict_audio(self, audio_data):
#         processed_audio = self.preprocess_audio(audio_data)
#
#         spectrogram = self.extract_mel_spectrogram(processed_audio)
#
#         if spectrogram is None:
#             return None, 0.0
#
#         spectrogram = spectrogram[np.newaxis, ..., np.newaxis]
#
#         prediction = self.model.predict(spectrogram, verbose=0)
#         cough_probability = prediction[0][1]
#
#         if cough_probability > 0.5:
#             result = "КАШЕЛЬ"
#         else:
#             result = "НЕ КАШЕЛЬ"
#
#         return result, cough_probability
#
#     def record_and_predict(self):
#         self.is_recording = True
#
#         audio_data = self.record_audio()
#
#         result, confidence = self.predict_audio(audio_data)
#
#         if result:
#             print(f"\nРезультат: {result}")
#             print(f"Уверенность: {confidence:.2%}")
#             print("-" * 40)
#
#         return result, confidence
#
#     def __del__(self):
#         if hasattr(self, 'audio'):
#             self.audio.terminate()
#
#
# def main():
#     model_path = "D:\cough_detection_model_parallel.h5"
#
#     detector = CoughDetector(model_path=model_path)
#
#     print("Нажмите Enter для начала записи (2 секунды)...")
#
#     try:
#         while True:
#             input()
#             detector.record_and_predict()
#             print("Нажмите Enter для следующей записи или Ctrl+C для выхода...")
#
#     except KeyboardInterrupt:
#         print("\nВыход...")
#
#
# if __name__ == "__main__":
#     main()
