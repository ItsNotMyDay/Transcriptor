import time
import os
from faster_whisper import WhisperModel

# 1. Настройки папок и модели
input_folder = "audio_files"   # Папка с вашими аудио
output_folder = "transcripts"  # Папка для текстовых файлов
model_size = "small"

# Создаем папку для результатов, если её нет
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

model = WhisperModel(model_size, device="cpu", compute_type="float32")

# 2. Получаем список всех аудиофайлов (mp3, wav, m4a)
audio_extensions = ('.mp3', '.wav', '.m4a', '.flac')
files = [f for f in os.listdir(input_folder) if f.lower().endswith(audio_extensions)]

print(f"Найдено файлов для обработки: {len(files)}")

# Фиксируем общее время начала
total_start_time = time.time()

# 3. Цикл по всем файлам
for filename in files:
    file_path = os.path.join(input_folder, filename)
    # Создаем имя текстового файла (заменяем расширение на .txt)
    output_filename = os.path.splitext(filename)[0] + ".txt"
    output_path = os.path.join(output_folder, output_filename)
    
    print(f"\n>>> Обработка: {filename}")
    file_start_time = time.time()

    # Транскрибация
    segments, info = model.transcribe(file_path, beam_size=1, language="ru")

    with open(output_path, "w", encoding="utf-8") as f:
        for segment in segments:
            text_line = f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}"
            print(text_line)
            f.write(text_line + "\n")
    
    file_end_time = time.time()
    elapsed = file_end_time - file_start_time
    print(f"Файл готов за {int(elapsed // 60)} мин. {int(elapsed % 60)} сек.")

# Итоги
total_end_time = time.time()
total_execution = total_end_time - total_start_time
print("\n" + "="*30)
print(f"ВСЕГО ОБРАБОТАНО: {len(files)} файлов")
print(f"ОБЩЕЕ ВРЕМЯ: {int(total_execution // 60)} мин. {int(total_execution % 60)} сек.")
