import wave
import numpy as np

with wave.open("tone.wav", "rb") as file:
    sample_rate = file.getframerate()
    binary_data = file.readframes(file.getnframes())

audio = np.frombuffer(binary_data, dtype="<i2")
audio = audio.astype(np.float32) / 32768.0

frame_size = 400
hop_size = 160

frames = []

for start in range(
    0, len(audio) - frame_size + 1, hop_size
):
    frame = audio[start:start + frame_size]

    frames.append(frame)

frames = np.array(frames)

print("Original shape:", audio.shape)
print("Frame size:", frame_size)
print("Hop size:", hop_size)
print("Total frames:", len(frames))
print("Frames shape:", frames.shape)