import numpy as np
import matplotlib.pyplot as plt
import wave

with wave.open("tone.wav", "rb") as file:
    binary_data = file.readframes(file.getnframes())

audio = np.frombuffer(binary_data, dtype="<i2")
audio = audio.astype(np.float32) / 32768.0

frame = audio[:400]

N = len(frame)

window = []

# Implement Hann window manually
for n in range(N):

    value = 0.5 - 0.5 * np.cos(
        (2 * np.pi * n) / (N - 1)
    )

    window.append(value)

window = np.array(window)

windowed_frame = frame * window

print("Original frame shape:", frame.shape)
print("Window shape:", window.shape)
print("Windowed frame shape:", windowed_frame.shape)

plt.subplot(3, 1, 1)
plt.plot(frame)
plt.title("Original Audio Frame")

plt.subplot(3, 1, 2)
plt.plot(window)
plt.title("Hann Window")

plt.subplot(3, 1, 3)
plt.plot(windowed_frame)
plt.title("Windowed Audio Frame")

plt.tight_layout()
plt.show()