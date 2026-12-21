import wave
import numpy as np
import matplotlib.pyplot as plt

with wave.open("tone.wav", "rb") as file:

    sample_rate = file.getframerate()

    binary_data = file.readframes(
        file.getnframes()
    )

audio = np.frombuffer(binary_data, dtype="<i2")

audio = audio.astype(np.float32) / 32768.0

N = len(audio)

# Fourier Transform
fft_result = np.fft.rfft(audio)

# Calculate magnitudes
magnitudes = np.abs(fft_result)

# Calculate frequency bins
frequencies = np.fft.rfftfreq(
    N, d=1 / sample_rate
)

# Find strongest frequency
peak_index = np.argmax(magnitudes)

dominant_frequency = frequencies[peak_index]

print("Audio shape:", audio.shape)
print("FFT shape:", fft_result.shape)
print("Dominant frequency:", dominant_frequency)

plt.plot(frequencies, magnitudes)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.title("Frequency Spectrum")
plt.xlim(0, 2000)
plt.grid()

plt.show()