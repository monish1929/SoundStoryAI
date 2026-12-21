import wave
import numpy as np
import matplotlib.pyplot as plt

with wave.open("tone.wav", "rb") as file:

    sample_rate = file.getframerate()
    total_frames = file.getnframes()

    binary_data = file.readframes(total_frames)

# Binary data to PCM integers
pcm_audio = np.frombuffer(binary_data, dtype="<i2")

# PCM integers to floating-point audio
audio = pcm_audio.astype(np.float32) / 32768.0

# Generate time values
t = np.arange(len(audio)) / sample_rate

print("Shape:", audio.shape)
print("Data type:", audio.dtype)
print("Maximum:", np.max(audio))
print("Minimum:", np.min(audio))

plt.plot(t[:160], audio[:160])

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("Waveform from WAV file")
plt.grid()

plt.show()