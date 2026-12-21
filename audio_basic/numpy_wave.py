import numpy as np
import matplotlib.pyplot as plt

frequency = 440
sample_rate = 16000
duration = 1

t = np.arange(sample_rate * duration) / sample_rate

audio = np.sin(2 * np.pi * frequency * t)

print("Shape:", audio.shape)
print("Data type:", audio.dtype)
print("First 5 samples:", audio[:5])

plt.plot(t[:160], audio[:160])

plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.title("440 Hz Sound Wave")
plt.grid()

plt.show()