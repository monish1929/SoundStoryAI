import math

amplitude = 1.0
frequency = 440
sample_rate = 16000
duration = 1

total_samples = sample_rate * duration

audio = []

for i in range(total_samples):

    t = i / sample_rate

    value = amplitude * math.sin(
        2 * math.pi * frequency * t
    )

    audio.append(value)

print("Total samples:", len(audio))
print("First 10 samples:", audio[:10])
print("Maximum amplitude:", max(audio))
print("Minimum amplitude:", min(audio))