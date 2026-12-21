import math

frequency = 440
sample_rate = 16000
duration = 1

audio = []

for i in range(sample_rate * duration):
    t = i / sample_rate

    value = math.sin(
        2 * math.pi * frequency * t
    )

    audio.append(value)

pcm_audio = []

for value in audio:
    pcm_value = int(value * 32767)
    pcm_audio.append(pcm_value)

print("Float samples:", audio[:5])
print("PCM samples:", pcm_audio[:5])

print("Total samples:", len(pcm_audio))
print("Maximum:", max(pcm_audio))
print("Minimum:", min(pcm_audio))

print("Audio data size:", len(pcm_audio) * 2, "bytes")