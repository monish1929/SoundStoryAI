import math
import wave
import struct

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

# Convert to PCM (pulse code modulation) numerical representation of wave
pcm_audio = []

for value in audio:
    pcm_audio.append(int(value * 32767))

# Write WAV file
with wave.open("tone.wav", "wb") as file:

    file.setnchannels(1)
    file.setsampwidth(2)
    file.setframerate(sample_rate)

    for value in pcm_audio:
        binary = struct.pack("<h", value)
        file.writeframesraw(binary)

print("WAV file created successfully!")