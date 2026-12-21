import wave
import struct

with wave.open("tone.wav", "rb") as file:

    channels = file.getnchannels()
    sample_rate = file.getframerate()
    sample_width = file.getsampwidth()
    total_frames = file.getnframes()

    duration = total_frames / sample_rate

    binary_data = file.readframes(total_frames)

print("Channels:", channels)
print("Sample rate:", sample_rate)
print("Bit depth:", sample_width * 8)
print("Total frames:", total_frames)
print("Duration:", duration)
print("Data size:", len(binary_data))

# Convert binary data into integers
pcm_audio = []

for i in range(0, len(binary_data), 2):

    sample = binary_data[i:i+2]

    value = struct.unpack("<h", sample)[0]

    pcm_audio.append(value)

print("First 5 PCM samples:", pcm_audio[:5])