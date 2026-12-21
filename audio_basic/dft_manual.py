import math

def dft(audio):

    N = len(audio)
    magnitudes = []

    for k in range(N):

        real = 0
        imag = 0

        for n in range(N):

            angle = 2 * math.pi * k * n / N

            real += audio[n] * math.cos(angle)
            imag -= audio[n] * math.sin(angle)

        magnitude = math.sqrt(
            real * real + imag * imag
        )

        magnitudes.append(magnitude)

    return magnitudes


audio = [0, 1, 0, -1]

result = dft(audio)

print([round(x, 5) for x in result])