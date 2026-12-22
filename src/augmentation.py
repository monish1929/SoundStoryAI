import random


def augment_spectrograms(X):

    X = X.clone()

    batch_size, channels, height, width = X.shape

    for i in range(batch_size):

        # Frequency masking
        freq_size = random.randint(0, 6)

        freq_start = random.randint(
            0, height - freq_size
        )

        X[i, :, freq_start:freq_start + freq_size, :] = 0

        # Time masking
        time_size = random.randint(0, 30)

        time_start = random.randint(
            0, width - time_size
        )

        X[i, :, :, time_start:time_start + time_size] = 0

    return X