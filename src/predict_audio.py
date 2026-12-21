from pathlib import Path
import joblib
import librosa

from preprocessing import fix_audio_length
from mfcc import extract_mfcc_features


MODEL_PATH = (
    Path(__file__).resolve().parent.parent
    / "checkpoints" / "svc_model.joblib"
)


class SoundPredictor:

    def __init__(self):

        artifact = joblib.load(MODEL_PATH)

        self.model = artifact["model"]
        self.scaler = artifact["scaler"]
        self.label_mapping = artifact["label_mapping"]

    def predict(self, audio_path):

        audio, sr = librosa.load(
            audio_path,
            sr=16000,
            mono=True
        )

        audio = fix_audio_length(audio)

        features = extract_mfcc_features(audio, sr)

        features = features.reshape(1, -1)

        features = self.scaler.transform(features)

        prediction = self.model.predict(features)[0]

        return self.label_mapping[prediction]


if __name__ == "__main__":

    predictor = SoundPredictor()

    audio_path = input("Enter audio file path: ").strip('"')

    result = predictor.predict(audio_path)

    print("Predicted sound:", result)