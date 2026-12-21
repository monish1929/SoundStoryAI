from pathlib import Path
import joblib

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from train_knn import load_dataset, split_dataset
from dataset import load_metadata


MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "checkpoints"
)


if __name__ == "__main__":

    X, y, folds = load_dataset()

    (
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    ) = split_dataset(X, y, folds)

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    model = SVC(kernel="rbf",C=10,gamma=0.01)

    model.fit(X_train, y_train)

    df = load_metadata()

    label_mapping = dict(zip(df["target"], df["category"]))

    artifact = {"model": model,"scaler": scaler,"label_mapping": label_mapping}

    MODEL_DIR.mkdir(parents=True,exist_ok=True)

    model_path = MODEL_DIR / "svc_model.joblib"

    joblib.dump(artifact, model_path)

    print("Model saved successfully!")

    print("Model path:", model_path)

    print("Total classes:", len(label_mapping))

    print(
        f"Model size: "
        f"{model_path.stat().st_size / 1024:.2f} KB"
    )