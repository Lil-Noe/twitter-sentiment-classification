# src/tsc/models/glove/predict_glove.py

import argparse
import pickle
from tsc.models.glove.data import load_glove_test_data

from tsc.utils.paths import GLOVE
from tsc.utils.helpers import create_csv_submission

def main():

    # Argument parser to choose model type
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["logreg", "rf", "svm"], default="rf")
    args = parser.parse_args()

    # Load test data
    X_test = load_glove_test_data()

    # Load the appropriate model
    model_path = GLOVE / "saved_models" / f"glove_{args.model}_model.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"The model '{args.model}' does not exist.\n"      )

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    # Make predictions
    preds = model.predict(X_test)
    create_csv_submission(range(len(preds)), preds, "predictions.csv")


if __name__ == "__main__":
    main()
