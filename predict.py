

import json
from pathlib import Path

from utils import estimate_price

from constants import MODEL_FILE


def load_model_parameters(filename=MODEL_FILE):
    if not Path(filename).exists():
        return 0.0, 0.0

    with open(filename) as file:
        parameters = json.load(file)

    try:
        theta0 = float(parameters["theta0"])
        theta1 = float(parameters["theta1"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("model file must contain numeric theta0 and theta1") from error

    return theta0, theta1


def predict_price(mileage, theta0, theta1):
    return estimate_price(mileage, theta0, theta1)


if __name__ == "__main__":
    theta0, theta1 = load_model_parameters()

    while True:
        try:
            raw_mileage = input("Enter mileage (km), or 'q' to quit: ").strip()
        except EOFError:
            print()
            break

        if raw_mileage.lower() in {"q", "quit"}:
            break

        try:
            mileage = float(raw_mileage.replace(",", ""))
            if mileage < 0:
                raise ValueError("mileage cannot be negative")
        except ValueError as error:
            print(f"Invalid mileage: {error}")
            continue

        price = predict_price(mileage, theta0, theta1)
        print(f"Estimated price: {price:.2f}")
