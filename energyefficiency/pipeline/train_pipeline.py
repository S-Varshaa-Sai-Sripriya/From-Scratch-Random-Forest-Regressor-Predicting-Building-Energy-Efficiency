"""Training pipeline that ties ingestion, model training and evaluation together."""
from pathlib import Path
import json
import numpy as np

from energyefficiency.data.ingest import download_dataset, load_dataset, dataset_features_targets, train_test_split
from energyefficiency.model.random_forest import RandomForestRegressor
from energyefficiency.utils.eval import mse, rmse, r2_score, plot_predictions


def run_training(
    target: str = "Heating_Load",
    out_dir: str = "artifacts/run",
    random_state: int | None = 42,
    n_estimators: int = 10,
    max_depth: int = 8,
    min_samples_split: int = 4,
    max_features: int | None = None,
    test_size: float = 0.2,
):
    """Run training with configurable hyperparameters.

    Parameters are intentionally explicit and passed through to the RandomForest
    constructor so the CLI can vary them.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ensure data
    data_path = download_dataset(dest_dir=str(Path("data")))
    df = load_dataset(data_path)
    X, y = dataset_features_targets(df, target=target)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    # model
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        max_features=max_features,
        random_state=random_state,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    metrics = {
        "mse": mse(y_test, preds),
        "rmse": rmse(y_test, preds),
        "r2": r2_score(y_test, preds),
        "n_test": int(y_test.shape[0]),
    }
    with open(out / "metrics.json", "w") as fh:
        json.dump(metrics, fh, indent=2)

    plot_predictions(y_test, preds, out / "pred_vs_true.png")

    with open(out / "model_metadata.json", "w") as fh:
        json.dump({"type": "RandomForestRegressor", "n_estimators": model.n_estimators}, fh, indent=2)

    # compute OOB MSE if available
    try:
        oob = model.oob_score(X_train, y_train)
        metrics["oob_mse"] = oob
        with open(out / "metrics.json", "w") as fh:
            json.dump(metrics, fh, indent=2)
    except Exception:
        pass

    return metrics


if __name__ == "__main__":
    m = run_training()
    print("Training completed. Metrics:\n", m)
