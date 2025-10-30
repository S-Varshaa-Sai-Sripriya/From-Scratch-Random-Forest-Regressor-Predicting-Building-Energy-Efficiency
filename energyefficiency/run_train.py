"""Entrypoint to run training pipeline from repository root (energyefficiency package)."""
from energyefficiency.pipeline.train_pipeline import run_training


def main(**kwargs):
    """Main entry that accepts keyword args forwarded from the CLI.

    Example kwargs: n_estimators, max_depth, min_samples_split, max_features, target, out_dir, test_size, random_state
    """
    metrics = run_training(**kwargs)
    print("Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
