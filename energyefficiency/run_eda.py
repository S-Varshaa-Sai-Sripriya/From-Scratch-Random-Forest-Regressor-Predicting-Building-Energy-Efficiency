"""Entrypoint to run EDA from repository root (energyefficiency package)."""
from energyefficiency.data.ingest import download_dataset, load_dataset
from energyefficiency.eda.eda import run_eda
from pathlib import Path


def main():
    p = download_dataset(dest_dir="data")
    df = load_dataset(p)
    out = run_eda(df)
    print(f"EDA artifacts written to: {out}")


if __name__ == "__main__":
    main()
