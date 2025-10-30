"""Exploratory Data Analysis helpers.

Produces basic descriptive stats, correlation matrix, and simple plots saved to an output directory.
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def run_eda(df: pd.DataFrame, out_dir: str = "artifacts/eda") -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # summary
    desc = df.describe()
    desc.to_csv(out / "describe.csv")

    # correlations
    corr = df.corr()
    corr.to_csv(out / "correlation.csv")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation")
    plt.tight_layout()
    plt.savefig(out / "correlation_heatmap.png")
    plt.close()

    # histograms for features
    df.hist(bins=20, figsize=(12, 8))
    plt.tight_layout()
    plt.savefig(out / "histograms.png")
    plt.close()

    # pairplot for first 6 columns (may be slow)
    try:
        sns.pairplot(df.iloc[:, :6])
        plt.savefig(out / "pairplot.png")
        plt.close()
    except Exception:
        # pairplot might be heavy; skip on failure
        pass

    return out


if __name__ == "__main__":
    import sys
    p = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/ENB2012_data.xlsx")
    import pandas as pd
    df = pd.read_excel(p)
    run_eda(df)
