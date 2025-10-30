"""Simple CLI for energyefficiency package.

Provides two commands:
- eda : runs exploratory data analysis
- train : runs the training pipeline

Usage (from project root):
    python -m energyefficiency.cli eda
    python -m energyefficiency.cli train
"""
import argparse
import sys


def _run_eda(args):
    from energyefficiency.run_eda import main as run_eda
    run_eda()


def _run_train(args):
    from energyefficiency.run_train import main as run_train
    # gather args and forward to the train main
    kwargs = dict(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        max_features=(None if args.max_features == 0 else args.max_features),
        test_size=args.test_size,
        target=args.target,
        out_dir=args.out_dir,
        random_state=args.random_state,
    )
    run_train(**kwargs)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(prog="energyefficiency")
    sub = parser.add_subparsers(dest="cmd")
    sub_eda = sub.add_parser("eda", help="Run exploratory data analysis")
    sub_eda.set_defaults(func=_run_eda)

    sub_train = sub.add_parser("train", help="Run training pipeline")
    sub_train.add_argument("--n-estimators", dest="n_estimators", type=int, default=10, help="Number of trees in the Random Forest")
    sub_train.add_argument("--max-depth", dest="max_depth", type=int, default=8, help="Max depth for each decision tree")
    sub_train.add_argument("--min-samples-split", dest="min_samples_split", type=int, default=4, help="Minimum samples to split a node")
    sub_train.add_argument("--max-features", dest="max_features", type=int, default=0, help="Number of features to sample per split (0 => auto) ")
    sub_train.add_argument("--test-size", dest="test_size", type=float, default=0.2, help="Test set fraction")
    sub_train.add_argument("--target", dest="target", type=str, default="Heating_Load", help="Target column: Heating_Load or Cooling_Load")
    sub_train.add_argument("--out-dir", dest="out_dir", type=str, default="artifacts/run", help="Output directory for artifacts")
    sub_train.add_argument("--random-state", dest="random_state", type=int, default=42, help="Random seed")
    sub_train.set_defaults(func=_run_train)

    ns = parser.parse_args(argv)
    if not hasattr(ns, "func"):
        parser.print_help()
        return 1
    ns.func(ns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
