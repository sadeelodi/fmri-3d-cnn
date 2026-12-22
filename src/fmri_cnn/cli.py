"""Command-line entry points; all experiment data and outputs stay local."""
from argparse import ArgumentParser
from pathlib import Path

from .synthetic import generate_dataset
from .train import TrainConfig, run_experiment


def _training_flags(parser):
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")


def _config(args):
    return TrainConfig(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size,
                       learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                       threads=args.threads, device=args.device)


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser("demo", help="Generate and train on artificial 4D volumes")
    demo.add_argument("--work-dir", type=Path, default=Path("runs/demo"))
    demo.add_argument("--subjects", type=int, default=48)
    demo.add_argument("--side", type=int, default=24)
    demo.add_argument("--frames", type=int, default=16)
    _training_flags(demo)

    train = commands.add_parser("train", help="Train on a local approved/prepared dataset")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--reference", type=Path, required=True)
    train.add_argument("--mask", type=Path, required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--data-kind", choices=["synthetic", "authorized-local"], required=True)
    _training_flags(train)

    args = parser.parse_args(argv)
    if args.command == "demo":
        root = args.work_dir
        if root.exists() and any(root.iterdir()):
            parser.error("Demo directory is not empty; choose a fresh --work-dir.")
        data_dir = root / "data"
        manifest = generate_dataset(data_dir, args.subjects, args.side, args.frames, args.seed)
        run_experiment(manifest, data_dir / "reference.nii.gz", data_dir / "mask.nii.gz",
                       root / "results", _config(args), "synthetic")
    elif args.command == "train":
        run_experiment(args.manifest, args.reference, args.mask, args.out,
                       _config(args), args.data_kind)
