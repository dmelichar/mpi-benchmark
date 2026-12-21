import argparse
import pathlib
from typing import Callable, Dict, Tuple

import numpy as np


def _save_distribution(
        values: np.ndarray,
        nproc: int,
        name: str,
        m2m: bool,
        savedir: str,
) -> Tuple[np.ndarray, str]:
        values = np.asarray(values, dtype=np.uintp)
        if m2m:
                values = values.reshape(nproc, nproc)
        else:
                values = values.reshape(1, nproc)

        output_dir = pathlib.Path(savedir if savedir else ".")
        output_dir.mkdir(parents=True, exist_ok=True)
        filename = output_dir / f"{nproc}{'-m2m' if m2m else ''}-{name}.csv"
        np.savetxt(str(filename), values, delimiter=",", fmt="%d")
        return values, str(filename)


def _m2m_shape(nproc: int, m2m: bool):
        return (nproc, nproc) if m2m else nproc


def equal(nproc: int, val: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        values = np.full(_m2m_shape(nproc, m2m), val, dtype=np.uintp)
        return _save_distribution(values, nproc, "equal", m2m, savedir)


def normal(nproc: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        values = np.abs(np.random.normal(10, 15, _m2m_shape(nproc, m2m))).astype(np.uintp)
        return _save_distribution(values, nproc, "normal", m2m, savedir)


def exponential(nproc: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        values = np.random.exponential(50, _m2m_shape(nproc, m2m)).astype(np.uintp)
        return _save_distribution(values, nproc, "exponential", m2m, savedir)


def increasing(nproc: int, avg: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        base = np.floor((2 * avg * (np.arange(nproc) + 1)) / nproc).astype(np.uintp)
        values = np.tile(base, (nproc, 1)) if m2m else base
        return _save_distribution(values, nproc, "increasing", m2m, savedir)


def decreasing(nproc: int, avg: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        base = (np.floor((2 * avg * (nproc - np.arange(nproc))) / nproc) + 1).astype(np.uintp)
        values = np.tile(base, (nproc, 1)) if m2m else base
        return _save_distribution(values, nproc, "decreasing", m2m, savedir)


def zipfian(nproc: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        values = np.random.zipf(2, _m2m_shape(nproc, m2m)).astype(np.uintp)
        return _save_distribution(values, nproc, "zipfian", m2m, savedir)


def uniform(nproc: int, avg: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        if avg < 1:
                raise ValueError("avg must be positive for uniform distribution")
        np.random.seed(seed)
        values = np.random.randint(1, max(2, 2 * avg), size=_m2m_shape(nproc, m2m)).astype(np.uintp)
        return _save_distribution(values, nproc, "uniform", m2m, savedir)


def bucket(nproc: int, avg: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        if avg < 2:
                raise ValueError("avg must be at least 2 for bucket distribution")
        np.random.seed(seed)
        values = (avg // 2) + np.random.randint(1, avg, size=_m2m_shape(nproc, m2m)).astype(np.uintp)
        return _save_distribution(values, nproc, "bucket", m2m, savedir)


def spikes(nproc: int, avg: int, rho: float = 2, m2m: bool = False, savedir: str = ".", seed: int = 42):
        if rho <= 1:
                raise ValueError("rho must be greater than 1 for spikes distribution")
        np.random.seed(seed)
        values = np.random.choice(
                [rho * avg, 1],
                size=_m2m_shape(nproc, m2m),
                p=[1 / rho, 1 - 1 / rho],
        ).astype(np.uintp)
        return _save_distribution(values, nproc, "spikes", m2m, savedir)


def alternating(nproc: int, avg: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        base = np.array(
                [avg + avg // 2 if i % 2 == 0 else avg - avg // 2 for i in range(nproc)],
                dtype=np.uintp,
        )
        values = np.tile(base, (nproc, 1)) if m2m else base
        return _save_distribution(values, nproc, "alternating", m2m, savedir)


def two_blocks(nproc: int, avg: int, m2m: bool = False, savedir: str = ".", seed: int = 42):
        np.random.seed(seed)
        base = np.zeros(nproc, dtype=np.uintp)
        base[0] = avg
        base[-1] = avg
        values = np.tile(base, (nproc, 1)) if m2m else base
        return _save_distribution(values, nproc, "two_blocks", m2m, savedir)


GENERATORS: Dict[str, Callable[..., Tuple[np.ndarray, str]]] = {
        "equal": equal,
        "normal": normal,
        "exponential": exponential,
        "increasing": increasing,
        "decreasing": decreasing,
        "zipfian": zipfian,
        "uniform": uniform,
        "bucket": bucket,
        "spikes": spikes,
        "alternating": alternating,
        "two_blocks": two_blocks,
}

NPROC_ONLY = {"normal", "exponential", "zipfian"}
NPROC_VALUE = {"equal"}
NPROC_AVG = {"increasing", "decreasing", "uniform", "bucket", "spikes", "alternating", "two_blocks"}


def positive_int(text: str) -> int:
        value = int(text)
        if value < 1:
                raise argparse.ArgumentTypeError(f"expected a positive integer, got {text}")
        return value


def nonnegative_int(text: str) -> int:
        value = int(text)
        if value < 0:
                raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {text}")
        return value


def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="CLI for generating block sizes and data distributions")
        subparsers = parser.add_subparsers(dest="command", required=True)

        for name, generator in GENERATORS.items():
                subparser = subparsers.add_parser(name, help=(generator.__doc__ or f"Generate {name} distribution"))
                subparser.add_argument("nproc", type=positive_int, help="Number of processors")
                if name in NPROC_VALUE:
                        subparser.add_argument("val", type=nonnegative_int, help="Value to fill the array")
                elif name in NPROC_AVG:
                        subparser.add_argument("avg", type=positive_int, help="Average block size")
                if name == "spikes":
                        subparser.add_argument("--rho", type=float, default=2, help="Spike factor")
                subparser.add_argument("--m2m", action="store_true", help="Many-to-many distribution")
                subparser.add_argument("--seed", type=int, default=42, help="Random seed")
                subparser.add_argument("--savedir", type=str, default=".", help="Save file to dir")
        return parser


def main(argv=None) -> int:
        parser = build_parser()
        args = parser.parse_args(argv)
        kwargs = {
                key: value
                for key, value in vars(args).items()
                if key not in ("command", "nproc")
        }
        try:
                GENERATORS[args.command](nproc=args.nproc, **kwargs)
        except ValueError as exc:
                parser.error(str(exc))
        return 0


if __name__ == "__main__":
        raise SystemExit(main())
