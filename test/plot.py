import argparse
import pathlib
import sys
from typing import List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_style("whitegrid")

REQUIRED_COLUMNS = ["Rank", "Iteration", "Starttime", "Endtime"]


def read_latency_csv(filename: pathlib.Path) -> pd.DataFrame:
        if not filename.exists():
                raise FileNotFoundError(f"Latency CSV not found: {filename}")
        if not filename.is_file():
                raise ValueError(f"Latency CSV path is not a file: {filename}")

        with filename.open("r", encoding="utf8") as handle:
                first_line = handle.readline().strip()
        header = [column.strip() for column in first_line.split(",")] if first_line else []
        if header != REQUIRED_COLUMNS:
                raise ValueError(
                        f"Expected CSV header {','.join(REQUIRED_COLUMNS)}, got {first_line or '<empty file>'}"
                )

        try:
                df = pd.read_csv(
                        filename,
                        dtype={
                                "Rank": np.int64,
                                "Iteration": np.int64,
                                "Starttime": np.float64,
                                "Endtime": np.float64,
                        },
                )
        except pd.errors.EmptyDataError as exc:
                raise ValueError(f"Latency CSV has no data: {filename}") from exc
        except Exception as exc:
                raise ValueError(f"Could not parse latency CSV {filename}: {exc}") from exc

        if df.empty:
                raise ValueError(f"Latency CSV contains no data rows: {filename}")
        if df[REQUIRED_COLUMNS].isna().any().any():
                raise ValueError(f"Latency CSV contains missing values: {filename}")
        return df


def plot_dir(dirname: str):
        base = pathlib.Path(dirname)
        if not base.is_dir():
                raise FileNotFoundError(f"Result directory not found: {dirname}")
        files = sorted(
                f for f in base.glob("*.csv") if not f.name.split("-")[0].isdigit()
        )
        if not files:
                raise FileNotFoundError(f"No latency CSV files found in {dirname}")

        fig, axes = plt.subplots(len(files), 2, figsize=(18, 6 * len(files)), squeeze=False)
        for f, row in zip(files, axes):
                main(f, row)
        fig.subplots_adjust(left=0.1, right=0.9, top=0.95, bottom=0.05)
        output_path = base / "figure.png"
        fig.savefig(output_path, dpi=300)
        plt.close(fig)
        return output_path


def main(filename: str, ax):
        path = pathlib.Path(filename)
        q = 0.95
        df = read_latency_csv(path)
        df["Latency"] = (df["Endtime"] - df["Starttime"]) * 1e6

        lower = df["Latency"].quantile(float(format(1 - q, ".2f")))
        upper = df["Latency"].quantile(q)
        q95 = df[(df["Latency"] <= upper) & (df["Latency"] >= lower)].copy()
        if q95.empty:
                q95 = df.copy()
        q95["Avg Latency"] = q95["Latency"].rolling(window=1000, min_periods=1).mean()

        sns.violinplot(
                data=q95,
                x="Rank",
                y="Latency",
                ax=ax[0],
        )
        name = path.stem
        ax[0].set_title(f"Violin plot: {name}")
        ax[0].legend(loc="upper left")
        ax[0].set_xlabel("Rank")
        ax[0].set_ylabel("Latency")

        sns.lineplot(
                data=q95,
                x="Iteration",
                y="Avg Latency",
                hue="Rank",
                lw=1,
                err_style="band",
                errorbar="sd",
                ax=ax[1],
        )
        ax[1].set_title(f"Average Latency per iteration: {name}")
        ax[1].legend(loc="upper left")
        ax[1].set_xlabel("Iteration")
        ax[1].set_ylabel("Average Latency")


def build_arg_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Plot canonical latency CSV output.")
        parser.add_argument("filename", help="Canonical latency CSV file")
        parser.add_argument("--output", help="Optional path where the rendered figure is saved")
        return parser


def cli_main(argv: Optional[Sequence[str]] = None) -> int:
        args = build_arg_parser().parse_args(argv)
        try:
                fig, axes = plt.subplots(1, 2, figsize=(18, 6))
                main(args.filename, axes)
                if args.output:
                        fig.savefig(args.output, dpi=300)
                else:
                        plt.show()
                plt.close(fig)
        except Exception as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
        return 0


if __name__ == "__main__":
        raise SystemExit(cli_main())
