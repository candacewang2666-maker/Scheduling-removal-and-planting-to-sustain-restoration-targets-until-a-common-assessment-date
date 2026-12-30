"""Compare consecutive annual log changes in the two grass cover series.

Use Python 3.10+ with numpy, pandas and openpyxl. Supply the original workbook
from https://doi.org/10.5061/dryad.3b78n as a command-line argument or place
it at data/priority.xlsx next to this script. Use --output for plot-level CSV.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def annual_changes(frame):
    """Compute the signs without fitting a time scale or adding pseudocounts."""
    years = (2008, 2009, 2010)
    native, annual = (
        frame[[f"{name} Cover {year}" for year in years]].to_numpy(float)
        for name in ("Native", "Annual")
    )
    for cover in (native, annual):
        if not np.isfinite(cover).all() or ((cover < 0) | (cover > 100)).any():
            raise ValueError("Cover must be a finite percentage in [0, 100].")

    positive = ((native > 0) & (annual > 0)).all(axis=1)
    compatible = (native + annual <= 100).all(axis=1)
    results = []
    for rule, keep in (("compatible", positive & compatible), ("scaled", positive)):
        u, v = native[keep], annual[keep]
        if rule == "scaled":
            factor = np.maximum(1, (u + v) / 100)
            u, v = u / factor, v / factor

        # The log second difference has the sign of x_2008*x_2010 - x_2009**2.
        # Treat products within 1e-9 squared percentage points of zero as ties.
        du, dv = (x[:, 0] * x[:, 2] - x[:, 1] ** 2 for x in (u, v))
        opposite = (du * dv < 0) & (np.abs(du) > 1e-9) & (np.abs(dv) > 1e-9)
        results.append(pd.DataFrame({
            "Plot": frame.index[keep],
            "cover_rule": rule,
            "native_second_diff": np.diff(np.log(u / 100), n=2, axis=1).ravel(),
            "exotic_second_diff": np.diff(np.log(v / 100), n=2, axis=1).ravel(),
            "opposite_sign": opposite.astype(int),
        }))
    return pd.concat(results, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", nargs="?", type=Path,
                        default=Path(__file__).resolve().parent / "data" / "priority.xlsx")
    parser.add_argument("--output", type=Path, help="New CSV file for plot-level results")
    args = parser.parse_args()
    plots = pd.read_excel(args.workbook, sheet_name="AllData")
    if plots["Plot"].isna().any():
        raise ValueError("Missing plot identifier.")
    plots = plots.set_index("Plot", verify_integrity=True).sort_index()
    counts = plots["Trt"].value_counts().to_dict()
    if len(plots) != 69 or counts != {"C": 18, "NP": 32, "P": 19}:
        raise ValueError(f"Unexpected plot counts in the Dryad workbook: {counts}")
    treatment = plots.loc[plots["Trt"].isin(["NP", "P"])]
    results = annual_changes(treatment)
    for rule, group in results.groupby("cover_rule"):
        print(f"{rule}: {group['opposite_sign'].sum()}/{len(group)} opposite signs")
    if args.output:
        results.to_csv(args.output, index=False, mode="x")


if __name__ == "__main__":
    main()
