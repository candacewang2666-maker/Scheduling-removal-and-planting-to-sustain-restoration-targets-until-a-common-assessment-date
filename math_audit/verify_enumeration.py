"""Re-enumerate the current base case at two resolutions and compare classifications."""

import argparse
import csv
from pathlib import Path

from joint_control import BASE_ECOLOGY, ROOT
from joint_control_decision import feasible_pairs, minimum, windows
from joint_control_timing import comparison


def compare(grid, dt):
    entries = comparison(grid, dt, BASE_ECOLOGY, horizons=(5, 10, 20))
    results = {}
    for (_, origin, horizon), records in entries.items():
        assert len(records) == len({record[0] for record in records}) == 4900
        qualifying = {row[0] for row in records if row[4]}
        best = min((row for row in records if row[4]), key=lambda row: (row[2], row[0]), default=None)
        results[origin, horizon] = qualifying, None if best is None else (best[0], best[2])
    t, w = windows(entries, "none")
    qualifying = feasible_pairs(t, w)["both"]
    best = minimum(qualifying, t)
    results["both", 10] = qualifying, None if best is None else (best, t[best][2])
    for origin in ("project_date", "last_action"):
        assert results[origin, 20][0] <= results[origin, 10][0] <= results[origin, 5][0]
    assert results["both", 10][0] <= results["last_action", 10][0]
    return results


def check_archived_counts(coarse):
    with (ROOT / "joint_control_timing.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if
                (row["grid"], row["invader_loss"], row["adverse_radius"], row["exposure"])
                == ("16", "0.3", "0.0", "none")]
    assert len(rows) == 6
    for row in rows:
        qualifying, best = coarse[row["followup_origin"], int(row["horizon"])]
        assert len(qualifying) == int(row["n_pass_all_steps"])
        if best:
            assert best[0] == (row["all_step_mowing"], row["all_step_planting"])
            assert abs(best[1] - float(row["all_step_burden"])) < 1e-10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coarse = compare(16, .125)
    check_archived_counts(coarse)
    fine = compare(32, .0625)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("origin", "horizon", "coarse_passed", "fine_passed",
                         "fine_added", "fine_lost", "coarse_mowing", "coarse_planting",
                         "coarse_J", "fine_mowing", "fine_planting", "fine_J"))
        for (origin, horizon), (initial, best) in sorted(coarse.items()):
            refined, fine_best = fine[origin, horizon]
            print(origin, horizon, len(initial), len(refined),
                  "added", sorted(refined - initial), "lost", sorted(initial - refined),
                  "optima", best, fine_best, flush=True)
            details = [(*choice[0], choice[1]) if choice else ("", "", "")
                       for choice in (best, fine_best)]
            writer.writerow((origin, horizon, len(initial), len(refined),
                             len(refined - initial), len(initial - refined), *details[0], *details[1]))


if __name__ == "__main__":
    main()
