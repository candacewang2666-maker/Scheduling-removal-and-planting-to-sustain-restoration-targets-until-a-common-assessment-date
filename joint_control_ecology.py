"""Re-enumerate schedules under perturbations of three ecological response rates."""

import csv
from dataclasses import replace
from math import comb

import numpy as np

from joint_control import ACTIVE, BASE_ECOLOGY, ROOT, SLOTS, simulate
from joint_control_frontier import INVADER_MAX, NATIVE_MIN
from post_control_mechanism import resident_and_growth

SCENARIOS = (
    ("base", BASE_ECOLOGY),
    ("weaker_removal", replace(BASE_ECOLOGY, removal=.15)),
    ("stronger_removal", replace(BASE_ECOLOGY, removal=.25)),
    ("lower_establishment", replace(BASE_ECOLOGY, planting=.30)),
    ("higher_establishment", replace(BASE_ECOLOGY, planting=.50)),
    ("lower_native_loss", replace(BASE_ECOLOGY, native_loss=.45)),
    ("higher_native_loss", replace(BASE_ECOLOGY, native_loss=.55)),
)


def main():
    with (ROOT/"joint_control_exit_growth.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("native_loss", "mean_resident_density", "residual", "rare_invader_growth"))
        for loss in sorted({case.native_loss for _, case in SCENARIOS}):
            native, residual, growth = resident_and_growth(loss)
            writer.writerow((loss, native.mean(), residual, growth))
    with (
        (ROOT/"joint_control_ecology.csv").open("w", newline="") as file,
        (ROOT/"joint_control_ecology_grid.csv").open("w", newline="") as check,
    ):
        out = csv.writer(file)
        out.writerow(("scenario", "native_loss", "planting_establishment", "removal_effect",
                      "incoming", "parallel_cap", "feasible_n", "minimum_burden", "mowing", "planting",
                      "native_only_criterion_n", "invader_only_criterion_n",
                      "largest_minimum_native", "smallest_peak_invader"))
        checked_out = csv.writer(check)
        checked_out.writerow(("scenario", "refined_candidates", "max_density_difference",
                              "changed_feasibility_checks"))
        for label, ecology in SCENARIOS:
            print(f"开始生态参数情景 {label}：{ecology}", flush=True)
            schedules, burden, followup = simulate(16, .125, ecology=ecology)
            assert len(schedules) == comb(SLOTS, ACTIVE)**2
            overlap = np.array([sum(a == b == "1" for a, b in zip(m, p, strict=True))
                                for m, p in schedules])
            checked = set()
            for pressure, states in followup.items():
                minimum, maximum = states[:, :, 0].min(1), states[:, :, 1].max(1)
                native_ok, invader_ok = minimum >= NATIVE_MIN, maximum <= INVADER_MAX
                qualifies = native_ok & invader_ok
                counts = []
                for cap in range(ACTIVE+1):
                    allowed = overlap <= cap
                    choices = np.flatnonzero(qualifies & allowed)
                    constraints = (int((native_ok & allowed).sum()), int((invader_ok & allowed).sum()),
                                   minimum[allowed].max(), maximum[allowed].min())
                    counts.append(len(choices))
                    base = (label, ecology.native_loss, ecology.planting, ecology.removal,
                            pressure, cap, len(choices))
                    if not len(choices):
                        out.writerow((*base, "", "", "", *constraints))
                        continue
                    best = choices[np.argmin(burden[choices])]
                    checked.add(schedules[best])
                    out.writerow((*base, burden[best], *schedules[best], *constraints))
                print(f"{label} ｜外来输入 {pressure:.3f} ｜k=0 到 4 的可行数 {counts}", flush=True)
            file.flush()
            if checked:
                pairs, _, fine = simulate(32, .0625, checked, ecology)
                original = [schedules.index(pair) for pair in pairs]
                max_error, changes = 0, 0
                for pressure, states in fine.items():
                    prior = followup[pressure][original]
                    max_error = max(max_error, float(np.max(np.abs(states-prior))))
                    a = (prior[:, :, 0].min(1) >= NATIVE_MIN) & (prior[:, :, 1].max(1) <= INVADER_MAX)
                    b = (states[:, :, 0].min(1) >= NATIVE_MIN) & (states[:, :, 1].max(1) <= INVADER_MAX)
                    changes += int(np.count_nonzero(a != b))
                checked_out.writerow((label, len(pairs), max_error, changes))
                print(f"{label} ｜加密 {len(pairs)} 个代表日程 ｜{changes} 处达标判定变化", flush=True)
            else:
                checked_out.writerow((label, 0, "", ""))
            check.flush()


if __name__ == "__main__":
    main()
