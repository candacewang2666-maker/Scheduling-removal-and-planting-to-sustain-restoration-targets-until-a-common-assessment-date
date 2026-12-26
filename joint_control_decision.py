"""Apply both inspection requirements to the same equal-budget schedules."""

import csv

from joint_control import BASE_ECOLOGY, ROOT
from joint_control_timing import DEADLINE, comparison

HORIZON = 10
EARLY_SYNC = ("11110000", "11110000")
LATE_SYNC = ("00001111", "00001111")


def windows(entries, exposure):
    calendar = {row[0]: row for row in entries[(exposure, "project_date", HORIZON)]}
    withdrawal = {row[0]: row for row in entries[(exposure, "last_action", HORIZON)]}
    if calendar.keys() != withdrawal.keys() or any(
            row[1:3] != withdrawal[pair][1:3] for pair, row in calendar.items()):
        raise ValueError("Both windows must use the same schedules, last-action dates and objective.")
    return calendar, withdrawal


def feasible_pairs(calendar, withdrawal):
    return {
        "project_date": {pair for pair, record in calendar.items() if record[4]},
        "last_action": {pair for pair, record in withdrawal.items() if record[4]},
        "both": {pair for pair, record in calendar.items() if record[4] and withdrawal[pair][4]},
    }


def minimum(pairs, calendar):
    return min(pairs, key=lambda pair: (calendar[pair][2], pair), default=None)


def strategy_rows(grid, exposure, labels, calendar, withdrawal):
    for label, pair in labels.items():
        if pair is None:
            continue
        t, w = calendar[pair], withdrawal[pair]
        yield (grid, exposure, label, *pair, t[1], t[2], t[4], w[4], t[4] and w[4],
               "" if w[4] else w[7], w[8])


def main():
    coarse = comparison(16, .125, BASE_ECOLOGY, pressure=True, horizons=(HORIZON,))
    summaries, strategies = [], []
    by_exposure = {}
    for exposure in ("none", "from_last_action", "from_project_date"):
        calendar, withdrawal = windows(coarse, exposure)
        qualifying = feasible_pairs(calendar, withdrawal)
        labels = {"early_sync": EARLY_SYNC, "late_sync": LATE_SYNC}
        for requirement, pairs in qualifying.items():
            winner = minimum(pairs, calendar)
            labels[f"optimal_{requirement}"] = winner
            selected = ("", "", "", "") if winner is None else (*winner, *calendar[winner][1:3])
            summaries.append((exposure, requirement, len(calendar), len(pairs), *selected))
        by_exposure[exposure] = labels
        strategies.extend(strategy_rows(16, exposure, labels, calendar, withdrawal))

    candidates = set().union(*(set(labels.values()) for labels in by_exposure.values())) - {None}
    fine = comparison(32, .0625, BASE_ECOLOGY, sorted(candidates), pressure=True, horizons=(HORIZON,))
    for exposure, labels in by_exposure.items():
        calendar, withdrawal = windows(fine, exposure)
        rows = list(strategy_rows(32, exposure, labels, calendar, withdrawal))
        for row in rows:
            prior = next(record for record in strategies if record[1:3] == row[1:3])
            if row[7:10] != prior[7:10]:
                raise ValueError(f"Representative pass/fail classifications changed on refinement: {row[1:3]}")
        strategies.extend(rows)
    with (ROOT / "joint_control_decision_summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("exposure", "requirement", "n_candidates", "n_feasible",
                         "mowing", "planting", "last_action", "burden"))
        writer.writerows(summaries)
    with (ROOT / "joint_control_decision_strategies.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("grid", "exposure", "strategy", "mowing", "planting", "last_action",
                         "burden", "pass_project_date", "pass_last_action", "pass_both",
                         "failure_delay_after_last_action", "failure_cause_after_last_action"))
        writer.writerows(strategies)
    for exposure, requirement, _, count, m, b, _, burden in summaries:
        print(f"{exposure:18s} {requirement:12s} feasible={count:4d} best={m}/{b} J={burden}", flush=True)


if __name__ == "__main__":
    main()
