"""Pair baseline schedules by window and by model on the original numerical grid."""
import csv
from pathlib import Path
import numpy as np
from joint_control_timing import BASE_ECOLOGY, DEADLINE, SLOT, end_times, follow, well_mixed
from joint_control_frontier import INVADER_MAX, NATIVE_MIN

ROOT = Path(__file__).parent
DT = 0.125
H = 10

def evaluate(spatial):
    options = {} if spatial else {"geometry": well_mixed}
    advance, groups, _ = end_times(16 if spatial else 1, DT, BASE_ECOLOGY, **options)
    output = {}
    for slot, (pairs, initial) in groups.items():
        lag = DEADLINE - SLOT * slot
        offset = round(lag / DT)
        length = round(H / DT)
        for start in range(0, len(pairs), 160):
            span = slice(start, start + 160)
            path = follow(initial[span], advance, DT, offset + length, 0)
            margins = []
            for index in (0, offset):
                window = path[:, index:index + length + 1]
                margins.append(np.minimum(window[:, :, 0].min(axis=1)-NATIVE_MIN,
                                          INVADER_MAX-window[:, :, 1].max(axis=1)))
            exceed = path[:, :, 1] > INVADER_MAX
            first = np.where(exceed.any(axis=1), DT*exceed.argmax(axis=1), np.nan)
            for pair, w, t, breach in zip(pairs[span], *margins, first, strict=True):
                output[pair] = (lag, w, t, breach)
    return output

if __name__ == "__main__":
    models = [evaluate(spatial) for spatial in (False, True)]
    assert len(models[0]) == 4900 and models[0].keys() == models[1].keys()
    with (ROOT / "window_pairing.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("m","b","lead","hom_W_margin","hom_T_margin","space_W_margin",
                         "space_T_margin","space_first_v_above_after_W"))
        for pair in sorted(models[0]):
            lag, w, t, first = models[1][pair]
            writer.writerow((*pair, lag, *models[0][pair][1:3], w, t, first))
