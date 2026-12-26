"""Reproduce the field table from the Dryad workbook. Requires pandas and openpyxl."""
from pathlib import Path
import hashlib
import pandas as pd

root = Path(__file__).resolve().parent
book = root / 'data' / 'priority.xlsx'
assert hashlib.md5(book.read_bytes()).hexdigest() == '5d61bea85e82d5bd3875b7210602edaa'
data = pd.read_excel(book, sheet_name='AllData').set_index('Plot', verify_integrity=True)
assert len(data) == 69
groups = data.loc[data.Trt.isin(['P', 'NP'])]
assert groups.groupby('Trt').size().to_dict() == {'NP': 32, 'P': 19}
rows = []
for year in (2008, 2009, 2010):
    column = f'Annual Cover {year}'
    assert groups[column].notna().all()
    site = groups.groupby('Trt')[column].mean()
    balanced = groups.groupby(['Species', 'Trt'])[column].mean().unstack()
    assert balanced.shape == (4, 2) and balanced.notna().all().all()
    rows.append([year, site['P'], site['NP'], site['NP']-site['P'],
                 (balanced['NP']-balanced['P']).mean()])
result = pd.DataFrame(rows, columns=['year','delayed_exotic_pct','simultaneous_pct',
                                    'difference_pp','species_balanced_difference_pp'])
result.to_csv(root/'data'/'california_cover.csv', index=False)
print(result.round(2).to_string(index=False))

# Plot-level resampling keeps the three annual measurements together.
import numpy as np
rng = np.random.default_rng(20261214)
years = [2008, 2009, 2010]
columns = [f'Annual Cover {y}' for y in years]
bootstrap = np.zeros((10000, len(years)))
sensitivity = []
for (arm, species), subset in groups.groupby(['Trt', 'Species']):
    plots = subset[columns].to_numpy()
    sampled = rng.integers(len(plots), size=(len(bootstrap), len(plots)))
    weight = len(plots) / (32 if arm == 'NP' else 19)
    bootstrap += (1 if arm == 'NP' else -1) * weight * plots[sampled].mean(axis=1)
for species in sorted(groups.Species.unique()):
    retained = groups[groups.Species != species].groupby('Trt')[columns].mean()
    difference = retained.loc['NP'] - retained.loc['P']
    for year, value in zip(years, difference):
        sensitivity.append((species, year, value))
    assert len(retained) == 2
pd.DataFrame(sensitivity, columns=['excluded_species','year','difference_pp']).to_csv(
    root/'data'/'california_leave_species_out.csv', index=False)
lo, hi = np.percentile(bootstrap, [2.5,97.5], axis=0)
intervals = result.assign(lower_pp=lo, upper_pp=hi)
intervals.to_csv(root/'data'/'california_intervals.csv', index=False)
print(intervals.round(2).to_string(index=False))
print('Leave-out ranges:',pd.DataFrame(sensitivity).groupby(1)[2].agg(['min','max']).round(2))
print('2010 minus 2008 contrast (pp):',np.percentile(bootstrap[:,2]-bootstrap[:,0],[2.5,97.5]))
