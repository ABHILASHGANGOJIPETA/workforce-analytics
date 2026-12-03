import numpy as np
import pandas as pd

rng = np.random.default_rng(42)   # fixed seed: same data every run
emp = pd.read_csv('data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv')
days = pd.bdate_range('2026-01-01', '2026-03-31')   # weekdays only

# One row per employee per working day
df = pd.MultiIndex.from_product(
    [emp['EmployeeNumber'].values, days],
    names=['EmployeeNumber', 'Date']).to_frame(index=False)

statuses = ['Present', 'WFH', 'Sick Leave', 'Casual Leave', 'Absent']
df['Status'] = rng.choice(statuses, size=len(df), p=[0.80, 0.10, 0.04, 0.04, 0.02])

# More WFH on Mondays and Fridays
mask = (df['Date'].dt.dayofweek.isin([0, 4])
        & (df['Status'] == 'Present')
        & (rng.random(len(df)) < 0.15))
df.loc[mask, 'Status'] = 'WFH'

# Hours worked (0 on leave days)
working = df['Status'].isin(['Present', 'WFH'])
df['HoursWorked'] = np.where(working, np.round(rng.normal(8.3, 0.9, len(df)), 1), 0.0)

# ---- Add realistic mess ----
df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')

# 1) Mixed date formats: 10 percent as dd/mm/yyyy
idx = rng.choice(len(df), int(len(df) * 0.10), replace=False)
df.loc[idx, 'Date'] = pd.to_datetime(df.loc[idx, 'Date']).dt.strftime('%d/%m/%Y')

# 2) Inconsistent labels and extra spaces
messy = {'WFH': ['wfh', 'Work From Home', 'WFH '],
         'Present': ['present', 'Present '],
         'Sick Leave': ['SICK', 'sick leave']}
for clean, variants in messy.items():
    pick = df.index[df['Status'] == clean]
    pick = rng.choice(pick, int(len(pick) * 0.05), replace=False)
    df.loc[pick, 'Status'] = rng.choice(variants, size=len(pick))

# 3) Missing hours on about 1 percent of working days
miss = rng.choice(df.index[working], int(working.sum() * 0.01), replace=False)
df.loc[miss, 'HoursWorked'] = np.nan

# 4) Duplicate rows (0.5 percent)
df = pd.concat([df, df.sample(frac=0.005, random_state=1)], ignore_index=True)

df.to_csv('data/raw/attendance_raw.csv', index=False)
print('Saved attendance_raw.csv with shape', df.shape)