import logging
import pandas as pd

# Write a log of everything the pipeline does
logging.basicConfig(
    filename='logs/etl.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s'
)

EMP_FILE = 'data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv'
ATT_FILE = 'data/raw/attendance_raw.csv'

# Every spelling we found, mapped to the 5 correct labels
STATUS_MAP = {
    'present': 'Present',
    'wfh': 'WFH',
    'work from home': 'WFH',
    'sick leave': 'Sick Leave',
    'sick': 'Sick Leave',
    'casual leave': 'Casual Leave',
    'absent': 'Absent',
}


def extract():
    """EXTRACT: read the raw files. We never change the raw files."""
    emp = pd.read_csv(EMP_FILE)
    att = pd.read_csv(ATT_FILE)
    logging.info('Extracted %d employees and %d attendance rows', len(emp), len(att))
    return emp, att


def transform_employees(emp):
    """TRANSFORM employees: drop useless columns, add helpful columns."""
    emp = emp.copy()

    # 1. Drop the 3 columns that have only one value
    emp = emp.drop(columns=['EmployeeCount', 'Over18', 'StandardHours'])

    # 2. Safety: one row per employee
    emp = emp.drop_duplicates(subset='EmployeeNumber')

    # 3. Turn Yes/No into 1/0 so we can calculate rates easily
    emp['AttritionFlag'] = (emp['Attrition'] == 'Yes').astype(int)
    emp['OverTimeFlag'] = (emp['OverTime'] == 'Yes').astype(int)

    # 4. Group years at company into bands
    emp['TenureBand'] = pd.cut(
        emp['YearsAtCompany'],
        bins=[-1, 1, 3, 5, 10, 100],
        labels=['0-1', '2-3', '4-5', '6-10', '10+']
    ).astype(str)

    # 5. Group monthly income into 4 equal-sized bands
    emp['IncomeBand'] = pd.qcut(
        emp['MonthlyIncome'], 4,
        labels=['Q1 Low', 'Q2', 'Q3', 'Q4 High']
    ).astype(str)

    logging.info('Employees cleaned: %d rows, %d columns', len(emp), emp.shape[1])
    return emp


def transform_attendance(att):
    """TRANSFORM attendance: fix duplicates, dates, labels and missing hours."""
    att = att.copy()

    # ---- Count the problems BEFORE cleaning ----
    before = {
        'rows': len(att),
        'duplicate rows': int(att.duplicated().sum()),
        'dd/mm/yyyy dates': int(att['Date'].str.contains('/').sum()),
        'distinct status labels': int(att['Status'].nunique()),
        'missing hours': int(att['HoursWorked'].isna().sum()),
    }

    # Fix 1: remove exact duplicate rows
    att = att.drop_duplicates()

    # Fix 2: dates. Try yyyy-mm-dd first, then dd/mm/yyyy for the rest.
    # We give the exact format so 05/01/2026 is never read as May 1.
    date_iso = pd.to_datetime(att['Date'], format='%Y-%m-%d', errors='coerce')
    date_dmy = pd.to_datetime(att['Date'], format='%d/%m/%Y', errors='coerce')
    att['Date'] = date_iso.fillna(date_dmy)

    # Fix 3: status labels. Remove spaces, make lowercase, map to 5 labels.
    att['Status'] = att['Status'].str.strip().str.lower().map(STATUS_MAP)

    # Fix 4: missing hours. Flag them, then fill with the median for that status.
    att['HoursImputedFlag'] = att['HoursWorked'].isna().astype(int)
    median_by_status = att.groupby('Status')['HoursWorked'].transform('median')
    att['HoursWorked'] = att['HoursWorked'].fillna(median_by_status)

    # ---- Count AFTER cleaning ----
    after = {
        'rows': len(att),
        'duplicate rows': int(att.duplicated().sum()),
        'unreadable dates': int(att['Date'].isna().sum()),
        'distinct status labels': int(att['Status'].nunique()),
        'unknown status labels': int(att['Status'].isna().sum()),
        'missing hours': int(att['HoursWorked'].isna().sum()),
        'hours filled and flagged': int(att['HoursImputedFlag'].sum()),
    }

    logging.info('Attendance before: %s', before)
    logging.info('Attendance after: %s', after)
    return att, before, after


def show(title, numbers):
    print(title)
    for name, value in numbers.items():
        print(f'   {name}: {value:,}')


if __name__ == '__main__':
    emp_raw, att_raw = extract()

    emp = transform_employees(emp_raw)
    att, before, after = transform_attendance(att_raw)

    print('=== EMPLOYEES ===')
    print(f'Before: {emp_raw.shape[0]:,} rows, {emp_raw.shape[1]} columns')
    print(f'After:  {emp.shape[0]:,} rows, {emp.shape[1]} columns')
    print()
    show('=== ATTENDANCE: BEFORE CLEANING ===', before)
    print()
    show('=== ATTENDANCE: AFTER CLEANING ===', after)
    print()
    print('Date range:', att['Date'].min().date(), 'to', att['Date'].max().date())
    print('Status labels now:', sorted(att['Status'].unique()))
    print()
    print(att.head())

    # Stop loudly if cleaning did not work
    if after['unreadable dates'] or after['unknown status labels'] or after['missing hours']:
        raise ValueError('Cleaning problem. Check the numbers above.')

    # Save the cleaned files (Day 4 will load them into MySQL)
    emp.to_csv('data/processed/employees_clean.csv', index=False)
    att.to_csv('data/processed/attendance_clean.csv', index=False)
    logging.info('Saved cleaned files to data/processed')
    print('\nSaved cleaned files to data/processed')