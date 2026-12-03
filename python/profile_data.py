import pandas as pd

emp = pd.read_csv('data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv')
att = pd.read_csv('data/raw/attendance_raw.csv')

lines = []
def say(text=''):
    print(text)
    lines.append(str(text))

say('=== EMPLOYEES (IBM dataset) ===')
say(f'Rows: {len(emp)}, Columns: {emp.shape[1]}')
say(f'Missing values: {int(emp.isna().sum().sum())}')
say(f'Duplicate employee IDs: {int(emp["EmployeeNumber"].duplicated().sum())}')
constant = [c for c in emp.columns if emp[c].nunique() == 1]
say(f'Columns with one value only (useless): {constant}')
say(f'Attrition counts: {emp["Attrition"].value_counts().to_dict()}')
say(f'Attrition rate: {(emp["Attrition"] == "Yes").mean():.1%}')
say(f'Departments: {emp["Department"].value_counts().to_dict()}')
say()

say('=== ATTENDANCE (synthetic) ===')
say(f'Rows: {len(att)}, Columns: {att.shape[1]}')
say(f'Exact duplicate rows: {int(att.duplicated().sum())}')
say('Missing values per column:')
say(att.isna().sum().to_string())
say('Status labels (look for spelling and spacing problems):')
say(att['Status'].value_counts().to_string())
slash = int(att['Date'].str.contains('/', na=False).sum())
say(f'Dates in dd/mm/yyyy format (others are yyyy-mm-dd): {slash}')
say(f'HoursWorked min / max: {att["HoursWorked"].min()} / {att["HoursWorked"].max()}')

with open('docs/data_quality_report.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print('\nReport saved to docs/data_quality_report.txt')