from pathlib import Path
import pandas as pd

raw_dir = Path("data/raw")
files = list(raw_dir.glob("*"))
print("Files in data/raw:", [f.name for f in files])

for path in files:
    if path.suffix.lower() == ".xlsx":
        xl = pd.ExcelFile(path)
        print(f"\nWorkbook: {path.name} | Sheets: {xl.sheet_names}")
        for sheet in xl.sheet_names:
            df = xl.parse(sheet, nrows=5)
            print(f"  Sheet '{sheet}' columns:", list(df.columns))
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="ISO-8859-1", nrows=5)
        print(f"\nCSV: {path.name} | Columns:", list(df.columns))