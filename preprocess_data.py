import pandas as pd

input_file = "student_custom.csv"
#input_file = "student_custom_strong.csv"


df = pd.read_csv(input_file)

print(" Loaded dataset:", input_file)
print("First 5 rows (raw):")
print(df.head(), "\n")

print(" Missing values BEFORE cleaning:")
print(df.isnull().sum(), "\n")

required_cols = [
    "Student ID",
    "Study Hours per Week",
    "Attendance Rate",
    "Previous Grades",
    "Participation in Extracurricular Activities",
    "Passed",
]
df = df[required_cols]
df.replace([" ", ""], pd.NA, inplace=True)

#  4. Handle missing numeric values 
if df["Attendance Rate"].isnull().sum() > 0:
    median_att = df["Attendance Rate"].median()
    df["Attendance Rate"] = df["Attendance Rate"].fillna(median_att)
    print(f"Filled missing 'Attendance Rate' with median: {median_att:.2f}")

if df["Previous Grades"].isnull().sum() > 0:
    median_prev = df["Previous Grades"].median()
    df["Previous Grades"] = df["Previous Grades"].fillna(median_prev)
    print(f"Filled missing 'Previous Grades' with median: {median_prev:.2f}")

if df["Study Hours per Week"].isnull().sum() > 0:
    median_hours = df["Study Hours per Week"].median()
    df["Study Hours per Week"] = df["Study Hours per Week"].fillna(median_hours)
    print(f"Filled missing 'Study Hours per Week' with median: {median_hours:.2f}")
 
before_drop = len(df)
df.dropna(inplace=True)
after_drop = len(df)
dropped = before_drop - after_drop

if dropped > 0:
    print(f"Dropped {dropped} rows that still had missing values.")

print("\n Missing values AFTER cleaning:")
print(df.isnull().sum(), "\n")

df["internal_30"] = df["Previous Grades"] * (30.0 / 100.0)

max_hours = df["Study Hours per Week"].max()
if max_hours == 0:
    df["assignment_10"] = 0
    print(" Warning: max Study Hours is 0, assignment_10 set to 0 for all.")
else:
    df["assignment_10"] = df["Study Hours per Week"] * (10.0 / max_hours)

df["Passed_Flag"] = df["Passed"].map({"Yes": 1, "No": 0})

# ---------- 8. Show preview ----------
print(" Preview of processed data:")
print(df[[
    "Student ID",
    "Study Hours per Week",
    "Attendance Rate",
    "Previous Grades",
    "internal_30",
    "assignment_10",
    "Passed",
    "Passed_Flag"
]].head(), "\n")

output_file = "student_data_preprocessed.csv"
df.to_csv(output_file, index=False)
print(f" Saved cleaned dataset to: {output_file}")
print(f"Total rows in cleaned dataset: {len(df)}")
