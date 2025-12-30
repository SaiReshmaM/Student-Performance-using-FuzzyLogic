import pandas as pd
from fuzzy_model import predict_performance

input_file = "student_data_preprocessed.csv"
df = pd.read_csv(input_file)

print(" Loaded preprocessed data:", input_file)
print("Rows:", len(df))
fuzzy_scores = []
fuzzy_labels = []

for _, row in df.iterrows():
    att = row["Attendance Rate"]      # 0–100
    internal = row["internal_30"]     # 0–30
    assign = row["assignment_10"]     # 0–10

    score, label = predict_performance(att, internal, assign)
    fuzzy_scores.append(score)
    fuzzy_labels.append(label)

df["Fuzzy_Score"] = fuzzy_scores
df["Fuzzy_Label"] = fuzzy_labels

def compute_true_score(row):
    internal_norm = row["internal_30"] * (100.0 / 30.0)   # 0–30 -> 0–100
    assign_norm = row["assignment_10"] * 10.0             # 0–10 -> 0–100
    attendance = row["Attendance Rate"]                   # already 0–100

    # weights: 0.4 internal, 0.3 attendance, 0.3 assignment
    return (
        0.4 * internal_norm +
        0.3 * attendance +
        0.3 * assign_norm
    )

df["True_Score"] = df.apply(compute_true_score, axis=1)

def map_true_performance(x):
    if x < 40:
        return "Poor"
    elif x < 70:
        return "Average"
    else:
        return "Good"

df["True_Performance"] = df["True_Score"].apply(map_true_performance)

print("\n True_Performance value counts:")
print(df["True_Performance"].value_counts())
perf_acc = (df["Fuzzy_Label"] == df["True_Performance"]).mean() * 100.0
print(f"\n 3-Class Performance Accuracy (Fuzzy_Label vs True_Performance): {perf_acc:.2f}%\n")

print("Confusion Matrix (True_Performance vs Fuzzy_Label):")
print(pd.crosstab(df["True_Performance"], df["Fuzzy_Label"]))
print()

df["True_Pass"] = df["Passed"]  
def fuzzy_pass_from_label(label):
    return "Yes" if label in ["Average", "Good"] else "No"

df["Fuzzy_Pass_Label"] = df["Fuzzy_Label"].apply(fuzzy_pass_from_label)

pass_acc = (df["Fuzzy_Pass_Label"] == df["True_Pass"]).mean() * 100.0
print(f" Pass/Fail Accuracy (Fuzzy_Pass_Label vs Passed): {pass_acc:.2f}%\n")

print("Confusion Matrix (True_Pass vs Fuzzy_Pass_Label):")
print(pd.crosstab(df["True_Pass"], df["Fuzzy_Pass_Label"]))

output_file = "student_fuzzy_results_full.csv"
df.to_csv(output_file, index=False)
print("\n Results saved to:", output_file)
