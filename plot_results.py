
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv("student_fuzzy_results_full.csv")
print("Loaded:", df.shape, "rows")

perf_acc = (df["Fuzzy_Label"] == df["True_Performance"]).mean() * 100
pass_acc = (df["Fuzzy_Pass_Label"] == df["True_Pass"]).mean() * 100

plt.figure()
x = np.arange(2)
acc_values = [perf_acc, pass_acc]
labels = ["Performance (3-Class)", "Pass/Fail"]

plt.bar(x, acc_values)
plt.xticks(x, labels, rotation=15)
plt.ylabel("Accuracy (%)")
plt.title("Fuzzy Model Accuracy Comparison")

for i, v in enumerate(acc_values):
    plt.text(i, v + 1, f"{v:.1f}%", ha="center")

plt.ylim(0, 100)
plt.tight_layout()
plt.savefig("accuracy_comparison.png")
plt.show()

print(f"Saved: accuracy_comparison.png  (Perf={perf_acc:.2f}%, Pass/Fail={pass_acc:.2f}%)")

# 3. Confusion matrix – 3-class performance

conf3 = pd.crosstab(df["True_Performance"], df["Fuzzy_Label"])

plt.figure()
plt.imshow(conf3.values)
plt.title("Confusion Matrix - Performance (3-Class)")
plt.xlabel("Fuzzy Predicted Label")
plt.ylabel("True Label")
plt.xticks(range(len(conf3.columns)), conf3.columns)
plt.yticks(range(len(conf3.index)), conf3.index)

for (i, j), val in np.ndenumerate(conf3.values):
    plt.text(j, i, int(val), ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix_3class.png")
plt.show()

print("Saved: confusion_matrix_3class.png")
# 4. Confusion matrix – Pass/Fail
conf2 = pd.crosstab(df["True_Pass"], df["Fuzzy_Pass_Label"])

plt.figure()
plt.imshow(conf2.values)
plt.title("Confusion Matrix - Pass/Fail")
plt.xlabel("Fuzzy Predicted Label")
plt.ylabel("True Label")
plt.xticks(range(len(conf2.columns)), conf2.columns)
plt.yticks(range(len(conf2.index)), conf2.index)

for (i, j), val in np.ndenumerate(conf2.values):
    plt.text(j, i, int(val), ha="center", va="center")

plt.colorbar()
plt.tight_layout()
plt.savefig("confusion_matrix_passfail.png")
plt.show()

print("Saved: confusion_matrix_passfail.png")
# 5. True vs Predicted Performance distribution
true_counts = df["True_Performance"].value_counts()
pred_counts = df["Fuzzy_Label"].value_counts()

plt.figure(figsize=(8, 4))

plt.subplot(1, 2, 1)
plt.pie(true_counts.values, labels=true_counts.index, autopct="%1.1f%%")
plt.title("True Performance Distribution")

plt.subplot(1, 2, 2)
plt.pie(pred_counts.values, labels=pred_counts.index, autopct="%1.1f%%")
plt.title("Predicted Performance Distribution")

plt.tight_layout()
plt.savefig("distribution_comparison.png")
plt.show()

print("Saved: distribution_comparison.png")


