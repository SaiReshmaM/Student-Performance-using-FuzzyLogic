import pandas as pd
import numpy as np

N = 500  

np.random.seed(42)  

student_ids = [f"S{str(i+1).zfill(5)}" for i in range(N)]

study_hours = np.random.normal(loc=10, scale=4, size=N)   
study_hours = np.clip(study_hours, 0, 20)
attendance = np.random.normal(loc=80, scale=10, size=N)   
attendance = np.clip(attendance, 40, 100)
ability = np.random.normal(loc=60, scale=15, size=N)
ability = np.clip(ability, 0, 100)

# Previous grades influenced by ability + attendance + study hours
previous_grades = (
    0.5 * ability +
    0.3 * attendance +
    0.2 * (study_hours * 5)  
) / (0.5 + 0.3 + 0.2)

previous_grades += np.random.normal(loc=0, scale=5, size=N)
previous_grades = np.clip(previous_grades, 0, 100)

participation_prob = np.clip((study_hours - 5) / 15, 0, 1)
participation = np.where(np.random.rand(N) < participation_prob, "Yes", "No")

performance_score = (
    0.4 * previous_grades +
    0.3 * attendance +
    0.3 * (study_hours * 5)
) / (0.4 + 0.3 + 0.3)

performance_score += np.random.normal(loc=0, scale=3, size=N)
performance_score = np.clip(performance_score, 0, 100)
passed = np.where(performance_score >= 50, "Yes", "No")

df = pd.DataFrame({
    "Student ID": student_ids,
    "Study Hours per Week": study_hours.round(1),
    "Attendance Rate": attendance.round(1),
    "Previous Grades": previous_grades.round(1),
    "Participation in Extracurricular Activities": participation,
    "Passed": passed
})

print(df.head())
print("\nValue counts for Passed:\n", df["Passed"].value_counts())

output_file = "student_custom.csv"
df.to_csv(output_file, index=False)
print(f"\n Saved custom dataset to: {output_file}")