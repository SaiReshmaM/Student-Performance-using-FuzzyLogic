import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl

#  1. Define fuzzy universes 
attendance = ctrl.Antecedent(np.arange(0, 101, 1), 'attendance')          # 0–100
internal_marks = ctrl.Antecedent(np.arange(0, 31, 1), 'internal_marks')   # 0–30
assignment_score = ctrl.Antecedent(np.arange(0, 11, 1), 'assignment_score')  # 0–10

performance = ctrl.Consequent(np.arange(0, 101, 1), 'performance')        # 0–100

# 2. Membership Functions 

attendance['low'] = fuzz.trimf(attendance.universe, [0, 0, 50])
attendance['medium'] = fuzz.trimf(attendance.universe, [40, 60, 80])
attendance['high'] = fuzz.trimf(attendance.universe, [70, 100, 100])

internal_marks['low'] = fuzz.trimf(internal_marks.universe, [0, 0, 12])
internal_marks['medium'] = fuzz.trimf(internal_marks.universe, [10, 18, 25])
internal_marks['high'] = fuzz.trimf(internal_marks.universe, [20, 30, 30])

assignment_score['low'] = fuzz.trimf(assignment_score.universe, [0, 0, 4])
assignment_score['medium'] = fuzz.trimf(assignment_score.universe, [3, 5, 7])
assignment_score['high'] = fuzz.trimf(assignment_score.universe, [6, 10, 10])

# Output – tuned for 3 classes: Poor / Average / Good
performance['poor'] = fuzz.trimf(performance.universe, [0, 0, 40])
performance['average'] = fuzz.trimf(performance.universe, [35, 55, 75])
performance['good'] = fuzz.trimf(performance.universe, [70, 100, 100])

#  3. Rules
rule1  = ctrl.Rule(internal_marks['high'], performance['good'])
rule2  = ctrl.Rule(internal_marks['high'] & assignment_score['high'], performance['good'])
rule3  = ctrl.Rule(attendance['high'] & internal_marks['medium'], performance['good'])
rule4  = ctrl.Rule(attendance['high'] & assignment_score['medium'], performance['good'])
rule5  = ctrl.Rule(attendance['high'] & assignment_score['high'], performance['good'])

# Average region
rule6  = ctrl.Rule(internal_marks['medium'] & assignment_score['medium'], performance['average'])
rule7  = ctrl.Rule(attendance['medium'] & internal_marks['medium'], performance['average'])
rule8  = ctrl.Rule(attendance['medium'] & assignment_score['high'], performance['average'])
rule9  = ctrl.Rule(internal_marks['medium'], performance['average'])

# Poor region
rule10 = ctrl.Rule(attendance['low'] & internal_marks['low'], performance['poor'])
rule11 = ctrl.Rule(assignment_score['low'] & internal_marks['low'], performance['poor'])
rule12 = ctrl.Rule(attendance['low'] & assignment_score['low'], performance['poor'])
rule13 = ctrl.Rule(attendance['low'] & internal_marks['medium'], performance['poor'])

control_system = ctrl.ControlSystem([
    rule1, rule2, rule3, rule4, rule5,
    rule6, rule7, rule8, rule9,
    rule10, rule11, rule12, rule13
])

def predict_performance(att, internals, assignment):
   
    # Clip values
    att = max(0, min(100, float(att)))
    internals = max(0, min(30, float(internals)))
    assignment = max(0, min(10, float(assignment)))

    sim = ctrl.ControlSystemSimulation(control_system)
    sim.input['attendance'] = att
    sim.input['internal_marks'] = internals
    sim.input['assignment_score'] = assignment

    try:
        sim.compute()
    except Exception:
        return 0.0, "Poor"

    if 'performance' not in sim.output:
        return 0.0, "Poor"

    score = sim.output['performance']

    # Crisp mapping: 3 classes
    if score < 40:
        label = "Poor"
    elif score < 70:
        label = "Average"
    else:
        label = "Good"

    return score, label


if __name__ == "__main__":
    s, l = predict_performance(80, 22, 7)
    print(f"Test: score={s:.2f}, label={l}")
