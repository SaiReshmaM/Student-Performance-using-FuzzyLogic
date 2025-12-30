import matplotlib.pyplot as plt
from fuzzy_model import attendance, internal_marks, assignment_score, performance

def plot_mf(var, title):
    plt.figure()
    for name, term in var.terms.items():
        plt.plot(var.universe, term.mf, label=name)
    plt.title(title)
    plt.xlabel("Value")
    plt.ylabel("Membership Degree")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

plot_mf(attendance, "Attendance Membership Functions")
plot_mf(internal_marks, "Internal Marks Membership Functions")
plot_mf(assignment_score, "Assignment Score Membership Functions")
plot_mf(performance, "Performance Membership Functions")
