print("Hello! My DR Detection Project has started.")
print("I am learning Python step by step.")
project_name = "Diabetic Retinopathy Detection"
total_grades = 5

print(project_name)
print(total_grades)

grade = 2

if grade == 0:
    print("No DR detected")
else:
    print("DR grade is", grade)

def show_grade(grade):
    print("Predicted grade:", grade)

show_grade(2)
show_grade(4)