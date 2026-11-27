import pandas as pd
import numpy as np  

print("Students Prediction System")

#generate 100 student  ids
Student_id = np.arange(1, 101)

#generate attendance percentage
Attendance=np.random.randint(50,101,100)

print("Student IDs")
print(Student_id)

print("Attendance Percentage")
print(Attendance)

Study_hours=np.round(np.random.uniform(1, 8, 100), 1)

print("Study Hours")
print(Study_hours)

Previous_marks=np.random.randint(35,96,100)

print("Previous Marks")
print(Previous_marks)

Assignment_scores=np.random.randint(30,101,100)

print("Assignment Scores")
print(Assignment_scores)

# generate  final examination marks based on attendance, study hours, previous marks and assignment scores
Final_marks=(0.20 * Attendance +
    2.5 * Study_hours +
    0.40 * Previous_marks +
    0.15 * Assignment_scores +
    np.random.normal(0, 5, 100)
)

Final_marks=np.clip(Final_marks, 0, 100)
Final_marks=np.round(Final_marks).astype(int)
print("Final Marks")
print(Final_marks)

data={
    "Student_ID": Student_id,
    "Attendance": Attendance,
    "Study_hours": Study_hours,
    "Previous_marks": Previous_marks,
    "Assignment_scores": Assignment_scores,
    "Final_marks": Final_marks
}

df=pd.DataFrame(data)
print(df)

df.to_csv("students_data.csv", index=False)
print("dataset created successfully and saved as students_data.csv")