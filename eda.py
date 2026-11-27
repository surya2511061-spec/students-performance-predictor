import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv("cleaned_students_data.csv")

#hoistogram 
plt.hist(df['Final_marks'], bins=10, edgecolor='black')

plt.xlabel("Final marks")
plt.ylabel("Number of students")
plt.title("Distribution of Final Marks")
plt.show()      


#box plot
plt.boxplot(df['Final_marks'])
plt.ylabel("Final marks")
plt.title("Box Plot of Final Marks")
plt.show()

#scatter plot
plt.scatter(df['Study_hours'],df['Final_marks'])
plt.xlabel("Study Hours")
plt.ylabel("Final Marks")
plt.title("Scatter Plot of Study Hours vs Final Marks")
plt.show()
#correlation heatmap

correlation=df[["Study_hours","Attendance","Previous_marks","Assignment_scores","Final_marks"]].corr()
sns.heatmap(correlation,annot=True,cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()