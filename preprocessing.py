import pandas as pd
import numpy as np

df=pd.read_csv("students_data.csv")
print(df)

print(df.head())
print(df.tail())

print(df.isnull().sum())
print(df.duplicated().sum())
df=df.drop_duplicates()
print(df.shape)

# outliers detection using IQR method

columns = ['Attendance','Study_hours','Previous_marks','Assignment_scores','Final_marks']

for col in columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
    print("\nColumn:", col)
    print('Q1:', Q1)
    print('Q3:', Q3)
    print('IQR:', IQR)
    print('Lower Bound:', lower_bound)
    print('Upper Bound:', upper_bound)
    print('Number of Outliers:', len(outliers))

#handling outliers usin IQR capping method
feature_columns = ['Attendance','Study_hours','Previous_marks','Assignment_scores']

for col in feature_columns:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)
    print("\nColumn:", col)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("\nMedian:", df[col].median())

df.to_csv("cleaned_students_data.csv",index=False)
print("\nCleaned dataset saved as cleaned_students_data.csv")