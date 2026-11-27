import pandas as pd

df=pd.read_csv("cleaned_students_data.csv")

#feature variable selection
X = df[['Study_hours', 'Attendance', 'Previous_marks', 'Assignment_scores']]

#target variable selection
y = df['Final_marks']

print("Feature Variables (X):")
print(X.head()) 

print("\nTarget Variable (y):")
print(y.head())

print("\nFeature Variables Shape:", X.shape)
print("Target Variable Shape:", y.shape)


from sklearn.model_selection import train_test_split

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("Training target:", y_train.shape)
print("Testing target:", y_test.shape)

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)
print("Model trained successfully.")


#predicting the target variable for the test set
y_pred = model.predict(X_test)  

print("Predictions for the test set:")
print(y_pred)

print("\nActual values for the test set:")
print(y_test.values)

import sklearn.metrics
from sklearn.metrics import r2_score
from sklearn.metrics import mean_absolute_error

# Calculate evaluation metrics
mse = sklearn.metrics.mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("R-squared (R2):", r2)   

# =================================
# MODEL COMPARISON
# =================================


from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import pandas as pd

# Create models
models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=42),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )
}

results = []

# Train and evaluate models
for name, model in models.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "R2 Score": r2
    })

# Display comparison
comparison = pd.DataFrame(results)

print("\nMODEL COMPARISON:")
print(comparison)


from sklearn.model_selection import cross_val_score

# Create Linear Regression model
lr_model = LinearRegression()

# Perform 5-fold cross-validation
scores = cross_val_score(
    lr_model,
    X,
    y,
    cv=5,
    scoring='r2'
)

print("\nCROSS VALIDATION RESULTS:")
print("Individual R2 Scores:", scores)
print("Average R2 Score:", scores.mean())



from sklearn.model_selection import cross_val_score
import pandas as pd

# Compare all three algorithms using cross-validation

cv_results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=5,
        scoring='r2'
    )

    cv_results.append({
        "Model": name,
        "Average R2": scores.mean(),
        "Standard Deviation": scores.std()
    })

# Display results
cv_comparison = pd.DataFrame(cv_results)

print("\nCROSS-VALIDATION MODEL COMPARISON:")
print(cv_comparison)




from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

# Create Ridge Regression model
ridge_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0)
)

# Perform 5-fold cross-validation
ridge_scores = cross_val_score(
    ridge_model,
    X,
    y,
    cv=5,
    scoring='r2'
)

print("\nRIDGE REGRESSION RESULTS:")
print("Individual Scores:", ridge_scores)
print("Average R2 Score:", ridge_scores.mean())
print("Standard Deviation:", ridge_scores.std())


from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

# Create Ridge pipeline
ridge_pipeline = make_pipeline(
    StandardScaler(),
    Ridge()
)

# Different alpha values
parameters = {
    'ridge__alpha': [0.01, 0.1, 1, 10, 100]
}

# Hyperparameter tuning
grid_search = GridSearchCV(
    ridge_pipeline,
    parameters,
    cv=5,
    scoring='r2'
)

# Train and search
grid_search.fit(X_train, y_train)

# Display best results
print("Best Alpha:", grid_search.best_params_)
print("Best Cross Validation R2:", grid_search.best_score_)


from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Get the best Ridge model
best_model = grid_search.best_estimator_

# Predict using test data
ridge_predictions = best_model.predict(X_test)

# Calculate evaluation metrics
ridge_mae = mean_absolute_error(
    y_test, ridge_predictions
)

ridge_mse = mean_squared_error(
    y_test, ridge_predictions
)

ridge_r2 = r2_score(
    y_test, ridge_predictions
)

# Display results
print("\nTUNED RIDGE MODEL EVALUATION:")

print("MAE:", ridge_mae)
print("MSE:", ridge_mse)
print("R2 Score:", ridge_r2)


import joblib

# Retrain the selected model using the full dataset
final_model = grid_search.best_estimator_

final_model.fit(X, y)

# Save the model and feature names
model_data = {
    "model": final_model,
    "feature_names": list(X.columns)
}

joblib.dump(
    model_data,
    "student_performance_model.pkl"
)

print("\nModel saved successfully!")


import matplotlib.pyplot as plt

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted Values")

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.show()



import matplotlib.pyplot as plt

residuals = y_test - y_pred

plt.scatter(y_pred, residuals)

plt.axhline(y=0, color='red', linestyle='--')

plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")

plt.show()

print("Model Features:", X.columns.tolist())