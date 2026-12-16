import pandas as pd
import os

os.makedirs("images", exist_ok=True)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import(
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import numpy as np
from sklearn.inspection import permutation_importance
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.model_selection import cross_val_score
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
import joblib
df=pd.read_csv("house_price_regression_dataset.csv")
print(df.head())
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.columns)
print(df.describe())
corr=df.corr(numeric_only=True)
print(corr["House_Price"].sort_values(ascending=False))
# correlation heatmap
plt.figure(figsize=(10,7))
sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("feature correlation distribution")
plt.tight_layout()
plt.show()
#Target distribution
plt.figure(figsize=(8,5))
sns.histplot(
    df["House_Price"],
    kde=True
)
plt.title("histogram distribution")
plt.xlabel("House price")
plt.show()
plt.figure(figsize=(9,5))
sns.boxplot(
    x=df["House_Price"]
)
plt.title("house price outlier detection")
plt.xlabel("House price")
plt.show()
# outliers
Q1=df["House_Price"].quantile(0.25)
Q3=df["House_Price"].quantile(0.75)
IQR=Q3-Q1
lower=Q1-1.5*IQR
upper=Q3+1.5*IQR
outliers=df[
    (df["House_Price"]<lower)|
    (df["House_Price"]>upper)
]
print(Q1)
print(Q3)
print(IQR)
print("outliers:",outliers)
print("lower bound:",lower)
print("upper bound:",upper)
print("number of outiers:",len(outliers))
# separate features and target
x=df.drop("House_Price",axis=1)
y=df["House_Price"]
print("feature shape:",x.shape)
print("target shape",y.shape)
print(x.columns.tolist())
print("\n target")
print(y.head())
#Split Dataset
X_train,X_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)
print("x_train:",X_train)
print("x_test:",X_test)
print("y_train:",y_train)
print("y_test:",y_test)
# model trainin
model=LinearRegression()
model.fit(X_train,y_train)
# prediction
y_pre=model.predict(X_test)
print(" first 10 actual prices")
print(y_test.head(10).values)
print("\n first 10 predicted prices")
print(y_pre)
# model Evaluation
mae=mean_absolute_error(y_test,y_pre)
mse=mean_squared_error(y_test,y_pre)
rmse=np.sqrt(mse)
r2=r2_score(y_test,y_pre)
print("model evaluation")
print("--------------------")
print("MAE:",mae)
print("MSE:",mse)
print("RMSE:",rmse)
print("r2_score:",r2)
# calculate Residuals
residuals=y_test-y_pre
print("Mean Residual:", residuals.mean())
print("Standard Deviation:", residuals.std())
print("Minimum Residual:", residuals.min())
print("Maximum Residual:", residuals.max())
# residual plot
plt.figure(figsize=(9, 5))

plt.scatter(y_pre, residuals, alpha=0.6)

plt.axhline(
    y=0,
    color="red",
    linestyle="--"
)

plt.xlabel("Predicted House Prices")
plt.ylabel("Residuals")

plt.title("Residual Plot - Linear Regression")

plt.show()
# Residual distribution

plt.figure(figsize=(9, 5))

sns.histplot(
    residuals,
    kde=True
)

plt.title("Residual Distribution")
plt.xlabel("Residual Values")

plt.show()
# coefficents
coefficients = pd.DataFrame({
    "Feature": x.columns,
    "Coefficient": model.coef_
})

coefficients = coefficients.sort_values(
    by="Coefficient",
    ascending=False
)

print("Model Intercept:", model.intercept_)
print(coefficients)
# Feature Importance

result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="r2"
)

importance = pd.DataFrame({
    "Feature": x.columns,
    "Importance": result.importances_mean
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)
# Visualize your feature importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Permutation Feature Importance")
plt.xlabel("Decrease in R2 Score")
plt.ylabel("Features")
plt.grid(axis="x", alpha=0.3)

plt.show()
# Detecting Multicollinearity
plt.figure(figsize=(10, 7))

sns.heatmap(
    x.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.show()
# Calculate VIF
vif_data = pd.DataFrame()

vif_data["Feature"] = x.columns

vif_data["VIF"] = [
    variance_inflation_factor(x.values, i)
    for i in range(x.shape[1])
]

print(vif_data.sort_values(by="VIF", ascending=False))

# Feature Engineering

df["House_Age"] = 2026 - df["Year_Built"]

df["Total_Rooms"] = (
    df["Num_Bedrooms"] + df["Num_Bathrooms"]
)

df["Space_Per_Bedroom"] = (
    df["Square_Footage"] / df["Num_Bedrooms"]
)

print(df[[
    "Year_Built",
    "House_Age",
    "Total_Rooms",
    "Space_Per_Bedroom"
]].head())
# Model A: Original features
X_original = df[[
    "Square_Footage",
    "Num_Bedrooms",
    "Num_Bathrooms",
    "Year_Built",
    "Lot_Size",
    "Garage_Size",
    "Neighborhood_Quality"
]]

# Model B: Original + engineered features
X_engineered = df.drop("House_Price", axis=1)

y = df["House_Price"]

# Same split for both models
X_train_A, X_test_A, y_train, y_test = train_test_split(
    X_original, y, test_size=0.20, random_state=42
)

X_train_B, X_test_B, _, _ = train_test_split(
    X_engineered, y, test_size=0.20, random_state=42
)
model_A = LinearRegression()
model_A.fit(X_train_A, y_train)

model_B = LinearRegression()
model_B.fit(X_train_B, y_train)

pred_A = model_A.predict(X_test_A)
pred_B = model_B.predict(X_test_B)
def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)


evaluate_model("Original Model", y_test, pred_A)

evaluate_model("Engineered Model", y_test, pred_B)
# Original model
train_pred_A = model_A.predict(X_train_A)
test_pred_A = model_A.predict(X_test_A)

print("ORIGINAL MODEL")
print("Training R2:", r2_score(y_train, train_pred_A))
print("Testing R2:", r2_score(y_test, test_pred_A))


# Engineered model
train_pred_B = model_B.predict(X_train_B)
test_pred_B = model_B.predict(X_test_B)

print("\nENGINEERED MODEL")
print("Training R2:", r2_score(y_train, train_pred_B))
print("Testing R2:", r2_score(y_test, test_pred_B))
cv_model = LinearRegression()

scores = cross_val_score(
    cv_model,
    X_original,
    y,
    cv=5,
    scoring="r2"
)

print("Cross Validation Scores:", scores)

print("Mean R2:", scores.mean())

print("Standard Deviation:", scores.std())
# Build baseline model
baseline = DummyRegressor(strategy="mean")

# Train
baseline.fit(X_train_A, y_train)

# Predict
baseline_pred = baseline.predict(X_test_A)

# Evaluate
print("BASELINE MODEL")
print("MAE:", mean_absolute_error(y_test, baseline_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, baseline_pred)))
print("R2:", r2_score(y_test, baseline_pred))
# Ridge Regression
ridge_model = make_pipeline(
    StandardScaler(),
    Ridge(alpha=1.0)
)

ridge_model.fit(X_train_A, y_train)
ridge_pred = ridge_model.predict(X_test_A)


# Lasso Regression
lasso_model = make_pipeline(
    StandardScaler(),
    Lasso(alpha=1.0, max_iter=10000)
)

lasso_model.fit(X_train_A, y_train)
lasso_pred = lasso_model.predict(X_test_A)


# Evaluation function
def evaluate(name, actual, predicted):
    print("\n", name)
    print("MAE:", mean_absolute_error(actual, predicted))
    print("RMSE:", np.sqrt(mean_squared_error(actual, predicted)))
    print("R2:", r2_score(actual, predicted))


evaluate("Ridge Regression", y_test, ridge_pred)
evaluate("Lasso Regression", y_test, lasso_pred)
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

param_grid = {
    "model__alpha": [0.001, 0.01, 0.1, 1, 10, 100, 1000]
}

grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

grid.fit(X_train_A, y_train)

print("Best Alpha:", grid.best_params_)
print("Best CV R2:", grid.best_score_)

best_ridge = grid.best_estimator_

ridge_tuned_pred = best_ridge.predict(X_test_A)

print("Test R2:", r2_score(y_test, ridge_tuned_pred))
print("Test MAE:", mean_absolute_error(y_test, ridge_tuned_pred))
# decision tree regressor

tree_model = DecisionTreeRegressor(
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

tree_model.fit(X_train_A, y_train)

tree_pred = tree_model.predict(X_test_A)

print("Decision Tree Results")
print("MAE:", mean_absolute_error(y_test, tree_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, tree_pred)))
print("R2:", r2_score(y_test, tree_pred))
tree_train_pred = tree_model.predict(X_train_A)

print("Training R2:", r2_score(y_train, tree_train_pred))
print("Testing R2:", r2_score(y_test, tree_pred))
# random forest regressor
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_model.fit(X_train_A, y_train)

rf_pred = rf_model.predict(X_test_A)

print("Random Forest Results")
print("MAE:", mean_absolute_error(y_test, rf_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, rf_pred)))
print("R2:", r2_score(y_test, rf_pred))
gb_model = GradientBoostingRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)

gb_model.fit(X_train_A, y_train)

gb_pred = gb_model.predict(X_test_A)

print("Gradient Boosting Results")
print("MAE:", mean_absolute_error(y_test, gb_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, gb_pred)))
print("R2:", r2_score(y_test, gb_pred))
# Model comparision
results = {
    "Linear Regression": {
        "MAE": 8174.5836,
        "RMSE": 10071.4844,
        "R2": 0.9984264
    },
    "Ridge": {
        "MAE": 8241.5869,
        "RMSE": 10123.2895,
        "R2": 0.9984101
    },
    "Lasso": {
        "MAE": 8174.7484,
        "RMSE": 10071.5718,
        "R2": 0.9984263
    },
    "Decision Tree": {
        "MAE": 28595.6910,
        "RMSE": 35731.5269,
        "R2": 0.9801929
    },
    "Random Forest": {
        "MAE": 16386.8808,
        "RMSE": 20279.1896,
        "R2": 0.9936200
    },
    "Gradient Boosting": {
        "MAE": 12305.2176,
        "RMSE": 14998.8532,
        "R2": 0.9965099
    }
}

comparison = pd.DataFrame(results).T

print(comparison.sort_values(by="MAE"))
# random forest importance 
importance = pd.DataFrame({
    "Feature": X_train_A.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)
# visualize rondom forest importance
plt.figure(figsize=(10, 6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Features")

plt.show()
perm = permutation_importance(
    rf_model,
    X_test_A,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="r2"
)

perm_df = pd.DataFrame({
    "Feature": X_test_A.columns,
    "Permutation_Importance": perm.importances_mean
})

perm_df = perm_df.sort_values(
    by="Permutation_Importance",
    ascending=False
)

print(perm_df)
comparison_importance = importance.merge(
    perm_df,
    on="Feature"
)

print(comparison_importance.sort_values(
    by="Permutation_Importance",
    ascending=False
))
# Experiment
X_selected = X_train_A.drop(
    "Neighborhood_Quality",
    axis=1
)

X_test_selected = X_test_A.drop(
    "Neighborhood_Quality",
    axis=1
)
rf_selected = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_selected.fit(X_selected, y_train)

selected_pred = rf_selected.predict(X_test_selected)

print("Feature Selected Model")
print("MAE:", mean_absolute_error(y_test, selected_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, selected_pred)))
print("R2:", r2_score(y_test, selected_pred))
rf_all = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

rf_selected_cv = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

scores_all = cross_val_score(
    rf_all,
    X_train_A,
    y_train,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

scores_selected = cross_val_score(
    rf_selected_cv,
    X_selected,
    y_train,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

print("All Features CV R2:", scores_all)
print("All Features Mean:", scores_all.mean())

print("Selected Features CV R2:", scores_selected)
print("Selected Features Mean:", scores_selected.mean())
final_model = LinearRegression()

final_model.fit(X_train_A, y_train)

final_pred = final_model.predict(X_test_A)
import joblib
from sklearn.linear_model import LinearRegression

# 1. Build final model
final_model = LinearRegression()

# 2. Train model
final_model.fit(X_train_A, y_train)

# 3. Save model
joblib.dump(final_model, "house_price_model.pkl")

print("Model saved successfully!")

# 4. Load model
loaded_model = joblib.load("house_price_model.pkl")

print("Model loaded successfully!")

# 5. Make predictions
predictions = loaded_model.predict(X_test_A)

print("First 5 predictions:")
print(predictions[:5])
# predict new house
new_house = pd.DataFrame([{
    "Square_Footage": 2000,
    "Num_Bedrooms": 3,
    "Num_Bathrooms": 2,
    "Year_Built": 2015,
    "Lot_Size": 5000,
    "Garage_Size": 2,
    "Neighborhood_Quality": 7
}])

prediction = loaded_model.predict(new_house)

print("Predicted House Price:", prediction[0])
print(df.describe().T)
print("Square Footage range:")
print("Minimum:", df["Square_Footage"].min())
print("Maximum:", df["Square_Footage"].max())

print("House Price range:")
print("Minimum:", df["House_Price"].min())
print("Maximum:", df["House_Price"].max())
print("Training columns:")
print(X_train_A.columns.tolist())

print("\nTraining first row:")
print(X_train_A.head(1))

print("\nNew house columns:")
print(new_house.columns.tolist())

print("\nNew house data:")
print(new_house)

print("\nModel coefficients:")
print(final_model.coef_)

print("\nModel intercept:")
print(final_model.intercept_)
print("Manual prediction calculation:")

manual_prediction = (
    final_model.intercept_
    + sum(new_house.iloc[0] * final_model.coef_)
)

print("Manual prediction:", manual_prediction)

print("\nModel prediction:")
print(final_model.predict(new_house))

print("\nPrediction using loaded model:")
print(loaded_model.predict(new_house))
print("New house data types:")
print(new_house.dtypes)

print("\nNew house values:")
print(new_house.iloc[0].to_dict())
contributions = pd.DataFrame({
    "Feature": new_house.columns,
    "Value": new_house.iloc[0].values,
    "Coefficient": final_model.coef_
})

contributions["Contribution"] = (
    contributions["Value"] * contributions["Coefficient"]
)

print(contributions)
print("\nIntercept:", final_model.intercept_)
print("Total prediction:", 
      contributions["Contribution"].sum() + final_model.intercept_)
print(df["Lot_Size"].describe())

print("\nFirst 10 Lot_Size values:")
print(df["Lot_Size"].head(10))

print("\nCorrelation with House Price:")
print(df[["Lot_Size", "House_Price"]].corr())
print(df["Lot_Size"].describe().to_string())

print("\nFive smallest values:")
print(df["Lot_Size"].nsmallest(5))

print("\nFive largest values:")
print(df["Lot_Size"].nlargest(5))
new_house = pd.DataFrame([{
    "Square_Footage": 2000,
    "Num_Bedrooms": 3,
    "Num_Bathrooms": 2,
    "Year_Built": 2015,
    "Lot_Size": 3.5,
    "Garage_Size": 2,
    "Neighborhood_Quality": 7
}])

prediction = loaded_model.predict(new_house)

print("Predicted House Price:", prediction[0])
# Check input ranges
for column in X_train_A.columns:
    minimum = X_train_A[column].min()
    maximum = X_train_A[column].max()

    value = new_house[column].iloc[0]

    if value < minimum or value > maximum:
        print(f"Warning: {column} is outside training range!")

    else:
        print(f"{column}: Valid")
def predict_house_price(model, house_data, training_data):

    # Check feature names
    if list(house_data.columns) != list(training_data.columns):
        raise ValueError("Feature names or order do not match!")

    # Check input ranges
    for column in training_data.columns:

        minimum = training_data[column].min()
        maximum = training_data[column].max()

        value = house_data[column].iloc[0]

        if value < minimum or value > maximum:
            raise ValueError(
                f"{column} is outside the training range!"
            )

    # Make prediction
    prediction = model.predict(house_data)

    return prediction[0]
predicted_price = predict_house_price(
    loaded_model,
    new_house,
    X_train_A
)

print("Predicted House Price:", predicted_price)
# 1. Load dataset
df = pd.read_csv("house_price_regression_dataset.csv")

# 2. Separate features and target
X = df.drop("House_Price", axis=1)
y = df["House_Price"]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Build Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

# 5. Train Pipeline
pipeline.fit(X_train, y_train)

# 6. Predictions
y_pred = pipeline.predict(X_test)

# 7. Evaluation
print("PIPELINE MODEL PERFORMANCE")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2:", r2_score(y_test, y_pred))
# Save the complete pipeline
joblib.dump(pipeline, "house_price_pipeline.pkl")

print("Pipeline saved successfully!")

# Load the complete pipeline
loaded_pipeline = joblib.load("house_price_pipeline.pkl")

print("Pipeline loaded successfully!")

# Make predictions using loaded pipeline
new_predictions = loaded_pipeline.predict(X_test)

print("First 5 predictions:")
print(new_predictions[:5])
