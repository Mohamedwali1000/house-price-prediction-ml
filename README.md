# House Price Prediction Using Machine Learning

## Project Overview
This project focuses on predicting house prices using Machine Learning techniques and Python. The objective is to develop, evaluate, and compare different regression models.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Workflow
1. Exploratory Data Analysis (EDA)
2. Data Cleaning and Quality Checks
3. Feature Engineering
4. Feature Selection
5. Model Training
6. Model Evaluation
7. Cross-Validation
8. Hyperparameter Tuning
9. Residual Analysis
10. Model Saving and Loading
11. Scikit-learn Pipeline

## Models Implemented
- Linear Regression
- Ridge Regression
- Lasso Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

## Best Model Results

**Linear Regression**

| Metric | Result |
|---|---:|
| MAE | 8,174.58 |
| RMSE | 10,071.48 |
| R² Score | 0.9984 |

## Key Findings
- Square Footage was the most influential feature.
- Feature engineering produced a small improvement.
- Linear Regression achieved the best test-set performance among the evaluated models.
- Cross-validation was used to examine model consistency.
- A reusable Scikit-learn Pipeline was developed and saved using Joblib.

## How to Run

```bash
pip install -r requirements.txt
python house.py
```

## Future Improvements
- Test the model on independent real-world datasets.
- Perform more robust validation.
- Explore additional regression algorithms.
- Develop a simple web application for predictions.

## Author
Machine Learning and Data Science Learner

## Disclaimer
The reported results are based on the dataset used in this project. Further validation is required before applying the model to real-world housing markets.
