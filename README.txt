# HydroCast Enhanced

## Files
- app.py: Streamlit dashboard
- model.py: classification, regression, evaluation, and projection functions
- requirements.txt: Python dependencies

## Dataset
Upload your cleaned CSV in the app sidebar, or place it beside app.py with this name:
`Projecting Future Water Deamand(cleaned).csv`

Required CSV columns:
`Year`, `Agriculture`, `Mining`, `Electricity`, `Household`, `Other_Sectors`, `Total_Abstracted`

## Install and run (Windows CMD)
```cmd
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Analytics included
- Histogram, bar, pie, scatter, line, and correlation heatmap
- Five-year sector projections and Random Forest demand probability
- Four classifiers: Logistic Regression, Decision Tree, Random Forest, Naive Bayes
- ROC curve and confusion matrix for each selected classifier
- Four regressors: Linear Regression, Decision Tree Regressor, Random Forest Regressor, Gradient Boosting Regressor
- Classification comparison: accuracy, precision, recall, F1, ROC-AUC
- Regression comparison: MAE, RMSE, R-squared

Model results are recalculated from the uploaded dataset using a fixed 70/30 train-test split. They may differ from results in the presentation.
