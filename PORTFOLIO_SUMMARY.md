# QSkill Submission Summary

## California Home Value Explorer

**Objective:** Build a Python machine-learning project that estimates median home value per California census block from demographic and location features.

**Tools:** Python, Pandas, scikit-learn, Matplotlib, Seaborn, Streamlit.

**Method:** The project loads the California Housing dataset, creates an 80/20 train/test split with a fixed random seed, and trains a Linear Regression pipeline with median imputation and standard scaling. The Streamlit dashboard allows users to enter neighborhood values and view a model estimate alongside held-out test metrics and diagnostic charts.

**Baseline test results:** MAE **$53,320**, RMSE **$74,558**, R² **0.576**.

**Limitations:** The source data is historical, each row represents a census block rather than a single property, and target values are capped. The estimate is an educational demo, not a current market valuation.

## Suggested LinkedIn caption

I completed a California Home Value Explorer as part of my QSkill Python Development Internship.

The project uses Python, Pandas, scikit-learn, and Streamlit to train and present a Linear Regression baseline on the California Housing dataset. It includes a reproducible train/test workflow, MAE/RMSE/R² evaluation, prediction diagnostics, and an interactive dashboard.

Held-out baseline results: MAE $53,320 · RMSE $74,558 · R² 0.576.

This dataset describes historical census-block medians, not individual homes or current market prices. I built the project to practice data preparation, model evaluation, and deployment-ready app development.

#Python #MachineLearning #DataScience #ScikitLearn #Streamlit #InternshipProject

