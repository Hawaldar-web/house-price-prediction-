# Valora · California Home Value Explorer

An end-to-end machine-learning portfolio project with a polished Streamlit dashboard. Valora estimates **median home value per California census block** from household, housing, population, and location features. It includes a reproducible training pipeline, held-out evaluation, diagnostic charts, and an interactive prediction experience.

> **Scope:** This is an educational portfolio project, not a real-estate appraisal. The dataset describes census blocks, not individual homes, and its target is capped. Do not use the estimates for financial decisions.

## Highlights

- Loads the public California Housing dataset through scikit-learn (20,640 rows and 8 numeric features).
- Uses an 80/20 train/test split with a fixed random seed for repeatable evaluation.
- Builds a scikit-learn pipeline with median imputation, feature scaling, and Linear Regression.
- Reports MAE, RMSE, and R² on data held out from training.
- Saves actual-versus-predicted and residual-distribution plots.
- Provides a Streamlit form for interactive predictions.
- Includes a deployment-ready trained model artifact so the app works on first launch.

## Preview

The dashboard displays model quality, neighborhood inputs, a live prediction card, and evaluation charts.

![Actual vs predicted median home values](reports/actual_vs_predicted.png)

## Dataset

The dataset is fetched automatically on the first training run and cached under this project's `data/` folder. Internet access is required for that first download. It contains 20,640 California census-block observations, eight input features, and the median house value target in units of **$100,000**. Input features include median income, house age, rooms, bedrooms, population, occupancy, latitude, and longitude.

Source and documentation: [scikit-learn California Housing dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html). Review the dataset description and terms before reuse.

## Quick start

Use Python 3.10 or newer. From this project folder:

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies and train the model:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train.py
```

Start the interactive app:

```bash
streamlit run app.py
```

The first model run downloads the data. Training creates `artifacts/house_price_model.joblib` and writes metrics and plots to `reports/`.

## Evaluation

The training script calculates:

- **MAE:** average absolute prediction error.
- **RMSE:** error metric that penalizes larger misses more strongly.
- **R²:** proportion of target variation explained on the held-out test data.

The completed local run (80/20 split, random state 42) produced **MAE 0.5332**, **RMSE 0.7456**, and **R² 0.5758**. MAE and RMSE use the dataset target units of $100,000, so the corresponding errors are about **$53,320** and **$74,558**. Metrics are also written to `reports/metrics.json` each time you train. These are baseline results, not a guarantee of accuracy on individual homes.

## Project layout

```text
.
├── app.py                         # Streamlit prediction interface
├── src/
│   └── train.py                   # Fetch, train, evaluate, and plot
├── artifacts/
│   └── house_price_model.joblib   # Trained model included for app deployment
├── reports/                       # Evaluation metrics and diagnostic charts
├── .streamlit/config.toml         # App theme and runtime settings
├── requirements.txt
└── README.md
```

## Known limitations

- The dataset represents 1990 California census data; it is not current market data.
- Each row describes a census block, not an individual property.
- The target values are capped in the source dataset, which limits estimates at the high end.
- Linear Regression captures a simple linear relationship and may miss complex location effects.
- The model is specific to California and should not be applied to other regions.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
3. Create an app from the repository, choose the `main` branch, and set the app file to `app.py`.
4. In **Advanced settings**, select **Python 3.12**, then deploy. The repository includes a trained model, dependency pins, and Streamlit configuration.

The app runs locally with `streamlit run app.py`; deployment does not require a local dataset download or model-training step. To retrain, run `python src/train.py` and commit the updated model and reports.

## GitHub and LinkedIn publishing

1. Run training and launch the app locally; save a screenshot of the app and the generated charts for your portfolio post.
2. Review `reports/metrics.json` and add the real MAE, RMSE, and R² to your project summary.
3. To publish manually, create a public GitHub repository, then from this folder run:

   ```bash
   git init
   git add .
   git commit -m "Build California housing price prediction project"
   git branch -M main
   git remote add origin https://github.com/YOUR-USERNAME/house-price-prediction.git
   git push -u origin main
   ```

4. Share the repository link on LinkedIn with a short description of the problem, model, test metrics, and limitations.

The small trained model artifact is included so GitHub and deployment installs work immediately. The downloaded training dataset and local virtual environment are excluded by `.gitignore`; the training script recreates the model from the documented public dataset.

## Author

Python Development Internship Project · QSkill

