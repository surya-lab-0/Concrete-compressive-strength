# Concrete Compressive Strength Prediction

A machine-learning project that predicts the **compressive strength of concrete (MPa)** from its mix composition and curing age. It combines polynomial regression, cross-validation-based degree selection, exploratory data analysis, and an interactive Streamlit dashboard.

## Overview

Concrete strength depends on the proportions of its ingredients and the curing time. This project uses a regression model to estimate compressive strength from eight input variables, with a dashboard for exploring the data, analyzing correlations, evaluating the model, and generating predictions.

## Features

- **Dataset overview:** record counts, feature information, missing values, duplicates, previews, and descriptive statistics.
- **Data explorer:** browse the dataset and inspect feature distributions using histograms and box plots.
- **Correlation analysis:** explore Pearson, Spearman, and Kendall correlations with a heatmap and strongest-correlation summary.
- **Pairplot analysis:** choose numerical variables for pairwise visual exploration.
- **Prediction studio:** enter concrete composition and age to estimate compressive strength.
- **Mix composition analysis:** analyze the entered mix using binder composition, water-to-binder ratio (W/B), curing age, and the model prediction; display composition insights and practical observations.
- **Prediction-based recommendations:** provide rule-based observations based on W/B ratio, binder composition, curing age, and predicted strength. Suggestions are advisory and do not automatically modify the user's mix inputs.
- **Model evaluation:** inspect MAE, MSE, RMSE, R², actual-versus-predicted plot, residual plot, and evaluation records.
- **Prediction history:** view predictions from the current session, compare them, and export history to CSV.

## Dataset

The dataset contains 1,030 observations and the following nine columns (eight predictors and one target):

| Feature | Description | Unit |
|---|---|---|
| Cement | Cement content | kg/m³ |
| Blast Furnace Slag | Blast furnace slag content | kg/m³ |
| Fly Ash | Fly ash content | kg/m³ |
| Water | Water content | kg/m³ |
| Superplasticizer | Superplasticizer content | kg/m³ |
| Coarse Aggregate | Coarse aggregate content | kg/m³ |
| Fine Aggregate | Fine aggregate content | kg/m³ |
| Age | Concrete age | days |
| Strength | Compressive strength (target) | MPa |

The dataset file in this repository is `Concrete_Data.csv`.

## Model and methodology

The model notebook uses a **Polynomial Regression** workflow:

1. Load the dataset and separate predictors from the target (`Strength`).
2. Split the data into training and test sets (80/20, with `random_state=42`).
3. Compare polynomial degrees 1 through 5 using **5-fold K-Fold cross-validation** on the training set, with mean squared error as the scoring metric.
4. Build a scikit-learn `Pipeline` containing:
   - `PolynomialFeatures`
   - `StandardScaler`
   - `LinearRegression`
5. Select the degree with the lowest mean cross-validation MSE and fit the final pipeline on the training data.
6. Evaluate on the held-out test set.
7. Save the trained pipeline as `concrete_compressive_strength.pkl` using joblib.

### Cross-validation results recorded in the notebook

| Polynomial degree | Mean CV MSE |
|---:|---:|
| 1 | 104.1194 |
| 2 | 57.8175 |
| 3 | **50.2060** |
| 4 | 3,059.0388 |
| 5 | 51,669.6692 |

Degree **3** was selected based on the lowest average cross-validation MSE in the recorded experiment.

### Recorded test-set metrics

The notebook records these metrics for its selected degree-3 model:

| Metric | Value |
|---|---:|
| MSE | 35.3340 |
| RMSE | 5.9442 MPa |
| MAE | 4.5008 MPa |
| R² | 0.8816 |

These are the notebook's recorded results; results may differ if the data, split, or model pipeline is changed.

## Streamlit dashboard

The dashboard is implemented in `web.py` and contains the following sections:

1. Overview
2. Data Explorer
3. Correlation Analysis
4. Pairplot Analysis
5. Prediction Studio
6. Model Evaluation
7. Prediction History

### Prediction Studio and Mix Composition Analysis

The Prediction Studio accepts the seven concrete ingredient quantities (kg/m³) and curing age (days), then uses the saved polynomial-regression pipeline to estimate compressive strength in MPa. The analysis uses the inputs and the model's prediction to provide additional context about the mix.

- **Binder content:** calculates total binder as Cement + Blast Furnace Slag + Fly Ash.
- **Binder composition:** examines the relative proportions of cement, slag, and fly ash within the binder.
- **Water-to-binder ratio (W/B):** calculates Water / total binder and provides a rule-of-thumb interpretation: below 0.35 is categorized as low, 0.35–0.45 as a commonly explored range, and above 0.45 as high. These are analytical guideposts, not universal concrete-design limits.
- **Curing-age context:** considers the entered age when presenting observations.
- **Strength-based observations:** contextualizes the model's predicted strength using categories below 20 MPa, 20–39.99 MPa, and 40 MPa or above.
- **Overall recommendation:** combines the mix indicators and predicted-strength category to produce rule-based observations. It does not automatically alter the entered mix or guarantee a compliant/optimized concrete design.

These analysis rules are intended as informational decision-support, not as engineering design specifications. Mix designs should be validated through appropriate laboratory testing and engineering review.

## Project structure

```text
Concrete-compressive-strength/
├── Concrete_Data.csv
├── Concrete_icon.png
├── concrete_compressive_strength.pkl
├── explore.ipynb
├── model.ipynb
└── web.py
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/surya-lab-0/Concrete-compressive-strength.git
cd Concrete-compressive-strength
```

### 2. Create and activate a virtual environment (recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn joblib
```

## Run the application

From the repository directory, run:

```bash
streamlit run web.py
```

Streamlit will provide a local URL in the terminal (typically `http://localhost:8501`) to open the dashboard.

## How to make a prediction

1. Open the dashboard.
2. Navigate to **Prediction Studio**.
3. Enter the ingredient quantities in kg/m³ and concrete age in days.
4. Select **Generate Prediction**.
5. View the estimated compressive strength in MPa.
6. Review the Mix Composition Analysis and the prediction-based observations/recommendations shown for the entered mix.

## Model evaluation metrics

- **MAE (Mean Absolute Error):** average absolute difference between actual and predicted values.
- **MSE (Mean Squared Error):** average squared prediction error; penalizes larger errors more strongly.
- **RMSE (Root Mean Squared Error):** square root of MSE, expressed in the target's units (MPa).
- **R² (Coefficient of Determination):** indicates how much of the target variation is explained by the model relative to a baseline.

For regression, R² is a model-fit metric—not classification accuracy.

## Technologies used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook

## Limitations

- Predictions and mix-composition observations are analytical estimates based on the dataset, model, and simple rule-based checks; they are not a substitute for laboratory testing or engineering validation.
- Water-to-binder ratio ranges and strength categories in the composition analysis are general interpretive guideposts, not universal standards or mix-design specifications.
- Model performance depends on the dataset's range and quality. Predictions for inputs outside the observed data range may be unreliable.
- Prediction history is maintained in Streamlit session state and is not a permanent database.

## Future improvements

- Add input validation and warnings for values outside the training-data ranges.
- Compare additional regression models and evaluate them using consistent cross-validation.
- Add model and dataset versioning.
- Persist prediction history across sessions.
- Deploy the dashboard to a hosting platform.

## Deployed Web Application
```bash
https://frontend-concrete.streamlit.app/
```

## Author

**Surya Boganadhula**  
GitHub: [surya-lab-0](https://github.com/surya-lab-0)

---

If you find this project useful, consider giving the repository a star!
