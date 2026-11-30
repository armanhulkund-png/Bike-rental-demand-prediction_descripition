# Bike Rental Demand Prediction

## Project Overview

This project uses supervised machine learning to predict the hourly demand for rental bikes in an urban bike-sharing system. The model estimates the total number of bikes that customers are expected to rent based on time, weather, season, holiday, and working-day information.

Accurate demand prediction can help a bike-sharing company:
- Keep enough bikes available at busy times.
- Reduce shortages and customer waiting time.
- Improve bike distribution across locations and time periods.
- Avoid unnecessary operating and maintenance costs.

**Problem type:** Regression  
**Target variable:** `count` (total bike rentals per hour)  
**Selected model:** Tuned Random Forest Regressor

---

## 1. Dataset

The notebook works with an hourly bike-sharing dataset containing **17,379 records**. The columns were renamed to make them easier to understand.

| Project column | Meaning |
|---|---|
| `date` | Calendar date |
| `season` | Season category |
| `year` | Year indicator (2011 or 2012 in this dataset) |
| `month` | Month |
| `hour` | Hour of the day (0–23) |
| `holiday` | Whether the date is a holiday |
| `weekday` | Day of the week |
| `workingday` | Whether it is a working day |
| `weathersit` | Weather category |
| `temp` | Normalized temperature value in the source dataset |
| `atemp` | Normalized feeling-temperature value |
| `humidity` | Normalized humidity value |
| `windspeed` | Normalized wind-speed value |
| `casual` | Count of casual users |
| `registered` | Count of registered users |
| `count` | Total number of rentals; prediction target |

The original dataset has 17,379 rows. The notebook's initial dataframe information showed 16 columns after the source-column renaming stage.

---

## 2. Exploratory Data Analysis (EDA)

The notebook examines the dataset structure, data types, missing values, duplicate records, distributions, outliers, and relationships between variables.

### Data quality checks and cleaning

- Converted `date` to a datetime data type.
- Converted numerical fields to numeric values.
- Converted `season`, `holiday`, `workingday`, and `weathersit` to categorical data types.
- Checked missing values and duplicate records.
- Used the mode to fill missing categorical values.
- Used the median for missing values in `humidity`, `windspeed`, `casual`, and `registered`.
- Used the mean for missing values in `year`, `month`, `temp`, and `atemp`.
- Applied IQR-based capping to numerical columns, excluding `casual`, `registered`, and `count` from that capping loop.

### Visual analysis

The notebook includes:
- Boxplots to inspect numerical distributions and potential outliers.
- Scatter plots for temperature versus total rentals.
- Scatter plots for wind speed versus total rentals.
- Humidity versus casual and registered rentals.
- Hourly comparison of casual and registered users.
- Casual and registered rentals by working-day category.
- Time-series decomposition of daily rental totals to inspect trend and weekly seasonal behaviour.
- A correlation heatmap.

### Feature relationship observation

The correlation between `temp` and `atemp` was approximately **0.987**. Because these two columns were highly correlated, `atemp` was removed before model training to reduce redundant information.

---

## 3. Feature Engineering and Data Preparation

### Target and leakage prevention

The target is `count`.

The following columns were not used as model inputs:
- `count`: it is the value being predicted.
- `casual` and `registered`: their sum equals `count`, so including them would leak the answer into the input data.
- `date`: it is used to order observations chronologically, but is not passed directly to the model.
- `atemp`: removed because of its high correlation with `temp`.

The `year` feature is retained as an input feature.

### Chronological train-test split

The data was sorted by `date` and `hour`, then split without shuffling:

| Dataset portion | Records | Purpose |
|---|---:|---|
| Training set (first 80%) | 13,903 | Model training and validation |
| Test set (latest 20%) | 3,476 | Final evaluation after model selection |

A chronological split is used because the observations are time ordered. Keeping the latest records for testing provides a more realistic check of performance on later observations than a random split.

### One-Hot Encoding

The categorical columns were:
- `season`
- `holiday`
- `workingday`
- `weathersit`

A `OneHotEncoder` was fitted using the training data and then applied to the test data. The encoder uses `drop="first"` and `handle_unknown="ignore"`.

After encoding and removing the raw date column, the model input contains **15 features**:

```text
year
month
hour
weekday
temp
humidity
windspeed
season_springer
season_summer
season_winter
holiday_Yes
workingday_Working Day
weathersit_Heavy Rain
weathersit_Light Snow
weathersit_Mist
```

The notebook checks that the prepared training and test data have matching columns and contain no missing values.

---

## 4. Model Training and Validation

The training data was divided again in chronological order:

| Portion | Records |
|---|---:|
| Model-training portion (80% of training set) | 11,122 |
| Validation portion (latest 20% of training set) | 2,781 |

Four regression algorithms were trained and compared. Validation data was used for model selection; the final test set was kept separate.

### Models compared

1. **Linear Regression** – a linear baseline model. `MinMaxScaler` was applied to `temp`, `humidity`, and `windspeed`, with the scaler fitted only on the model-training portion.
2. **Decision Tree Regressor** – a tree-based model that learns decision rules from feature values. Scaling was not used.
3. **Random Forest Regressor** – an ensemble of decision trees. The initial model used 100 trees and `random_state=42`. Scaling was not used.
4. **Gradient Boosting Regressor** – builds decision trees sequentially to improve predictions. The initial model used 100 estimators, a learning rate of 0.1, and `random_state=42`. Scaling was not used.

### Validation results

The following are the actual validation results saved in the notebook:

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **Random Forest** | **49.1095** | **74.3885** | **0.8825** |
| Decision Tree | 67.1834 | 101.7319 | 0.7802 |
| Gradient Boosting | 84.7757 | 108.4610 | 0.7502 |
| Linear Regression | 145.8156 | 180.4433 | 0.3086 |

### How to interpret the metrics

- **MAE (Mean Absolute Error):** average absolute difference between actual and predicted rental counts. Lower is better.
- **RMSE (Root Mean Squared Error):** penalizes larger errors more strongly than MAE. Lower is better.
- **R² (Coefficient of Determination):** indicates how much variation in the target is explained by the model. A value closer to 1 is generally better.

### Validation analysis

Random Forest was the best of the four models on the validation set:
- It achieved the lowest validation MAE: **49.1095 bikes**.
- It achieved the lowest validation RMSE: **74.3885 bikes**.
- It achieved the highest validation R²: **0.8825**.

Therefore, Random Forest was selected for hyperparameter tuning.

---

## 5. Hyperparameter Tuning

Only the selected Random Forest model was tuned.

The notebook used `GridSearchCV` with `TimeSeriesSplit` and negative MAE as the scoring metric. The tested parameter combinations were:

| Hyperparameter | Values tested |
|---|---|
| `n_estimators` | 100, 200 |
| `max_depth` | 10, 20 |

**Best parameters reported by the notebook:**

```python
{
    "max_depth": 20,
    "n_estimators": 200
}
```

**Best cross-validation MAE reported:** `53.8709`

The final selected estimator was:

```python
RandomForestRegressor(
    max_depth=20,
    n_estimators=200,
    random_state=42
)
```

The best estimator was then fitted on the full training set before final testing.

---

## 6. Final Test Evaluation

The final test set was not used to select or tune the model. It contains the latest 3,476 records in the chronological split.

### Final test results

| Metric | Test result |
|---|---:|
| **MAE** | **47.9511** |
| **RMSE** | **73.3815** |
| **R²** | **0.8892** |

### Final result analysis

- The model's predictions differ from actual rental counts by about **47.95 bikes on average**, measured by MAE.
- The RMSE is **73.38 bikes**, showing that larger prediction errors have some impact on the overall error.
- The R² score of **0.8892** indicates that the model explains approximately **88.92% of the variation** in the test target for this split.

The final test metrics are close to the validation results, which is a positive indication that the selected model generalizes reasonably well to the held-out later observations. This does not guarantee the same performance on every future city, time period, or dataset.

### Actual versus predicted values

The notebook displays a sample of actual and predicted rental counts with absolute errors. For example, one displayed row has:
- Actual rentals: 283
- Predicted rentals: approximately 272.65
- Absolute error: approximately 10.35

The notebook also includes:
- An actual-versus-predicted plot.
- A residual plot, where residual = actual count − predicted count.

These visualizations help inspect prediction quality and whether errors show patterns.

---

## 7. Saved Model for Deployment

The final model is saved as:

```text
bike_rental_model.pkl
```

The saved file is a dictionary containing:

```python
{
    "model": deployment_model,
    "encoder": encoder,
    "feature_columns": x_train_new.columns.tolist(),
    "categorical_columns": cat_col
}
```

This bundle stores the trained model, fitted categorical encoder, expected feature-column order, and categorical-column names. Keeping the fitted encoder and feature order is important so deployment preprocessing matches training preprocessing.

The project also includes an interactive deployment application (`app.py`) that can load this saved model bundle and provide predictions through a Streamlit interface, if the application and its dependencies are included in the repository.

---

## 8. Project Files

The GitHub repository is intended to contain:

```text
Bike_Rental_Demand_Prediction/
│
├── Bike_Rental_Training.ipynb
├── Bike_Rental_Interactive_Deployment.ipynb
├── app.py
├── bike_rental_model.pkl
├── requirements.txt
├── README.md
├── START_HERE.txt
├── .gitignore
└── .gitattributes
```

- `Bike_Rental_Training.ipynb` – data exploration, cleaning, feature engineering, model comparison, tuning, and final evaluation.
- `Bike_Rental_Interactive_Deployment.ipynb` – interactive notebook-based prediction workflow.
- `app.py` – Streamlit web application.
- `bike_rental_model.pkl` – trained model and preprocessing bundle, stored using Git LFS because it exceeds GitHub's 100 MB regular-file limit.
- `requirements.txt` – Python package dependencies.
- `.gitattributes` – Git LFS tracking configuration for the model file.

The dataset file itself is not listed here because it was not included in the uploaded notebook.

---

## 9. Run the Project Locally

Create and activate a virtual environment if needed, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

To open the training notebook:

```powershell
jupyter notebook
```

To launch the Streamlit application:

```powershell
streamlit run app.py
```

The Streamlit command opens the application in a browser. The model file must be available in the same project directory as `app.py`.

---

## 10. Conclusion

This project follows a time-aware regression workflow to predict hourly bike rental demand. It includes exploratory data analysis, data cleaning, missing-value handling, outlier inspection and capping, feature engineering, One-Hot Encoding, chronological data splitting, model comparison, hyperparameter tuning, and final test evaluation.

Among the four models compared, Random Forest achieved the strongest validation performance. After tuning, the final Random Forest model achieved a test MAE of **47.9511**, test RMSE of **73.3815**, and test R² of **0.8892**.

The results show that the selected model can capture much of the variation in hourly bike rental demand in the held-out portion of this dataset. It can serve as a starting point for a bike-sharing demand prediction application.

---

## Notes

- The reported metrics are from the notebook outputs and correspond to its particular chronological split.
- `casual` and `registered` are intentionally excluded from model inputs because they directly add up to the target `count`.
- `date` is used to preserve chronological order and is not a direct model feature.
- The saved model bundle and deployment preprocessing must remain compatible with the training notebook.
