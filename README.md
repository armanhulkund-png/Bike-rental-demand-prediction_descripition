# Bike Rental Demand Prediction

A machine-learning project that predicts hourly bike-rental demand using time, calendar and weather information.

## Project files

- `app.py` — Streamlit web application. The prediction appears in the browser.
- `bike_rental_model.pkl` — trained model bundle (you must copy this file from your training folder).
- `Bike_Rental_Training.ipynb` — training, evaluation and model-saving notebook.
- `Bike_Rental_Interactive_Deployment.ipynb` — original Jupyter widget version for local notebook use.
- `requirements.txt` — Python dependencies.

## Model inputs

The saved model bundle contains the trained estimator, fitted One-Hot Encoder, feature-column order and categorical-column names.

The web form accepts:
- Dataset year: 2011 or 2012 (encoded as 0 or 1, matching the training data)
- Month: 1–12
- Hour: 0–23
- Weekday code: 0–6
- Temperature in °C (converted to the dataset's normalized scale by dividing by 41)
- Humidity in percent (divided by 100)
- Windspeed in km/h (divided by 67)
- Season, holiday, working day and weather situation (options loaded from the saved encoder)

**Important:** the model was trained on historical 2011–2012 data. The year selector is restricted to those values because the model has not been trained on later years. Predictions for future years require retraining with suitable recent data and a consistent preprocessing workflow.

## 1. Prepare the trained model file

Run your training notebook `Bike_Rental_Training.ipynb` from top to bottom, including its final model-saving cell. It should create `bike_rental_model.pkl`.

Copy `bike_rental_model.pkl` into this project folder, next to `app.py`.

The model file is not included in this starter package because it was not attached with the notebooks.

## 2. Check the scikit-learn version

In the same Python environment used to train and save the model, run:

```python
import sklearn
print(sklearn.__version__)
```

Update the `scikit-learn==1.6.1` line in `requirements.txt` to the exact version printed above. Matching the training version helps avoid pickle compatibility problems.

## 3. Run the web app on your computer

Open PowerShell in this project folder and run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will display a local URL, usually `http://localhost:8501`. Open it in your browser. The form and prediction result will appear on the webpage, not in a Jupyter notebook.

If PowerShell blocks activation, run the install commands without activating the environment, or use Command Prompt and `.venv\Scripts\activate.bat`.

## 4. Push the project to GitHub

1. Create a new empty repository on GitHub, for example `bike-rental-demand-prediction`.
2. Put these project files and `bike_rental_model.pkl` in one local folder.
3. Open PowerShell in that folder.
4. Run:

```powershell
git init
git add app.py requirements.txt README.md .gitignore
git add Bike_Rental_Training.ipynb Bike_Rental_Interactive_Deployment.ipynb
git add bike_rental_model.pkl
git commit -m "Add bike rental demand prediction project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/bike-rental-demand-prediction.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and use your repository URL.

If Git says `remote origin already exists`, use:

```powershell
git remote set-url origin https://github.com/YOUR-USERNAME/bike-rental-demand-prediction.git
```

GitHub normally rejects individual files larger than 100 MB. If `bike_rental_model.pkl` is larger than that, use Git LFS or a model-storage service rather than ordinary Git.

## 5. Deploy it as a public browser app with Streamlit Community Cloud

1. Push the project to GitHub.
2. Sign in to Streamlit Community Cloud with your GitHub account.
3. Choose **Create app**.
4. Select your repository and the `main` branch.
5. Set the main file path to `app.py`.
6. Deploy.

After deployment, Streamlit provides a public URL. Anyone with the link can open the prediction form in a browser.

## Notes

- The `.ipynb` file is for training and experimentation; it is not the public website entry point.
- `app.py` is the Streamlit web-app entry point.
- Do not upload private credentials, passwords, API keys or unrelated personal files.
- The app expects `bike_rental_model.pkl` in the same folder as `app.py`.
