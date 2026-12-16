# RailEase — Laptop Setup Guide

## What this project does
- Searches a small list of sample trains.
- Estimates a demo fare for different classes.
- Simulates a ticket booking and creates a sample PNR (not valid for travel).
- Uses a Random Forest classifier to predict Low / Moderate / High delay risk from sample inputs.

**Important:** This is an academic prototype. It is not connected to IRCTC or Indian Railways. Train data and training data are sample/synthetic data. The displayed model accuracy is only on a synthetic test split.

## Run on Windows laptop
1. Extract `RailEase_Laptop_Project.zip`.
2. Install Python 3.10 or newer from https://www.python.org/downloads/ . During installation, tick **Add Python to PATH**.
3. Open the extracted `RailEase_Laptop_Project` folder.
4. Click the folder address bar, type `cmd`, and press Enter (or open Terminal in VS Code).
5. Run these commands one at a time:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

6. A browser should open at `http://localhost:8501`. If it does not, copy that address into Chrome.

## Stop the app
In the terminal, press `Ctrl + C`.

## Files
- `app.py` — main application
- `requirements.txt` — Python libraries
- `sample_training_data.csv` — synthetic dataset for model training
