# parkpulse-basel
Group project Business Analytics 
# ParkPulse Basel

Planning tool for parking garage operators in Basel. Predicts the hourly
occupancy of a garage for a chosen day and derives staff, tariff, revenue,
tradespeople quota, maintenance window and redirection.

Group 10 – Business Analytics & Data Science Applications, HSG

## Setup
1. Clone the repository
2. `python3 -m venv .venv` and `source .venv/bin/activate`
3. `pip install -r requirements.txt`

## Structure
- `Jupyter_Notebooks/` – data preparation and models
- `data/` – raw data (not on GitHub, downloaded by `01_daten.ipynb`)
- `app/` – Streamlit app

## Data
Open data from Kanton Basel-Stadt (data.bs.ch) and MeteoSwiss.