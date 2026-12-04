# ParkPulse Basel

Group project Business Analytics & Data Science Applications, HSG (Group 10)

Planning tool for the car parks of the city of Basel. The app predicts the hourly occupancy of every car park for the next 91 days. From this forecast it derives the staff planning, the expected revenue, free spaces that can be reserved for tradespeople and suppliers, time windows for maintenance and the redirection of traffic to another car park. It also shows the live occupancy.

## Setup
1. Clone the repository
2. `python3 -m venv .venv` and `source .venv/bin/activate`
3. `pip install -r requirements.txt`

## How to run
1. Run the notebooks in this order:
   1. `01_daten.ipynb` – downloads the raw data into `data/raw/` (not on GitHub) and saves the final table `data/processed/parkhaus_stunden.csv.gz` (compressed csv, pandas reads it like a normal csv)
   2. `02_explorativ.ipynb` – plots and analysis of the data
   3. `03_modelle.ipynb` – trains and compares the models and saves the final models in `models/`
2. Start the app: `streamlit run app/app.py`

Streamlit Cloud: choose a Python version close to the one we trained the models with (Python 3.14) under "Advanced settings" when deploying. The version of scikit-learn is fixed in `requirements.txt`, otherwise the saved models may not load.

## Structure
- `Jupyter_Notebooks/` – data preparation (01), exploration (02) and models (03)
- `Jupyter_Notebooks/archive/` – rejected experiment (test 5, does not run with the current data)
- `data/raw/` – raw data (not on GitHub, downloaded by `01_daten.ipynb`)
- `data/basel_events.csv` – published dates of Art Basel, Basel Tattoo and the trade fairs Swissbau and Igeho (used by `01_daten.ipynb` and the app)
- `data/processed/` – final table for the models and the logs of our experiments
- `models/` – the two final HistGradientBoosting models (about 1 MB each): `parkhaus_modell_kurz.joblib` (1 to 7 days ahead) and `parkhaus_modell_lang.joblib` (8 to 91 days ahead)
- `app/` – Streamlit app
- `docs/` – `exp-documentation.md` (all our experiments and results) and `feature-lookup.md` (all features of the models)

## Data
- Open data of the canton Basel-Stadt (data.bs.ch): occupancy of the car parks (100014, history and 100088, live), locations of the car parks (100044), school holidays (100397) and traffic counts (only in the appendix of `01_daten.ipynb`, not used in the model)
- MeteoSwiss: hourly weather of the station Basel-Binningen
- open-meteo.com: weather forecast in the app
- Python package `holidays`: public holidays of Basel-Stadt, Baden-Württemberg and France
- Official event websites (Art Basel, Basel Tattoo, Swissbau, Igeho): dates in `data/basel_events.csv`

## Use of AI
We used AI tools (e.g. Claude by Anthropic) as a support during this project:
- to explain concepts and error messages
- to review our code and suggest simpler or more efficient solutions (e.g. parts of the residual analysis in `02_explorativ.ipynb`)
- to restructure the notebooks, to write and improve explanations and conclusions in the markdown cells and in `docs/`
- to analyse and compare the results of our experiments

We wrote the first versions of the code ourselves. We checked all suggestions of the AI, ran all notebooks ourselves and made all decisions about the data, the features and the models as a group. We are responsible for the content of this project.
