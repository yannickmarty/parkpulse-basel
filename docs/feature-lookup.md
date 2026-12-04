### 1. How the 3 notebooks feed the models

*Note: the RMSE / MAE values below are from test 9 (before `heiligabend` was added in test 10). The final values are in section 10 of `03_modelle.ipynb`.*

1. **[01_daten.ipynb]** builds and saves [parkhaus_stunden.csv]: **`398,867` rows × `27` columns** (`2023-04-02 00:00` to `2026-11-25 00:00`, **15** car parks, after unifying Centralbahn's legacy `centralbahnparking → centralbahn` feed, day-level `>= 3h/day > 1.15× total` capacity scale-shift filtering + `1.10×` hour cap, generalized `>24h` stuck-sensor filtering, dual-horizon 8-week rolling medians, and published Basel event dates loaded from [basel_events.csv](file:///Users/rubendietrich/Documents/Uni/4-6_Sem/HS26/Business%20Analytics%20and%20Data%20Science%20Applications/Assignments/Capstone-Project/parkpulse-basel/data/basel_events.csv)).
2. **[02_explorativ.ipynb]** only visualizes and checks `parkhaus_stunden.csv` (it does not modify or export any data).
3. **[03_modelle.ipynb]** sorts by `stunde`, creates a native categorical `parkhaus_id` (plus one-hot `id_*` dummies for the 4 baseline models), selects **`20` features** per horizon (excluding traffic lags due to train–serve skew) to predict **`y = auslastungen`**, and trains our final **2-tier `HistGradientBoostingRegressor` models** (`1.00 MB` each, `2.00 MB` total — retrained on all `398,867` rows):
   * **`models/parkhaus_modell_lang.joblib`** (`8–91` days ahead, uses `auslastung_median_91`; fixed `2026-01-01` split: **`11.406` RMSE / `7.599` MAE**)
   * **`models/parkhaus_modell_kurz.joblib`** (`1–7` days ahead, uses `auslastung_median_7`; fixed `2026-01-01` split: **`10.276` RMSE / `6.700` MAE**)

---

### 2. All 20 features passed into the 2-Tier `HistGradientBoostingRegressor` models (`modell_*.feature_names_in_`)

Verified directly from the models of test 9 (`n_features_in_ = 19`) and `parkhaus_stunden.csv`. With `heiligabend` (test 10), the models have 20 features:

| # | Feature name | Type | Min / Mean / Max (or `True` share) | Meaning / Origin (`01_daten.ipynb` & `app/app.py`) |
|---:|---|---|---|---|
| 1 | `temperatur` | `float64` | `-8.80` / `13.28` / `38.70` | Hourly temp (°C) at Basel-Binningen (MeteoSwiss; Open-Meteo live) |
| 2 | `niederschlag` | `float64` | `0.00` / `0.09` / `23.50` | Hourly precipitation (mm) at Basel-Binningen |
| 3 | `auslastung_median_91` *(Long model, days 8–91)* **OR** `auslastung_median_7` *(Short model, days 1–7)* | `float64` | `91d`: `0.00` / `37.41` / `100.00` · `7d`: `0.00` / `37.12` / `100.00` | 8-week rolling median occupancy (%) of the **same car park** at the same weekday and hour (`91..140` days prior for Long; `7..56` days prior for Short, causal fallback to `auslastung_median_91`) |
| 4 | `uhrzeit` | `int64` | `0` / `11.51` / `23` | Hour of day (`0`–`23`, `Europe/Zurich`) |
| 5 | `wochentag` | `int64` | `0` / `3.00` / `6` | Day of week (`0` = Monday … `6` = Sunday) |
| 6 | `monat` | `int64` | `1` / `6.55` / `12` | Month (`1`–`12`) |
| 7 | `wochenende` | `bool` | `28.58%` `True` | `True` on Saturday/Sunday (`wochentag >= 5`) |
| 8 | `feiertag_ch` | `bool` | `2.52%` `True` | Public holiday in Basel-Stadt (`CH-BS`) |
| 9 | `feiertag_de` | `bool` | `3.28%` `True` | Public holiday in Baden-Württemberg (`DE-BW`) |
| 10 | `feiertag_fr` | `bool` | `3.07%` `True` | Public holiday in France (`FR`) |
| 11 | `schulfrei` | `bool` | `32.27%` `True` | Basel school holidays & school-free days (incl. manual 2023–2024 dates) |
| 12 | `herbstmesse` | `bool` | `3.52%` `True` | Basler Herbstmesse days (calendar rule: Sat before Oct 30 + 15d) |
| 13 | `fasnacht` | `bool` | `0.79%` `True` | Basler Fasnacht Mon–Wed (calendar rule: Easter − 41d) |
| 14 | `weihnachtsmarkt` | `bool` | `6.13%` `True` | Basler Weihnachtsmarkt (calendar rule: Thu before 1st Advent – Dec 23) |
| 15 | `fantasy_basel` | `bool` | `0.89%` `True` | Fantasy Basel (calendar rule: Ascension Thu – Sat, Easter + 39d..41d) |
| 16 | `art_basel` | `bool` | `1.91%` `True` | Art Basel VIP preview + public days (6d, mid-June; shared `data/basel_events.csv`) |
| 17 | `basel_tattoo` | `bool` | `2.77%` `True` | Basel Tattoo at Kaserne Basel (9 evenings, mid-July; shared `data/basel_events.csv`) |
| 18 | `fachmesse` | `bool` | `1.35%` `True` | Flagship biennial B2B fairs at Messe Basel: Igeho (odd Nov) & Swissbau (even Jan; shared `data/basel_events.csv`) |
| 19 | `heiligabend` | `bool` | `0.23%` `True` | Christmas Eve (24 December, not a public holiday; simple date rule in `01_daten.ipynb` and `app/app.py`, see test 10) |
| 20 | `parkhaus_id` | `category` | 15 car park IDs | Native categorical car park ID (`aeschen`, `anfos`, `badbahnhof`, `bahnhofsued`, `centralbahn`, `city`, `clarahuus`, `claramatte`, `elisabethen`, `europe`, `kunstmuseum`, `messe`, `rebgasse`, `steinen`, `storchen`). *(For the 4 baseline models—LinReg, Tree, RF, GBDT—replaced by 15 one-hot `id_*` columns → `33` features total.)* |

**CSV columns excluded from model inputs `X_cat` / `X_cat_kurz`:**
* `auslastungen` → target `y` (`0.00%` – `100.00%`)
* `auslastung_median_7` / `auslastung_median_91` → each model uses only its own horizon lag (`91` in Long, `7` in Short) to guarantee zero leakage
* `free`, `total` → would leak the answer (`auslastungen = (total - free) / total * 100`) and `free` is unknown in the future
* `title`, `id` → `title` duplicates `id`, and `id` is passed as categorical `parkhaus_id` (or 15 `id_*` dummies for baselines)
* `stunde`, `datum` → raw timestamp/date strings not usable directly by the regressor

*(Traffic counts are kept separately in `data/processed/verkehr_stunden.csv` via the Appendix of `01_daten.ipynb` and are not fed into the models.)*

---

### 3. Visualized sample of the actual `X_cat` / `X_cat_kurz` table fed to `HistGradientBoostingRegressor`

Below are real rows from `parkhaus_stunden.csv` (`398,867 × 27`) alongside the target `y`—showing an ordinary night row (`City`), an **Art Basel** afternoon (`Messe`, `100%` actual vs. `36%` 91d baseline), and a **Basel Tattoo** evening (`Claramatte`, **`98.4%`** actual vs. **`0.8%`** 91d baseline):

| Row context (not in `X`) | `y` (`auslastungen`) | `temperatur` | `niederschlag` | `med_91` *(Long)* | `med_7` *(Short)* | `uhrzeit` | `wochentag` | `monat` | `wochenende` | `art_basel` | `basel_tattoo` | `fachmesse` | `heiligabend` | `parkhaus_id` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|---|
| *2023-04-02 00:00 (normal night)* | `14.54` | `7.8` | `0.8` | `15.80` | `11.76` | `0` | `6` | `4` | `True` | `False` | `False` | `False` | `False` | `baselparkhauscity` |
| *2026-06-18 14:00 (Art Basel)* | `100.00` | `32.2` | `0.0` | `35.79` | `42.37` | `14` | `3` | `6` | `False` | **`True`** | `False` | `False` | `False` | `baselparkhausmesse` |
| *2026-07-21 21:00 (Basel Tattoo)* | `98.40` | `22.2` | `0.0` | `0.80` | `5.20` | `21` | `1` | `7` | `False` | `False` | **`True`** | `False` | `False` | `baselparkhausclaramatte` |
