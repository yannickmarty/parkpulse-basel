### 1. How the 3 notebooks feed the model

1. **[01_daten.ipynb]** builds and saves [parkhaus_stunden.csv]: **`341,699` rows × `25` columns** (`2023-04-02 00:00` to `2026-11-25 00:00`, **15** car parks, after generalized `>24h` stuck-sensor filtering).
2. **[02_explorativ.ipynb]** only visualizes and checks `parkhaus_stunden.csv` (it does not modify or export any data).
3. **[03_modelle.ipynb]** sorts by `stunde`, one-hot encodes `id` (`pd.get_dummies`), selects **`32` features (`X`)** to predict **`y = auslastungen`**, and trains the final saved model **`models/parkhaus_modell.joblib`** (`40 MB`, `RandomForestRegressor` with `n_estimators=100`, `max_features=0.1`, `min_samples_leaf=10`, `random_state=17`).
   *(On the fixed `2026-01-01` test split, `min_samples_leaf=1` got `11.673` RMSE and `min_samples_leaf=10` got `11.752` RMSE before retraining on all `341,699` rows.)*

---

### 2. All 32 features passed into `RandomForestRegressor` (`modell.feature_names_in_`)

Verified directly from `models/parkhaus_modell.joblib` (`n_features_in_ = 32`) and `parkhaus_stunden.csv`:

| # | Feature name | Type | Min / Mean / Max (or `True` share) | Meaning / Origin (`01_daten.ipynb`) |
|---:|---|---|---|---|
| 1 | `temperatur` | `float64` | `-8.80` / `13.63` / `38.70` | Hourly temp (°C) at Basel-Binningen (MeteoSwiss) |
| 2 | `niederschlag` | `float64` | `0.00` / `0.09` / `23.50` | Hourly precipitation (mm) at Basel-Binningen |
| 3 | `verkehr_vor_91_tagen` | `float64` | `488` / `9,946.23` / `21,448` | Sum of total vehicles (`Total`) across 17 stable stations, 91 days earlier |
| 4 | `lieferwagen_vor_91_tagen` | `float64` | `24` / `738.10` / `2,258` | Sum of delivery vans (`Lief`) across 17 stable stations, 91 days earlier |
| 5 | `auslastung_median_91` | `float64` | `0.00` / `36.95` / `100.00` | 8-week rolling median occupancy (%) of the **same car park** at the same weekday and hour (`91`–`140` days earlier) |
| 6 | `uhrzeit` | `int64` | `0` / `11.54` / `23` | Hour of day (`0`–`23`, `Europe/Zurich`) |
| 7 | `wochentag` | `int64` | `0` / `2.99` / `6` | Day of week (`0` = Monday … `6` = Sunday) |
| 8 | `monat` | `int64` | `1` / `6.71` / `12` | Month (`1`–`12`) |
| 9 | `wochenende` | `bool` | `28.54%` `True` | `True` on Saturday/Sunday (`wochentag >= 5`) |
| 10 | `feiertag_ch` | `bool` | `2.40%` `True` | Public holiday in Basel-Stadt (`CH-BS`) |
| 11 | `feiertag_de` | `bool` | `3.21%` `True` | Public holiday in Baden-Württemberg (`DE-BW`) |
| 12 | `feiertag_fr` | `bool` | `3.06%` `True` | Public holiday in France (`FR`) |
| 13 | `schulfrei` | `bool` | `33.19%` `True` | Basel school holidays & school-free days (incl. manual 2023–2024 dates) |
| 14 | `herbstmesse` | `bool` | `3.87%` `True` | Basler Herbstmesse days (rule-based) |
| 15 | `fasnacht` | `bool` | `0.84%` `True` | Basler Fasnacht Mon–Wed (Easter − 41d rule) |
| 16 | `weihnachtsmarkt` | `bool` | `5.93%` `True` | Basler Weihnachtsmarkt (Thu before 1st Advent – Dec 23) |
| 17 | `fantasy_basel` | `bool` | `0.94%` `True` | Fantasy Basel (Ascension Thu – Sat, Easter + 39d..41d) |
| 18–32 | `id_baselparkhaus*` (15 cols) | `bool` | One `True` per row | One-hot encoding of car park ID: `aeschen`, `anfos`, `badbahnhof`, `bahnhofsued`, `centralbahn`, `city`, `clarahuus`, `claramatte`, `elisabethen`, `europe`, `kunstmuseum`, `messe`, `rebgasse`, `steinen`, `storchen` |

**8 CSV columns intentionally excluded from `X`:**
* `auslastungen` → used as target `y` (`0.00%` – `100.00%`)
* `auslastung_vor_91_tagen` → single-day occupancy (%) 91 days earlier (`0.00%` – `100.00%`, mean `37.39%`); kept in `parkhaus_stunden.csv` for `02_explorativ.ipynb` (Section 6.1 lag-echo analysis) and identical `dropna()` row counts, while the model uses `auslastung_median_91` instead
* `free`, `total` → would leak the answer (`auslastungen = (total - free) / total * 100`) and `free` is unknown in the future
* `title`, `id` → `title` duplicates `id`, and `id` is replaced by the 15 `id_*` dummy columns
* `stunde`, `datum` → raw timestamp/date strings not usable directly by the regressor

---

### 3. Visualized sample of the actual `X` table fed to `forest_app.fit(X, y)`

Below are real rows from `X` (`341,699 × 32`) alongside the target `y`: three midnight rows from the start of the dataset (`2023-04-02 00:00`) and a daytime Herbstmesse row (`2026-10-26 14:00` at Parkhaus City). Notice how weather, traffic, and calendar columns repeat identically across car parks at the same hour, while `auslastung_median_91` and the `id_*` flags identify the specific car park:

| Row context (not in `X`) | `y` (`auslastungen`) | `temperatur` | `niederschlag` | `verkehr_vor_91_tagen` | `lieferwagen_vor_91_tagen` | `auslastung_median_91` | `uhrzeit` | `wochentag` | `monat` | `wochenende` | `feiertag_ch` | `feiertag_de` | `feiertag_fr` | `schulfrei` | `herbstmesse` | `fasnacht` | `weihnachtsmarkt` | `fantasy_basel` | `id_...aeschen` | `id_...badbahnhof` | `id_...city` | *(other 12 `id_*`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| *2023-04-02 00:00 · Aeschen* | `9.47` | `7.8` | `0.8` | `4364.0` | `138.0` | `15.79` | `0` | `6` | `4` | `True` | `False` | `False` | `False` | `True` | `False` | `False` | `False` | `False` | **`True`** | `False` | `False` | `False` |
| *2023-04-02 00:00 · Bad. Bahnhof* | `75.33` | `7.8` | `0.8` | `4364.0` | `138.0` | `81.73` | `0` | `6` | `4` | `True` | `False` | `False` | `False` | `True` | `False` | `False` | `False` | `False` | `False` | **`True`** | `False` | `False` |
| *2023-04-02 00:00 · City* | `14.54` | `7.8` | `0.8` | `4364.0` | `138.0` | `15.80` | `0` | `6` | `4` | `True` | `False` | `False` | `False` | `True` | `False` | `False` | `False` | `False` | `False` | `False` | **`True`** | `False` |
| *2026-10-26 14:00 · City* | `99.91` | `13.4` | `0.0` | `15644.0` | `1405.0` | `79.62` | `14` | `0` | `10` | `False` | `False` | `False` | `False` | `False` | **`True`** | `False` | `False` | `False` | `False` | `False` | **`True`** | `False` |
