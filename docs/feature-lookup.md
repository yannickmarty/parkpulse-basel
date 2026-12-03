### 1. How the 3 notebooks feed the models

1. **[01_daten.ipynb]** builds and saves [parkhaus_stunden.csv]: **`390,800` rows × `25` columns** (`2023-04-02 00:00` to `2026-11-08 21:00`, **15** car parks, after the `>24h` stuck-sensor filter and the two 8-week rolling medians).
2. **[02_explorativ.ipynb]** only visualizes and checks `parkhaus_stunden.csv` (it does not change or save any data).
3. **[03_modelle.ipynb]** sorts by `stunde`, creates the categorical `parkhaus_id` (plus one-hot `id_*` dummies for the other models), selects **`18` features** per horizon to predict **`y = auslastungen`**, and saves the final **2-tier `HistGradientBoostingRegressor` models** (`~2.0 MB` each, retrained on all `390,800` rows):
   * **`models/parkhaus_modell_lang.joblib`** (`8–91` days ahead, uses `auslastung_median_91`; fixed `2026-01-01` split: **`12.03` RMSE / `7.97` MAE**)
   * **`models/parkhaus_modell_kurz.joblib`** (`1–7` days ahead, uses `auslastung_median_7`; fixed `2026-01-01` split: **`11.07` RMSE / `7.14` MAE**)
4. **[app/app.py]** builds the same 18 features for the next 91 days and uses `modell_kurz` for the next 7 days and `modell_lang` after that.

---

### 2. All 18 features of the 2-tier `HistGradientBoostingRegressor` models (`modell_*.feature_names_in_`)

| # | Feature name | Type | Min / Mean / Max (or `True` share) | Meaning / Origin (`01_daten.ipynb`) |
|---:|---|---|---|---|
| 1 | `temperatur` | `float64` | `-8.80` / `13.37` / `38.70` | Hourly temperature (°C) at Basel-Binningen (MeteoSwiss) |
| 2 | `niederschlag` | `float64` | `0.00` / `0.09` / `23.50` | Hourly precipitation (mm) at Basel-Binningen |
| 3 | `auslastung_median_91` *(Long model, days 8–91)* **OR** `auslastung_median_7` *(Short model, days 1–7)* | `float64` | `91d`: `0.00` / `37.30` / `100.00` · `7d`: `0.00` / `36.87` / `100.00` | 8-week median occupancy (%) of the **same car park** at the same weekday and hour (`91..140` days before for Long; `7..56` days before for Short, fallback to `auslastung_median_91` if empty) |
| 4 | `uhrzeit` | `int64` | `0` / `11.53` / `23` | Hour of day (`0`–`23`, `Europe/Zurich`) |
| 5 | `wochentag` | `int64` | `0` / `3.00` / `6` | Day of week (`0` = Monday … `6` = Sunday) |
| 6 | `monat` | `int64` | `1` / `6.51` / `12` | Month (`1`–`12`) |
| 7 | `wochenende` | `bool` | `28.56%` `True` | `True` on Saturday/Sunday |
| 8 | `feiertag_ch` | `bool` | `2.53%` `True` | Public holiday in the canton Basel-Stadt (`CH-BS`) |
| 9 | `feiertag_de` | `bool` | `3.31%` `True` | Public holiday in Baden-Württemberg (`DE-BW`) |
| 10 | `feiertag_fr` | `bool` | `3.03%` `True` | Public holiday in France (`FR`, the same in the whole country) |
| 11 | `schulfrei` | `bool` | `32.67%` `True` | School holidays and school-free days Basel-Stadt (incl. dates for 2023–2024 added by hand) |
| 12 | `herbstmesse` | `bool` | `3.67%` `True` | Basler Herbstmesse (Saturday before 30 October + 15 days, rule-based) |
| 13 | `fasnacht` | `bool` | `0.79%` `True` | Basler Fasnacht Monday–Wednesday (Easter − 41 days) |
| 14 | `weihnachtsmarkt` | `bool` | `6.12%` `True` | Basler Weihnachtsmarkt (Thursday before the 1st Advent – 23 December) |
| 15 | `fantasy_basel` | `bool` | `0.90%` `True` | Fantasy Basel (Ascension Thursday – Saturday, Easter + 39..41 days) |
| 16 | `grosse_messe` | `bool` | `1.37%` `True` | Big trade fairs Swissbau (January, even years) and Igeho (November, odd years), **dates entered by hand** (same list in `app/app.py`) |
| 17 | `heiligabend` | `bool` | `0.23%` `True` | Christmas Eve (24 December, not a public holiday) |
| 18 | `parkhaus_id` | `category` | 15 car park IDs | Car park as one category column (`aeschen`, `anfos`, `badbahnhof`, `bahnhofsued`, `centralbahn`, `city`, `clarahuus`, `claramatte`, `elisabethen`, `europe`, `kunstmuseum`, `messe`, `rebgasse`, `steinen`, `storchen`). *(For the other models in `03_modelle.ipynb` – Linear Regression, Decision Tree, Random Forest, Gradient Boosting – replaced by 15 one-hot `id_*` columns → `32` features in total.)* |

**Columns in the CSV that are NOT model inputs:**
* `auslastungen` → target `y` (`0.00%` – `100.00%`, mean `37.43%`)
* `auslastung_median_7` / `auslastung_median_91` → each model only uses the median of its own horizon (`91` in Long, `7` in Short), so no model sees data that wouldn't be available at forecast time
* `free`, `total` → would give away the answer (`auslastungen = (total - free) / total * 100`), and `free` is unknown in the future
* `title`, `id` → `title` duplicates `id`, and `id` is used as `parkhaus_id` (or as 15 `id_*` dummies)
* `stunde`, `datum` → raw time stamp and date, already represented by the time features

**Removed from the data (see `01_daten.ipynb` and `docs/exp-documentation.md`):**
* `verkehr_vor_91_tagen`, `lieferwagen_vor_91_tagen` → traffic counts, removed in Test 6 (no benefit, not available in the app). The code is kept in the appendix of `01_daten.ipynb` and saves `verkehr_stunden.csv` separately.
* `auslastung_vor_91_tagen` → single-day occupancy 91 days before, replaced by the 8-week median (Test 3) and removed from the table.

---

### 3. Example rows of the table `X_cat` / `X_cat_kurz`

Real rows from `parkhaus_stunden.csv`: Parkhaus City during the Herbstmesse and Parkhaus Messe on the first day of the Igeho 2023. Weather and calendar columns are the same for all car parks at the same hour; `auslastung_median_91` / `auslastung_median_7` and `parkhaus_id` belong to the specific car park.

| Row context (not in `X`) | `y` (`auslastungen`) | `temperatur` | `niederschlag` | `auslastung_median_91` *(Long)* | `auslastung_median_7` *(Short)* | `uhrzeit` | `wochentag` | `monat` | `wochenende` | `feiertag_ch` | `feiertag_de` | `feiertag_fr` | `schulfrei` | `herbstmesse` | `fasnacht` | `weihnachtsmarkt` | `fantasy_basel` | `grosse_messe` | `heiligabend` | `parkhaus_id` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| *2026-10-26 14:00* | `99.91` | `13.4` | `0.0` | `79.62` | `81.01` | `14` | `0` | `10` | `False` | `False` | `False` | `False` | `False` | **`True`** | `False` | `False` | `False` | `False` | `False` | `baselparkhauscity` |
| *2023-11-18 14:00* | `100.00` | `7.0` | `0.0` | `37.80` | `31.88` | `14` | `5` | `11` | `True` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | `False` | **`True`** | `False` | `baselparkhausmesse` |

The second row shows why `grosse_messe` helps: the medians from the past (`38%` and `32%`) expect a quiet Saturday, but during the Igeho the Parkhaus Messe is full.
