### 1. How the 3 notebooks feed the models

1. **[01_daten.ipynb]** builds and saves [parkhaus_stunden.csv]: **`341,699` rows × `26` columns** (`2023-04-02 00:00` to `2026-11-25 00:00`, **15** car parks, after generalized `>24h` stuck-sensor filtering and dual-horizon 8-week rolling medians).
2. **[02_explorativ.ipynb]** only visualizes and checks `parkhaus_stunden.csv` (it does not modify or export any data).
3. **[03_modelle.ipynb]** sorts by `stunde`, creates a native categorical `parkhaus_id` (plus one-hot `id_*` dummies for the 4 baseline models), selects **`16` features** per horizon (excluding traffic lags due to train–serve skew) to predict **`y = auslastungen`**, and trains our final **2-tier `HistGradientBoostingRegressor` models** (`0.51 MB` each, `1.02 MB` total — retrained on all `341,699` rows):
   * **`models/parkhaus_modell_lang.joblib`** (`8–91` days ahead, uses `auslastung_median_91`; fixed `2026-01-01` split: **`11.779` RMSE / `7.792` MAE**)
   * **`models/parkhaus_modell_kurz.joblib`** (`1–7` days ahead, uses `auslastung_median_7`; fixed `2026-01-01` split: **`10.998` RMSE / `7.030` MAE**)

---

### 2. All 16 features passed into the 2-Tier `HistGradientBoostingRegressor` models (`modell_*.feature_names_in_`)

Verified directly from `models/parkhaus_modell_lang.joblib` (`n_features_in_ = 16`), `models/parkhaus_modell_kurz.joblib` (`n_features_in_ = 16`), and `parkhaus_stunden.csv`:

| # | Feature name | Type | Min / Mean / Max (or `True` share) | Meaning / Origin (`01_daten.ipynb`) |
|---:|---|---|---|---|
| 1 | `temperatur` | `float64` | `-8.80` / `13.63` / `38.70` | Hourly temp (°C) at Basel-Binningen (MeteoSwiss) |
| 2 | `niederschlag` | `float64` | `0.00` / `0.09` / `23.50` | Hourly precipitation (mm) at Basel-Binningen |
| 3 | `auslastung_median_91` *(Long model, days 8–91)* **OR** `auslastung_median_7` *(Short model, days 1–7)* | `float64` | `91d`: `0.00` / `36.95` / `100.00` · `7d`: `0.00` / `36.53` / `100.00` | 8-week rolling median occupancy (%) of the **same car park** at the same weekday and hour (`91..140` days prior for Long; `7..56` days prior for Short, causal fallback to `auslastung_median_91`) |
| 4 | `uhrzeit` | `int64` | `0` / `11.54` / `23` | Hour of day (`0`–`23`, `Europe/Zurich`) |
| 5 | `wochentag` | `int64` | `0` / `2.99` / `6` | Day of week (`0` = Monday … `6` = Sunday) |
| 6 | `monat` | `int64` | `1` / `6.71` / `12` | Month (`1`–`12`) |
| 7 | `wochenende` | `bool` | `28.54%` `True` | `True` on Saturday/Sunday (`wochentag >= 5`) |
| 8 | `feiertag_ch` | `bool` | `2.40%` `True` | Public holiday in Basel-Stadt (`CH-BS`) |
| 9 | `feiertag_de` | `bool` | `3.21%` `True` | Public holiday in Baden-Württemberg (`DE-BW`) |
| 10 | `feiertag_fr` | `bool` | `3.06%` `True` | Public holiday in France (`FR`) |
| 11 | `schulfrei` | `bool` | `33.19%` `True` | Basel school holidays & school-free days (incl. manual 2023–2024 dates) |
| 12 | `herbstmesse` | `bool` | `3.87%` `True` | Basler Herbstmesse days (rule-based) |
| 13 | `fasnacht` | `bool` | `0.84%` `True` | Basler Fasnacht Mon–Wed (Easter − 41d rule) |
| 14 | `weihnachtsmarkt` | `bool` | `5.93%` `True` | Basler Weihnachtsmarkt (Thu before 1st Advent – Dec 23) |
| 15 | `fantasy_basel` | `bool` | `0.94%` `True` | Fantasy Basel (Ascension Thu – Sat, Easter + 39d..41d) |
| 16 | `parkhaus_id` | `category` | 15 car park IDs | Native categorical car park ID (`aeschen`, `anfos`, `badbahnhof`, `bahnhofsued`, `centralbahn`, `city`, `clarahuus`, `claramatte`, `elisabethen`, `europe`, `kunstmuseum`, `messe`, `rebgasse`, `steinen`, `storchen`). *(For the 4 baseline models—LinReg, Tree, RF, GBDT—replaced by 15 one-hot `id_*` columns → `30` features total.)* |

<!-- Temporarily commented out while deciding whether to permanently remove traffic from 01_daten.ipynb:
| — | `verkehr_vor_91_tagen` | `float64` | `488` / `9,946.23` / `21,448` | Sum of total vehicles (`Total`) across 17 stable stations, 91 days earlier |
| — | `lieferwagen_vor_91_tagen` | `float64` | `24` / `738.10` / `2,258` | Sum of delivery vans (`Lief`) across 17 stable stations, 91 days earlier |
-->

**CSV columns excluded from model inputs `X_cat` / `X_cat_kurz`:**
* `auslastungen` → target `y` (`0.00%` – `100.00%`)
* `verkehr_vor_91_tagen`, `lieferwagen_vor_91_tagen` → **currently commented out in `03_modelle.ipynb`** (train–serve skew: replaced by static averages in the old app, and Run 6 audit proved they added variance; kept in `parkhaus_stunden.csv` for now so `02_explorativ.ipynb` stays intact while final retention in `01_daten.ipynb` is decided)
* `auslastung_vor_91_tagen` → single-day occupancy (%) 91 days earlier (`0.00%` – `100.00%`, mean `37.39%`); kept in `parkhaus_stunden.csv` for `02_explorativ.ipynb` (Section 6.1 lag-echo analysis) and identical `dropna()` row counts
* `auslastung_median_7` / `auslastung_median_91` → each model uses only its own horizon lag (`91` in Long, `7` in Short) to guarantee zero leakage
* `free`, `total` → would leak the answer (`auslastungen = (total - free) / total * 100`) and `free` is unknown in the future
* `title`, `id` → `title` duplicates `id`, and `id` is passed as categorical `parkhaus_id` (or 15 `id_*` dummies for baselines)
* `stunde`, `datum` → raw timestamp/date strings not usable directly by the regressor

---

### 3. Visualized sample of the actual `X_cat` / `X_cat_kurz` table fed to `HistGradientBoostingRegressor`

Below are real rows from `parkhaus_stunden.csv` (`341,699 × 26`) alongside the target `y`: three midnight rows from the start of the dataset (`2023-04-02 00:00`) and a daytime Herbstmesse row (`2026-10-26 14:00` at Parkhaus City). Weather and calendar columns repeat identically across car parks at the same hour, while `auslastung_median_91` / `auslastung_median_7` and `parkhaus_id` identify the specific car park:

| Row context (not in `X`) | `y` (`auslastungen`) | `temperatur` | `niederschlag` | `auslastung_median_91` *(Long)* | `auslastung_median_7` *(Short)* | `uhrzeit` | `wochentag` | `monat` | `wochenende` | `feiertag_ch` | `feiertag_de` | `feiertag_fr` | `schulfrei` | `herbstmesse` | `fasnacht` | `weihnachtsmarkt` | `fantasy_basel` | `parkhaus_id` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| *2023-04-02 00:00* | `9.47` | `7.8` | `0.8` | `15.79` | `7.37` | `0` | `6` | `4` | `True` | `False` | `False` | `False` | `True` | `False` | `False` | `False` | `False` | `baselparkhausaeschen` |
| *2023-04-02 00:00* | `75.33` | `7.8` | `0.8` | `81.73` | `64.27` | `0` | `6` | `4` | `True` | `False` | `False` | `False` | `True` | `False` | `False` | `False` | `False` | `baselparkhausbadbahnhof` |
| *2023-04-02 00:00* | `14.54` | `7.8` | `0.8` | `15.80` | `11.76` | `0` | `6` | `4` | `True` | `False` | `False` | `False` | `True` | `False` | `False` | `False` | `False` | `baselparkhauscity` |
| *2026-10-26 14:00* | `99.91` | `13.4` | `0.0` | `79.62` | `81.01` | `14` | `0` | `10` | `False` | `False` | `False` | `False` | `False` | **`True`** | `False` | `False` | `False` | `baselparkhauscity` |
