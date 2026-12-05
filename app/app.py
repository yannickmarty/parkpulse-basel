# ParkPulse Basel – Streamlit app
#
# Planning and monitoring tool for the car parks of the city of Basel.
# The app predicts the occupancy of every car park for the next 91 days (3 months)
# and shows the live occupancy from the open data portal of Basel (data.bs.ch).
#
# Start the app from the project folder (parkpulse-basel) in the terminal with:
#   streamlit run app/app.py
#
# Before the first start, run notebook 03 until the end once. It saves the trained model in models/.

import datetime as dt
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests
import joblib
import holidays
import matplotlib.pyplot as plt
import streamlit as st
from dateutil.easter import easter


# ----------------------------------------------------------------------------------
# 1. Settings
# ----------------------------------------------------------------------------------

# Title of the browser tab. layout="wide" uses the whole width of the screen.
st.set_page_config(page_title="ParkPulse Basel", page_icon=":material/local_parking:", layout="wide")

# The 2-tier HistGB models use 8-week rolling occupancy medians from 7 days before (days 1–7)
# and 91 days before (days 8–91). That's why we can make forecasts up to 91 days ahead.
TAGE_VORAUS = 91
KURZ_HORIZONT_TAGE = 7

# Staff planning (example rule, the city can change it):
# 1 person per shift is always there, plus 1 more person for every 250 occupied spaces.
PLAETZE_PRO_PERSON = 250

# Tariffs in CHF per hour (Tarifordnung Parkhäuser Basel-Stadt, cantonal car parks City, Elisabethen, Steinen).
# The private car parks have their own tariffs, so the revenue in the app is an estimate.
TARIF_NACHT = 1.0     # Monday to Saturday, 00:00–08:00
TARIF_TAG = 3.0       # Monday to Saturday, 08:00–17:00
TARIF_ABEND = 2.0     # Monday to Saturday, 17:00–24:00
TARIF_SONNTAG = 1.0   # Sundays and public holidays, the whole day

# We only redirect traffic to a car park that still has at least this many free spaces
MIN_FREIE_PLAETZE = 20

# Business hours for tradespeople and suppliers (7:00 to 19:00)
GESCHAEFTSZEIT_START = 7
GESCHAEFTSZEIT_ENDE = 18   # last hour that starts before 19:00

# Base address of the API of the open data portal Basel-Stadt
API = "https://data.bs.ch/api/explore/v2.1/catalog/datasets/"

# Project folder (parkpulse-basel). __file__ is this file (app/app.py), .parent.parent goes up two levels.
# With this, the app finds the data and the models, no matter from which folder it is started.
ORDNER = Path(__file__).parent.parent

# Today in Swiss time (the server of Streamlit Cloud runs in UTC, so we set the time zone)
heute = pd.Timestamp.now(tz="Europe/Zurich").date()


# ----------------------------------------------------------------------------------
# 2. Load our data and the model
# ----------------------------------------------------------------------------------
# Streamlit runs the whole script again every time the user clicks something.
# @st.cache_data / @st.cache_resource remember the result, so the data is only loaded once (lecture: "Caching").

@st.cache_data
def daten_laden():
    # Same table as in notebooks 02 and 03 (created in notebook 01)
    # .csv.gz = compressed csv (7 MB instead of 91 MB), pandas unzips it automatically
    df = pd.read_csv(ORDNER / "data/processed/parkhaus_stunden.csv.gz")
    df["stunde"] = pd.to_datetime(df["stunde"], utc=True).dt.tz_convert("Europe/Zurich")
    return df


@st.cache_resource
def modelle_laden():
    # Both tuned HistGradientBoosting models saved at the end of notebook 03 (~1 MB each):
    # - modell_kurz: short-horizon forecasts (next 7 days, uses auslastung_median_7)
    # - modell_lang: long-horizon forecasts (days 8–91, uses auslastung_median_91)
    modell_kurz = joblib.load(ORDNER / "models/parkhaus_modell_kurz.joblib")
    modell_lang = joblib.load(ORDNER / "models/parkhaus_modell_lang.joblib")
    return modell_kurz, modell_lang


df = daten_laden()
modell_kurz, modell_lang = modelle_laden()

# List of all car parks with their capacity (we take the highest capacity, same as the correction in notebook 01)
parkhaeuser = df.groupby(["id", "title"], as_index=False)["total"].max()

# For some features we don't know the future value. Then we use the typical value from the last 12 months.
letztes_jahr = df[df["stunde"] >= df["stunde"].max() - pd.Timedelta(days=365)]

# Typical weather per month and hour (e.g. December at 14:00)
wetter_typisch = df.groupby(["monat", "uhrzeit"], as_index=False)[["temperatur", "niederschlag"]].mean()
wetter_typisch = wetter_typisch.rename(columns={"temperatur": "temperatur_typisch",
                                                "niederschlag": "niederschlag_typisch"})

# Typical occupancy per car park, weekday and hour (used as fallback and baseline in charts)
belegung_typisch = letztes_jahr.groupby(["id", "wochentag", "uhrzeit"], as_index=False)["auslastungen"].mean()
belegung_typisch = belegung_typisch.rename(columns={"auslastungen": "belegung_typisch"})


# ----------------------------------------------------------------------------------
# 3. Get the newest data from the web APIs
# ----------------------------------------------------------------------------------
# ttl = "time to live": after this many seconds, the data is loaded again from the API.
# If an API doesn't answer, these functions stop with an error. Streamlit doesn't save errors in the cache,
# so we catch the error where we call the function (try / except) and the app tries the API again later.

@st.cache_data(ttl=86400)
def standorte_laden():
    # Location of every car park (data.bs.ch, dataset 100044, same as in notebook 01)
    standorte = pd.read_csv(API + "100044/exports/csv?select=id,geo_point_2d", sep=";")
    standorte = standorte.dropna()
    # Location "47.56, 7.58" -> two columns lat and lon
    standorte[["lat", "lon"]] = standorte["geo_point_2d"].str.split(",", expand=True).astype(float)
    return standorte[["id", "lat", "lon"]]


@st.cache_data(ttl=60)
def live_daten_laden():
    # Live occupancy of all car parks (data.bs.ch, dataset 100088, updated every minute)
    live = pd.read_csv(API + "100088/exports/csv", sep=";")

    # Use our corrected capacity from notebook 01 instead of the capacity of the API
    # (e.g. Centralbahn: 315.5 instead of 287, otherwise the occupancy can be negative).
    # The merge also removes car parks that are not in our model (Post Basel and the empty test row "Parkhaus").
    live = live.drop(columns="total")
    live = pd.merge(live, parkhaeuser[["id", "total"]], on="id")
    live = live.dropna(subset=["free"])

    # Occupancy in % (same formula as in notebook 01), between 0 and 100
    live["auslastung"] = ((live["total"] - live["free"]) / live["total"] * 100).clip(0, 100)

    # Location "47.56, 7.58" -> two columns lat and lon (for the map)
    live[["lat", "lon"]] = live["geo_point_2d"].str.split(",", expand=True).astype(float)

    # Time of the last measurement in Swiss time
    live["published"] = pd.to_datetime(live["published"], utc=True).dt.tz_convert("Europe/Zurich")
    return live


def rolling_median_berechnen(belegung, start_tage, spaltenname):
    # Move every historical day forward by start_tage, start_tage+7, ..., start_tage+49 (8 weeks)
    # and take the median per car park, date and hour (same causal logic as notebook 01).
    alle_lags = []
    for woche in range(8):
        tage = start_tage + woche * 7
        hilfs = belegung.copy()
        hilfs["datum"] = hilfs["datum"] + dt.timedelta(days=tage)
        alle_lags.append(hilfs)

    median_tabelle = pd.concat(alle_lags, ignore_index=True)
    median_tabelle = median_tabelle.groupby(["id", "datum", "uhrzeit"], as_index=False)["auslastungen"].median()
    return median_tabelle.rename(columns={"auslastungen": spaltenname})


@st.cache_data(ttl=3600)
def belegung_medians_laden(heute):
    # Occupancy of all car parks in the last 140 days (data.bs.ch, dataset 100014, same as in notebook 01).
    # From this single API download, we:
    # 1) Apply the exact same >24h stuck-sensor filter as notebook 01 so frozen counters do not pollute forecasts
    # 2) Detect car parks whose sensor is currently frozen (>24h unchanged) or offline (>2 days stale)
    # 3) Compute BOTH 8-week rolling medians:
    #    - auslastung_median_7 (7..56 days before) for the short-horizon model (next 7 days)
    #    - auslastung_median_91 (91..140 days before) for the long-horizon model (days 8–91)
    parameter = {"select": "published, id, free",
                 "where": f"published >= date'{heute - dt.timedelta(days=TAGE_VORAUS + 49)}'",
                 "timezone": "Europe/Zurich"}
    # urlencode turns the parameters into a valid web address (e.g. spaces become %20)
    url = API + "100014/exports/csv?" + urlencode(parameter)
    belegung = pd.read_csv(url, sep=";")

    belegung["stunde"] = pd.to_datetime(belegung["published"], utc=True).dt.tz_convert("Europe/Zurich")

    # Extract local date and hour first (before shifting), so daylight saving time stays accurate
    belegung["datum"] = belegung["stunde"].dt.date
    belegung["uhrzeit"] = belegung["stunde"].dt.hour

    # One value per car park and hour (average, same as in notebook 01)
    belegung = belegung.groupby(["id", "datum", "uhrzeit"], as_index=False)["free"].mean()

    # Occupancy with our corrected capacity, exactly like in notebook 01 (the model was trained with these values).
    # The column "auslastungen" of the API uses the old capacity (e.g. Centralbahn 287 instead of 315.5).
    belegung = pd.merge(belegung, parkhaeuser[["id", "total"]], on="id")
    belegung["auslastungen"] = ((belegung["total"] - belegung["free"]) / belegung["total"] * 100).clip(0, 100)

    # Same >24h stuck-sensor / closed-garage filter as in notebook 01:
    # find consecutive runs where "free" does not change at all within the same car park.
    belegung = belegung.sort_values(["id", "datum", "uhrzeit"])
    belegung["wechsel"] = belegung["free"] != belegung.groupby("id")["free"].shift()
    belegung["serie"] = belegung["wechsel"].cumsum()
    belegung["laenge"] = belegung.groupby("serie")["free"].transform("size")

    # Separate the two sensor issues:
    # 1) veraltet_ids: feed stopped / closed (>2 days without new data, or missing completely from last 140 days) e.g. for Parkhaus Messe which got closed in november 2026 
    # 2) eingefroren_ids: feed still updating, but "free" stuck unchanged for >24h
    aktuell = belegung.groupby("id").tail(1)
    ist_veraltet = aktuell["datum"] < (heute - dt.timedelta(days=2))
    fehlende_ids = set(parkhaeuser["id"]) - set(aktuell["id"])
    veraltet_ids = set(aktuell.loc[ist_veraltet, "id"]) | fehlende_ids
    eingefroren_ids = set(aktuell.loc[(aktuell["laenge"] > 24) & (~ist_veraltet), "id"])

    # Remove >24h frozen sensor periods and impossible counter offset hours (free > adjusted total, same as in notebook 01)
    # before calculating rolling medians, so "phantom" free spaces do not turn into 0% and pull forecasts down.
    belegung = belegung[(belegung["laenge"] <= 24) & (belegung["free"] <= belegung["total"])]
    belegung = belegung.drop(columns=["free", "total", "wechsel", "serie", "laenge"])

    median_7 = rolling_median_berechnen(belegung, KURZ_HORIZONT_TAGE, "auslastung_median_7")
    median_91 = rolling_median_berechnen(belegung, TAGE_VORAUS, "auslastung_median_91")
    return median_7, median_91, eingefroren_ids, veraltet_ids


@st.cache_data(ttl=3600)
def wetter_prognose_laden():
    # Weather forecast for Basel for the next 16 days (open-meteo.com, free, no key needed)
    url = ("https://api.open-meteo.com/v1/forecast?latitude=47.56&longitude=7.59"
           "&hourly=temperature_2m,precipitation&timezone=Europe/Zurich&forecast_days=16")
    antwort = requests.get(url, timeout=10).json()   # the answer is JSON (like a Python dictionary)
    wetter = pd.DataFrame(antwort["hourly"])   # columns: time, temperature_2m, precipitation
    wetter["time"] = pd.to_datetime(wetter["time"])
    wetter["datum"] = wetter["time"].dt.date
    wetter["uhrzeit"] = wetter["time"].dt.hour
    wetter = wetter.rename(columns={"temperature_2m": "temperatur", "precipitation": "niederschlag"})
    return wetter[["datum", "uhrzeit", "temperatur", "niederschlag"]]


@st.cache_data(ttl=86400)
def schulfreie_tage_laden():
    # School holidays Basel-Stadt (data.bs.ch, dataset 100397, same as in notebook 01)
    # The dataset also contains the holidays of the next years.
    ferien = pd.read_csv(API + "100397/exports/csv", sep=";")

    # Same loop as in notebook 01: all days between start and end
    schulfreie_tage = []
    for index, zeile in ferien.iterrows():
        schulfreie_tage.extend(pd.date_range(zeile["start_date"], zeile["end_date"]).date)
    return schulfreie_tage


# ----------------------------------------------------------------------------------
# 4. Major Basel events (same logic and shared CSV as notebook 01)
# ----------------------------------------------------------------------------------

@st.cache_data
def events_kalender_laden():
    # Shared published event dates (Art Basel, Basel Tattoo, Swissbau / Igeho),
    # maintained in one table for both notebook 01 and this app.
    return pd.read_csv(ORDNER / "data/basel_events.csv")


def event_tage_aus_kalender(event_name):
    # Expand each (start_date, end_date) row for event_name into all calendar dates
    df_events = events_kalender_laden()
    auswahl = df_events[df_events["event"] == event_name]
    tage = []
    for index, zeile in auswahl.iterrows():
        tage.extend(pd.date_range(zeile["start_date"], zeile["end_date"]).date)
    return tage


def herbstmesse_tage(jahre):
    # Starts on the Saturday before 30 October and lasts until the Sunday two weeks later
    tage = []
    for jahr in jahre:
        tag_30_okt = dt.date(jahr, 10, 30)
        zurueck = (tag_30_okt.weekday() - 5) % 7
        if zurueck == 0:
            zurueck = 7
        start = tag_30_okt - dt.timedelta(days=zurueck)
        tage.extend(pd.date_range(start, start + dt.timedelta(days=15)).date)
    return tage


def fasnacht_tage(jahre):
    # Monday to Wednesday, the Monday is always 41 days before Easter Sunday
    tage = []
    for jahr in jahre:
        montag = easter(jahr) - dt.timedelta(days=41)
        tage.extend(pd.date_range(montag, montag + dt.timedelta(days=2)).date)
    return tage


def weihnachtsmarkt_tage(jahre):
    # Thursday before the 1st Sunday of Advent until 23 December
    tage = []
    for jahr in jahre:
        tag_25_dez = dt.date(jahr, 12, 25)
        advent_4 = tag_25_dez - dt.timedelta(days=tag_25_dez.weekday() + 1)
        advent_1 = advent_4 - dt.timedelta(days=21)
        start = advent_1 - dt.timedelta(days=3)
        ende = dt.date(jahr, 12, 23)
        tage.extend(pd.date_range(start, ende).date)
    return tage


def fantasy_basel_tage(jahre):
    # Ascension Thursday (39 days after Easter Sunday) to Saturday (3 days)
    tage = []
    for jahr in jahre:
        auffahrt = easter(jahr) + dt.timedelta(days=39)
        tage.extend(pd.date_range(auffahrt, auffahrt + dt.timedelta(days=2)).date)
    return tage


def heiligabend_tage(jahre):
    # Christmas Eve: always 24 December (not a public holiday, so the holidays package doesn't know it)
    tage = []
    for jahr in jahre:
        tage.append(dt.date(jahr, 12, 24))
    return tage


# ----------------------------------------------------------------------------------
# 5. The forecast and helper functions
# ----------------------------------------------------------------------------------
# We calculate the forecast ONCE for all car parks, all hours and the next 91 days.
# The tabs below only filter this one table (e.g. one car park and one day).

@st.cache_data(ttl=3600)
def prognose_berechnen(heute):
    # 5.1 Empty table: every car park x every day x every hour (15 car parks * 91 days * 24 hours)
    # how="cross" combines every row of the first table with every row of the second table
    tage = pd.DataFrame({"datum": pd.date_range(heute, periods=TAGE_VORAUS).date})
    stunden = pd.DataFrame({"uhrzeit": range(24)})
    tabelle = pd.merge(parkhaeuser, tage, how="cross")
    tabelle = pd.merge(tabelle, stunden, how="cross")

    # 5.2 Time features (same as in notebook 01)
    datum = pd.to_datetime(tabelle["datum"])
    tabelle["wochentag"] = datum.dt.day_of_week
    tabelle["monat"] = datum.dt.month
    tabelle["wochenende"] = tabelle["wochentag"] >= 5

    # 5.3 Public holidays, school holidays and big events (True / False, same as in notebook 01)
    jahre = [heute.year, heute.year + 1]
    tabelle["feiertag_ch"] = tabelle["datum"].isin(holidays.country_holidays("CH", subdiv="BS", years=jahre))
    tabelle["feiertag_de"] = tabelle["datum"].isin(holidays.country_holidays("DE", subdiv="BW", years=jahre))
    tabelle["feiertag_fr"] = tabelle["datum"].isin(holidays.country_holidays("FR", years=jahre))
    try:
        schulfreie_tage = schulfreie_tage_laden()
    except Exception:
        schulfreie_tage = []   # API not available -> no school holidays (the app tries again in one hour)
    tabelle["schulfrei"] = tabelle["datum"].isin(schulfreie_tage)
    tabelle["herbstmesse"] = tabelle["datum"].isin(herbstmesse_tage(jahre))
    tabelle["fasnacht"] = tabelle["datum"].isin(fasnacht_tage(jahre))
    tabelle["weihnachtsmarkt"] = tabelle["datum"].isin(weihnachtsmarkt_tage(jahre))
    tabelle["fantasy_basel"] = tabelle["datum"].isin(fantasy_basel_tage(jahre))
    tabelle["art_basel"] = tabelle["datum"].isin(event_tage_aus_kalender("art_basel"))
    tabelle["basel_tattoo"] = tabelle["datum"].isin(event_tage_aus_kalender("basel_tattoo"))
    tabelle["fachmesse"] = tabelle["datum"].isin(event_tage_aus_kalender("fachmesse"))
    tabelle["heiligabend"] = tabelle["datum"].isin(heiligabend_tage(jahre))

    # 5.4 Weather: forecast for the next 16 days, after that the typical weather
    try:
        wetter = wetter_prognose_laden()
    except Exception:
        wetter = pd.DataFrame(columns=["datum", "uhrzeit", "temperatur", "niederschlag"])   # only typical weather
    tabelle = pd.merge(tabelle, wetter, on=["datum", "uhrzeit"], how="left")
    tabelle = pd.merge(tabelle, wetter_typisch, on=["monat", "uhrzeit"], how="left")
    # fillna: where there is no forecast (empty), take the typical value
    tabelle["temperatur"] = tabelle["temperatur"].fillna(tabelle["temperatur_typisch"])
    tabelle["niederschlag"] = tabelle["niederschlag"].fillna(tabelle["niederschlag_typisch"])

    # 5.5 8-week rolling median occupancy baselines (7..56d and 91..140d before, single API call, >24h stuck-sensor filtered).
    # Causal fallback chain mirrors notebook 01: median_7 -> median_91 -> belegung_typisch.
    try:
        median_7, median_91, eingefroren_ids, veraltet_ids = belegung_medians_laden(heute)
    except Exception:
        # API not available -> empty tables, the fillna below then uses the typical occupancy
        median_7 = pd.DataFrame(columns=["id", "datum", "uhrzeit", "auslastung_median_7"])
        median_91 = pd.DataFrame(columns=["id", "datum", "uhrzeit", "auslastung_median_91"])
        eingefroren_ids, veraltet_ids = set(), set()
    tabelle = pd.merge(tabelle, median_91, on=["id", "datum", "uhrzeit"], how="left")
    tabelle = pd.merge(tabelle, median_7, on=["id", "datum", "uhrzeit"], how="left")
    tabelle = pd.merge(tabelle, belegung_typisch, on=["id", "wochentag", "uhrzeit"], how="left")
    tabelle["auslastung_median_91"] = tabelle["auslastung_median_91"].fillna(tabelle["belegung_typisch"])
    tabelle["auslastung_median_7"] = tabelle["auslastung_median_7"].fillna(tabelle["auslastung_median_91"])
    tabelle["sensor_eingefroren"] = tabelle["id"].isin(eingefroren_ids)
    tabelle["sensor_offline"] = tabelle["id"].isin(veraltet_ids)

    # 5.6 Native categorical car park ID (same as HistGradientBoosting in notebook 03)
    tabelle["parkhaus_id"] = tabelle["id"].astype("category")

    # 5.7 2-Tier Prediction:
    # - Next 7 days (today..today+6): short-horizon model (uses auslastung_median_7)
    # - Remaining days (today+7..today+90): long-horizon model (uses auslastung_median_91)
    # feature_names_in_ ensures the columns are always passed in the exact training order.
    kurz_grenze = heute + dt.timedelta(days=KURZ_HORIZONT_TAGE)
    ist_kurz = tabelle["datum"] < kurz_grenze

    tabelle["prognose"] = 0.0
    tabelle.loc[ist_kurz, "prognose"] = modell_kurz.predict(
        tabelle.loc[ist_kurz, modell_kurz.feature_names_in_]
    )
    tabelle.loc[~ist_kurz, "prognose"] = modell_lang.predict(
        tabelle.loc[~ist_kurz, modell_lang.feature_names_in_]
    )
    # Additive boosting can occasionally predict slightly below 0% or above 100% -> clip to physical range
    tabelle["prognose"] = tabelle["prognose"].clip(0, 100)

    # Expected free spaces (capacity minus occupied spaces)
    tabelle["freie_plaetze"] = (tabelle["total"] * (100 - tabelle["prognose"]) / 100).round()

    # 5.8 Expected revenue per hour = occupied spaces x tariff of this hour
    # First every hour gets the day tariff, then we overwrite night, evening and Sundays/holidays.
    tabelle["tarif"] = TARIF_TAG
    tabelle.loc[tabelle["uhrzeit"] < 8, "tarif"] = TARIF_NACHT
    tabelle.loc[tabelle["uhrzeit"] >= 17, "tarif"] = TARIF_ABEND
    tabelle.loc[(tabelle["wochentag"] == 6) | tabelle["feiertag_ch"], "tarif"] = TARIF_SONNTAG
    tabelle["umsatz"] = (tabelle["total"] - tabelle["freie_plaetze"]) * tabelle["tarif"]
    return tabelle


def distanz_km(lat1, lon1, lat2, lon2):
    # Distance in km as the crow flies.
    # In Basel, 1 degree of latitude is about 111 km and 1 degree of longitude about 75 km.
    # Inside a city, the Pythagorean theorem (a² + b² = c²) is exact enough.
    return (((lat1 - lat2) * 111) ** 2 + ((lon1 - lon2) * 75) ** 2) ** 0.5


def mit_distanz(tabelle, parkhaus_id):
    # Adds the column "distanz": how far (km) every car park in the table is from the car park parkhaus_id
    tabelle = pd.merge(tabelle, standorte, on="id", how="left")
    start = standorte[standorte["id"] == parkhaus_id]
    if len(start) == 0:
        tabelle["distanz"] = float("nan")   # no location (API not available) -> distance unknown
    else:
        tabelle["distanz"] = distanz_km(start["lat"].iloc[0], start["lon"].iloc[0], tabelle["lat"], tabelle["lon"])
    return tabelle


def stunden_text(stunden):
    # Turns a list of hours like [0, 1, 2, 7, 8] into a short text: "00:00–03:00, 07:00–09:00"
    bloecke = []
    for stunde in stunden:
        if len(bloecke) > 0 and stunde == bloecke[-1][1]:
            bloecke[-1][1] = stunde + 1          # the hour follows the last block -> make the block longer
        else:
            bloecke.append([stunde, stunde + 1])  # otherwise start a new block
    return ", ".join(f"{start:02d}:00–{ende:02d}:00" for start, ende in bloecke)


def besondere_tage_text(zeile):
    # Returns a comma-separated string of holidays/events on a day, or ""
    merkmale = []
    if zeile["feiertag_ch"]:
        merkmale.append("Holiday CH (Basel)")
    if zeile["feiertag_de"]:
        merkmale.append("Holiday DE")
    if zeile["feiertag_fr"]:
        merkmale.append("Holiday FR")
    if zeile["schulfrei"]:
        merkmale.append("School holidays")
    if zeile["herbstmesse"]:
        merkmale.append("Herbstmesse")
    if zeile["fasnacht"]:
        merkmale.append("Fasnacht")
    if zeile["weihnachtsmarkt"]:
        merkmale.append("Weihnachtsmarkt")
    if zeile["fantasy_basel"]:
        merkmale.append("Fantasy Basel")
    if zeile["art_basel"]:
        merkmale.append("Art Basel")
    if zeile["basel_tattoo"]:
        merkmale.append("Basel Tattoo")
    if zeile["fachmesse"]:
        merkmale.append("Major trade fair (Swissbau / Igeho)")
    if zeile["heiligabend"]:
        merkmale.append("Christmas Eve")
    return ", ".join(merkmale)


def plot_stil(fig, ax, gitter=True, cbar=None):
    # Match matplotlib text, ticks, legends, spines and colorbars to Streamlit's active theme (dark or light)
    ist_dunkel = getattr(st.context.theme, "type", "light") == "dark"
    text_farbe = "#E2E8F0" if ist_dunkel else "#0F172A"
    achse_farbe = "#475569" if ist_dunkel else "#CBD5E1"

    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)

    if gitter:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(achse_farbe)
        ax.spines["bottom"].set_color(achse_farbe)
        ax.grid(axis="y", linestyle=":", alpha=0.45, color=achse_farbe)
    else:
        for spine in ax.spines.values():
            spine.set_color(achse_farbe)

    ax.tick_params(colors=text_farbe)
    ax.xaxis.label.set_color(text_farbe)
    ax.yaxis.label.set_color(text_farbe)
    ax.title.set_color(text_farbe)

    legende = ax.get_legend()
    if legende is not None:
        for eintrag in legende.get_texts():
            eintrag.set_color(text_farbe)

    if cbar is not None:
        cbar.ax.tick_params(colors=text_farbe)
        cbar.ax.yaxis.label.set_color(text_farbe)
        cbar.outline.set_edgecolor(achse_farbe)


with st.spinner("Calculating the forecast for the next 3 months ..."):
    prognose = prognose_berechnen(heute)
    try:
        standorte = standorte_laden()
    except Exception:
        standorte = pd.DataFrame(columns=["id", "lat", "lon"])   # no locations -> distances unknown

# Separate the two sensor/status issues so every tab and table can distinguish them clearly
eingefroren_ids = set(prognose.loc[prognose["sensor_eingefroren"], "id"].unique())
offline_ids = set(prognose.loc[prognose["sensor_offline"], "id"].unique())
eingefroren_titel = set(prognose.loc[prognose["sensor_eingefroren"], "title"].unique())
offline_titel = set(prognose.loc[prognose["sensor_offline"], "title"].unique())
defekte_titel = eingefroren_titel | offline_titel

SENSOR_LEGENDE = (
    "**Legend:**  \n"
    "⚠ **Frozen sensor:** Live counter unchanged for >24h while reporting `offen` (filtered out as in notebook 01).  \n"
    "⊘ **Closed / offline:** Car park is closed (`zu`) or data feed stopped (>2 days stale).  \n"
    "*Forecasts for both automatically use clean historical fallback baselines.*"
)


def titel_mit_warnung(name):
    if name in offline_titel:
        return f"⊘ {name}"
    if name in eingefroren_titel:
        return f"⚠ {name}"
    return name


def zeige_sensor_hinweis(name):
    if name in offline_titel:
        st.info(":material/block: **Closed / offline feed:** No recent sensor data (>2 days stale) — "
                "this forecast uses clean historical fallback baselines.")
    elif name in eingefroren_titel:
        st.warning(":material/warning: **Frozen sensor:** Live counter has been unchanged for >24h. "
                   "Frozen readings were filtered out (matching notebook 01) and historical fallback baselines are used.")


# ----------------------------------------------------------------------------------
# 6. Sidebar: the inputs of the user
# ----------------------------------------------------------------------------------

st.sidebar.title(":material/local_parking: ParkPulse Basel")
st.sidebar.write("Planning and monitoring tool for the car parks of the city of Basel.")

titel = st.sidebar.selectbox("Car park", parkhaeuser["title"])

# Quick date jump buttons
max_datum = heute + dt.timedelta(days=TAGE_VORAUS - 1)
if "datum_auswahl" not in st.session_state:
    st.session_state["datum_auswahl"] = heute

b1, b2, b3 = st.sidebar.columns(3)
if b1.button("Today"):
    st.session_state["datum_auswahl"] = heute
if b2.button("Tomorrow"):
    st.session_state["datum_auswahl"] = min(heute + dt.timedelta(days=1), max_datum)
samstag_tage = (5 - heute.weekday()) % 7 or 7
if b3.button("Next Sat"):
    st.session_state["datum_auswahl"] = min(heute + dt.timedelta(days=samstag_tage), max_datum)

datum = st.sidebar.date_input("Date", min_value=heute, max_value=max_datum,
                              key="datum_auswahl", format="DD.MM.YYYY")

with st.sidebar.expander(":material/tune: Thresholds & buffers", expanded=True):
    voll = st.slider("Car park counts as full from (%)", 70, 100, 90)
    leer = st.slider("Car park counts as empty below (%)", 0, 50, 25)
    puffer = st.slider("Safety buffer for reservations (% of capacity)", 0, 30, 15,
                       help="These spaces are never released, because the forecast can be wrong.")

st.sidebar.caption("Model: 2-tier HistGradientBoosting (notebook 03). "
                   "Average error (MAE): ~6.7 pp (next 7 days) / ~7.7 pp (days 8–91).")


# ----------------------------------------------------------------------------------
# 7. The six tabs of the app
# ----------------------------------------------------------------------------------

tab_tag, tab_alle, tab_vergleich, tab_plan, tab_events, tab_live = st.tabs([
    ":material/today: Daily forecast",
    ":material/map: All car parks",
    ":material/compare_arrows: Compare car parks",
    ":material/calendar_month: 3-month planning",
    ":material/celebration: Events & patterns",
    ":material/sensors: Live"
])


# ---------- Tab 1: forecast for one car park and one day ----------
with tab_tag:
    tag = prognose[(prognose["title"] == titel) & (prognose["datum"] == datum)].sort_values("uhrzeit")
    kapazitaet = round(tag["total"].iloc[0])   # some capacities have .5 after the correction in notebook 01

    st.header(f"{titel} – {datum:%A, %d.%m.%Y}")

    # Show clearly whether the chosen date uses the 1–7d short-horizon or 8–91d long-horizon model
    if datum < heute + dt.timedelta(days=KURZ_HORIZONT_TAGE):
        st.caption("Active model: Short-horizon HistGB (days 1–7, 8-week 7-day rolling baseline · ~6.7 pp avg. error).")
    else:
        st.caption("Active model: Long-horizon HistGB (days 8–91, 8-week 91-day rolling baseline · ~7.7 pp avg. error).")

    zeige_sensor_hinweis(titel)

    # Show special days, because they change the demand a lot
    besonders = besondere_tage_text(tag.iloc[0])
    if besonders != "":
        st.info("Special day: " + besonders)

    # Key figures of the day (including weather)
    spitze = tag.loc[tag["prognose"].idxmax()]
    temp_min, temp_max = tag["temperatur"].min(), tag["temperatur"].max()
    regen_summe = tag["niederschlag"].sum()

    spalte1, spalte2, spalte3, spalte4, spalte5, spalte6 = st.columns(6)
    spalte1.metric("Average occupancy", f"{tag['prognose'].mean():.0f} %")
    spalte2.metric(f"Peak (at {int(spitze['uhrzeit']):02d}:00)", f"{spitze['prognose']:.0f} %")
    spalte3.metric("Hours full", int((tag["prognose"] >= voll).sum()))
    spalte4.metric("Capacity", f"{kapazitaet} spaces")
    spalte5.metric("Expected revenue", f"CHF {tag['umsatz'].sum():,.0f}".replace(",", "'"))
    spalte6.metric("Weather", f"{temp_min:.0f}–{temp_max:.0f} °C", f"{regen_summe:.1f} mm rain", delta_color="off")
    st.caption("Revenue: rough estimate, every occupied space pays the hourly tariff "
               "(season tickets are not taken into account).")

    # Chart: occupancy over the day (with typical weekday baseline) or hourly revenue
    zeige_umsatz = st.checkbox("Show hourly revenue (CHF) instead of occupancy", value=False)

    fig, ax = plt.subplots(figsize=(10, 3.4))

    if zeige_umsatz:
        ax.bar(tag["uhrzeit"], tag["umsatz"], color="#3B82F6", width=0.65, label="Estimated revenue (CHF)")
        ax.set_ylabel("Revenue in CHF")
    else:
        ax.axhspan(voll, 105, color="#d62728", alpha=0.07)
        ax.plot(tag["uhrzeit"], tag["belegung_typisch"], color="#94A3B8", linestyle=":",
                linewidth=1.8, label="Typical weekday")
        ax.plot(tag["uhrzeit"], tag["prognose"], color="#d62728", marker="o",
                markersize=5, linewidth=2.2, label="Forecast")
        ax.fill_between(tag["uhrzeit"], tag["prognose"], color="#d62728", alpha=0.08)
        ax.axhline(voll, color="#d62728", linestyle="--", linewidth=1.2, label=f"Full ({voll} %)")
        ax.axhline(leer, color="#2e9e44", linestyle="--", linewidth=1.2, label=f"Empty ({leer} %)")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Occupancy in %")

    ax.set_xticks(range(24))
    ax.set_xlabel("Hour")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    plot_stil(fig, ax)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Recommended measures")
    links, rechts = st.columns(2)

    # Measure 1: redirect traffic if the car park will be full
    with links:
        st.markdown("**:material/traffic: Redirect traffic**")
        volle_stunden = tag[tag["prognose"] >= voll]["uhrzeit"].tolist()
        if len(volle_stunden) == 0:
            st.success("No redirection needed, the car park should not be full.")
        else:
            st.warning(f"Expected to be full: {stunden_text(volle_stunden)}. Redirect the traffic to:")
            andere = prognose[(prognose["datum"] == datum) & (prognose["uhrzeit"].isin(volle_stunden))
                              & (prognose["title"] != titel) & (~prognose["sensor_offline"])]
            # For every other car park: highest occupancy and fewest free spaces during these hours.
            # (With the average, a car park could be suggested that is itself full in one of these hours.)
            alternativen = andere.groupby(["id", "title"], as_index=False).agg(prognose=("prognose", "max"),
                                                                                freie_plaetze=("freie_plaetze", "min"))
            alternativen = alternativen[(alternativen["prognose"] < voll)
                                        & (alternativen["freie_plaetze"] >= MIN_FREIE_PLAETZE)]
            alternativen = mit_distanz(alternativen, tag["id"].iloc[0])
            alternativen = alternativen.sort_values(["distanz", "freie_plaetze"], ascending=[True, False]).head(3)
            alternativen = alternativen[["title", "distanz", "prognose", "freie_plaetze"]].copy()
            hat_warnung = alternativen["title"].isin(defekte_titel).any()
            alternativen["title"] = alternativen["title"].map(titel_mit_warnung)
            alternativen["freie_plaetze"] = alternativen["freie_plaetze"].astype(int)
            alternativen.columns = ["Car park", "Distance in km", "Max. occupancy in %", "Min. free spaces"]
            st.dataframe(alternativen.round({"Distance in km": 1, "Max. occupancy in %": 0}),
                         hide_index=True)
            if hat_warnung:
                st.caption(SENSOR_LEGENDE)

    # Measure 2: maintenance when the car park is almost empty
    with rechts:
        st.markdown("**:material/build: Maintenance window**")
        leere_stunden = tag[tag["prognose"] < leer]["uhrzeit"].tolist()
        if len(leere_stunden) > 0:
            st.success(f"Maintenance possible: {stunden_text(leere_stunden)} (occupancy below {leer} %).")
        else:
            st.info(f"No hour below {leer} %. Look at the tab '3-month planning' to find a better day.")

    st.divider()
    links, rechts = st.columns(2)

    # Measure 3: release spaces for tradespeople and suppliers
    with links:
        st.markdown("**:material/handyman: Reservations for tradespeople and suppliers**")
        geschaeftszeit = tag[(tag["uhrzeit"] >= GESCHAEFTSZEIT_START) & (tag["uhrzeit"] <= GESCHAEFTSZEIT_ENDE)]
        reserve = kapazitaet * puffer / 100
        freigeben = int(max(0, geschaeftszeit["freie_plaetze"].min() - reserve))
        if freigeben > 0:
            st.success(f"**{freigeben} spaces** can be released for reservations "
                       f"({GESCHAEFTSZEIT_START}:00–{GESCHAEFTSZEIT_ENDE + 1}:00).")
        else:
            st.warning("No spaces should be released on this day.")
        st.caption(f"Rule: fewest free spaces between {GESCHAEFTSZEIT_START}:00 and {GESCHAEFTSZEIT_ENDE + 1}:00 "
                   f"minus a safety buffer of {puffer} % of the capacity.")

    # Measure 4: staff planning per shift
    with rechts:
        st.markdown("**:material/groups: Staff planning**")
        # The night shift starts at 22:00 and ends at 06:00 on the NEXT morning
        naechster_tag = prognose[(prognose["title"] == titel) & (prognose["datum"] == datum + dt.timedelta(days=1))]
        schichten = {"Early shift (06–14)": tag[(tag["uhrzeit"] >= 6) & (tag["uhrzeit"] < 14)],
                     "Late shift (14–22)": tag[(tag["uhrzeit"] >= 14) & (tag["uhrzeit"] < 22)],
                     "Night shift (22–06)": pd.concat([tag[tag["uhrzeit"] >= 22],
                                                       naechster_tag[naechster_tag["uhrzeit"] < 6]])}
        personal = []
        for name, schicht in schichten.items():
            belegt = (kapazitaet - schicht["freie_plaetze"]).max()
            personen = 1 + int(belegt // PLAETZE_PRO_PERSON)
            personal.append({"Shift": name, "Max. occupied spaces": int(belegt), "Staff": personen})
        st.dataframe(pd.DataFrame(personal), hide_index=True)
        st.caption(f"Rule: 1 person per shift + 1 person per {PLAETZE_PRO_PERSON} occupied spaces.")


# ---------- Tab 2: all car parks on the chosen day ----------
with tab_alle:
    st.header(f"All car parks – {datum:%A, %d.%m.%Y}")
    st.write("Forecast occupancy in % per hour. Red = full (redirect traffic), green = free spaces.")

    alle = prognose[prognose["datum"] == datum]
    uebersicht = alle.pivot_table(index="title", columns="uhrzeit", values="prognose")
    uebersicht.index = [titel_mit_warnung(name) for name in uebersicht.index]

    fig, ax = plt.subplots(figsize=(12, 6))
    bild = ax.imshow(uebersicht, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(24))
    ax.set_yticks(range(len(uebersicht)), uebersicht.index)
    ax.set_xlabel("Hour")
    cbar = fig.colorbar(bild, label="Occupancy in %")
    plot_stil(fig, ax, gitter=False, cbar=cbar)

    for zeile in range(len(uebersicht)):
        for spalte in range(24):
            wert = uebersicht.iloc[zeile, spalte]
            farbe = "white" if (wert > 78 or wert < 22) else "#0F172A"
            ax.text(spalte, zeile, f"{wert:.0f}", ha="center", va="center", fontsize=7.5, color=farbe)
    st.pyplot(fig)
    plt.close(fig)
    if len(defekte_titel) > 0:
        st.caption(SENSOR_LEGENDE)


# ---------- Tab 3: compare car parks & find free spaces ----------
with tab_vergleich:
    st.header(f"Compare car parks – {datum:%A, %d.%m.%Y}")

    alle_titel = parkhaeuser["title"].tolist()
    standard_auswahl = [titel] + [t for t in alle_titel if t != titel][:2]
    auswahl = st.multiselect("Select car parks to compare", alle_titel, default=standard_auswahl)

    if len(auswahl) == 0:
        st.info("Select at least one car park above.")
    else:
        vergleich = prognose[(prognose["datum"] == datum) & (prognose["title"].isin(auswahl))].sort_values("uhrzeit")

        fig, ax = plt.subplots(figsize=(10, 3.5))
        for name in auswahl:
            teil = vergleich[vergleich["title"] == name]
            ax.plot(teil["uhrzeit"], teil["prognose"], marker="o", markersize=4, linewidth=2, label=name)
        ax.axhline(voll, color="#d62728", linestyle="--", linewidth=1.2, label=f"Full ({voll} %)")
        ax.set_ylim(0, 105)
        ax.set_xticks(range(24))
        ax.set_xlabel("Hour")
        ax.set_ylabel("Occupancy in %")
        ax.legend(frameon=False)
        plot_stil(fig, ax)
        st.pyplot(fig)
        plt.close(fig)

        # Side-by-side summary table
        zusammenfassung = []
        for name in auswahl:
            teil = vergleich[vergleich["title"] == name]
            spitze_row = teil.loc[teil["prognose"].idxmax()]
            zusammenfassung.append({
                "Car park": titel_mit_warnung(name),
                "Capacity": round(teil["total"].iloc[0]),
                "Average (%)": round(teil["prognose"].mean()),
                "Peak (%)": round(spitze_row["prognose"]),
                "Peak hour": f"{int(spitze_row['uhrzeit']):02d}:00",
                "Full hours": int((teil["prognose"] >= voll).sum()),
                "Est. revenue (CHF)": round(teil["umsatz"].sum())
            })
        st.dataframe(pd.DataFrame(zusammenfassung), hide_index=True)
        if any(name in defekte_titel for name in auswahl):
            st.caption(SENSOR_LEGENDE)

    st.divider()
    st.subheader("Find the best car park for a specific hour")
    f1, f2 = st.columns(2)
    if "suche_stunde" not in st.session_state:
        st.session_state["suche_stunde"] = pd.Timestamp.now(tz="Europe/Zurich").hour
    suche_stunde = f1.slider("Arrival hour", 0, 23, key="suche_stunde")
    suche_plaetze = f2.number_input("Minimum free spaces needed", min_value=1, max_value=300, value=30, step=10)

    start_id = parkhaeuser[parkhaeuser["title"] == titel]["id"].iloc[0]
    kandidaten_tag = prognose[(prognose["datum"] == datum)
                              & (prognose["uhrzeit"] == suche_stunde)
                              & (prognose["freie_plaetze"] >= suche_plaetze)
                              & (prognose["title"] != titel)
                              & (~prognose["sensor_offline"])].copy()   # only open, other car parks
    kandidaten_tag = mit_distanz(kandidaten_tag, start_id)
    kandidaten_tag = kandidaten_tag.sort_values(["distanz", "freie_plaetze"], ascending=[True, False])

    if len(kandidaten_tag) == 0:
        st.warning(f"No other car park is expected to have at least {suche_plaetze} free spaces at {suche_stunde:02d}:00.")
    else:
        anzeige_suche = kandidaten_tag[["title", "distanz", "prognose", "freie_plaetze", "total"]].copy()
        anzeige_suche["freie_plaetze"] = anzeige_suche["freie_plaetze"].astype(int)
        anzeige_suche["total"] = anzeige_suche["total"].round().astype(int)   # 315.5 -> 316
        hat_warnung_suche = anzeige_suche["title"].isin(defekte_titel).any()
        anzeige_suche["title"] = anzeige_suche["title"].map(titel_mit_warnung)
        anzeige_suche.columns = ["Car park", f"Distance from {titel} (km)", "Occupancy (%)", "Free spaces", "Capacity"]
        st.dataframe(anzeige_suche.round({f"Distance from {titel} (km)": 1, "Occupancy (%)": 0}),
                     hide_index=True)
        if hat_warnung_suche:
            st.caption(SENSOR_LEGENDE)


# ---------- Tab 4: planning for the next 3 months ----------
with tab_plan:
    st.header(f"{titel} – planning for the next {TAGE_VORAUS} days")
    st.caption(f"Full 91-day horizon starting today ({heute:%d.%m.%Y}) — independent of the sidebar date.")
    zeige_sensor_hinweis(titel)

    ph = prognose[prognose["title"] == titel].copy()
    ph["voll"] = ph["prognose"] >= voll
    kapazitaet = round(ph["total"].iloc[0])

    plan = ph.groupby("datum").agg(average=("prognose", "mean"),
                                    peak=("prognose", "max"),
                                    full_hours=("voll", "sum"),
                                    revenue=("umsatz", "sum"))

    geschaeftszeit = ph[(ph["uhrzeit"] >= GESCHAEFTSZEIT_START) & (ph["uhrzeit"] <= GESCHAEFTSZEIT_ENDE)]
    plan["releasable"] = (geschaeftszeit.groupby("datum")["freie_plaetze"].min() - kapazitaet * puffer / 100).clip(lower=0)

    def empfehlung(zeile):
        if zeile["full_hours"] > 0:
            return "Redirect traffic"
        if zeile["average"] < leer:
            return "Good day for maintenance"
        if zeile["releasable"] > 0:
            return "Release spaces"
        return "Normal"

    plan["recommendation"] = plan.apply(empfehlung, axis=1)

    spalte1, spalte2, spalte3, spalte4 = st.columns(4)
    spalte1.metric("Days with redirection", int((plan["full_hours"] > 0).sum()))
    spalte2.metric("Days for maintenance", int((plan["recommendation"] == "Good day for maintenance").sum()))
    spalte3.metric("Days to release spaces", int((plan["releasable"] > 0).sum()))
    spalte4.metric("Expected revenue (3 months)", f"CHF {plan['revenue'].sum():,.0f}".replace(",", "'"))

    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.plot(plan.index, plan["peak"], color="#d62728", linewidth=1.8, label="Peak of the day")
    ax.plot(plan.index, plan["average"], color="#3B82F6", linewidth=1.8, label="Average of the day")
    ax.fill_between(plan.index, plan["average"], color="#3B82F6", alpha=0.12)
    ax.axhline(voll, color="#d62728", linestyle="--", linewidth=1.2, label=f"Full ({voll} %)")
    ax.axhline(leer, color="#2e9e44", linestyle="--", linewidth=1.2, label=f"Empty ({leer} %)")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Occupancy in %")
    ax.legend(frameon=False, ncol=4, loc="upper left")
    plot_stil(fig, ax)
    st.pyplot(fig)
    plt.close(fig)

    # Calendar heatmap (Weekday x Week)
    st.subheader("Calendar overview (daily average occupancy)")
    kal = plan.reset_index().copy()
    kal_dt = pd.to_datetime(kal["datum"])
    kal["wochentag"] = kal_dt.dt.day_of_week
    woche_montag = kal_dt - pd.to_timedelta(kal["wochentag"], unit="D")
    kal["woche_label"] = woche_montag.dt.strftime("%d.%m.")
    wochen = kal["woche_label"].drop_duplicates().tolist()
    kal["woche_idx"] = kal["woche_label"].map({w: i for i, w in enumerate(wochen)})

    kal_grid = kal.pivot(index="wochentag", columns="woche_idx", values="average").reindex(range(7))
    fig, ax = plt.subplots(figsize=(10, 2.6))
    bild = ax.imshow(kal_grid, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(wochen)), wochen)
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xlabel("Week starting (Monday)")
    cbar = fig.colorbar(bild, label="Avg (%)")
    plot_stil(fig, ax, gitter=False, cbar=cbar)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Best days for maintenance (lowest average occupancy)")
    beste = plan.sort_values("average").head(5).reset_index()
    beste["datum"] = pd.to_datetime(beste["datum"]).dt.strftime("%a %d.%m.%Y")
    beste = beste[["datum", "average", "peak"]].round(0)
    beste.columns = ["Date", "Average in %", "Peak in %"]
    st.dataframe(beste, hide_index=True)

    st.subheader("All days")
    tabelle = plan.reset_index()
    tabelle["datum"] = pd.to_datetime(tabelle["datum"]).dt.strftime("%a %d.%m.%Y")
    tabelle = tabelle.round(0)
    tabelle.columns = ["Date", "Average in %", "Peak in %", "Full hours", "Revenue in CHF",
                       "Releasable spaces", "Recommendation"]
    st.dataframe(
        tabelle,
        hide_index=True,
        column_config={
            "Average in %": st.column_config.ProgressColumn("Average in %", min_value=0, max_value=100, format="%.0f %%"),
            "Peak in %": st.column_config.ProgressColumn("Peak in %", min_value=0, max_value=100, format="%.0f %%"),
        }
    )

    st.download_button(":material/download: Download plan as CSV", tabelle.to_csv(index=False),
                       file_name=f"plan_{titel}.csv", mime="text/csv")


# ---------- Tab 5: upcoming events & historical patterns ----------
with tab_events:
    st.header(f"Events & historical patterns – {titel}")
    st.caption(f"Upcoming 91 days from today ({heute:%d.%m.%Y}) and last 12 months of history — independent of the sidebar date.")
    zeige_sensor_hinweis(titel)
    st.write("Cross-border holidays (DE/FR) and major Basel events often drive sharp demand spikes.")

    # Upcoming special days in the next 91 days for the selected car park
    ph_events = prognose[prognose["title"] == titel].copy()
    event_spalten = ["feiertag_ch", "feiertag_de", "feiertag_fr", "schulfrei",
                     "herbstmesse", "fasnacht", "weihnachtsmarkt", "fantasy_basel",
                     "art_basel", "basel_tattoo", "fachmesse", "heiligabend"]
    sondertage = ph_events[ph_events[event_spalten].any(axis=1)]

    if len(sondertage) == 0:
        st.info("No special events or holidays in the next 91 days.")
    else:
        st.subheader("Upcoming holidays & events (next 91 days)")
        event_liste = []
        for tag_datum, gruppe in sondertage.groupby("datum"):
            erste = gruppe.iloc[0]
            typisch_avg = gruppe["belegung_typisch"].mean()
            prognose_avg = gruppe["prognose"].mean()
            event_liste.append({
                "Date": f"{tag_datum:%a %d.%m.%Y}",
                "Event / Holiday": besondere_tage_text(erste),
                "Average (%)": round(prognose_avg),
                "Peak (%)": round(gruppe["prognose"].max()),
                "Vs. normal weekday (pp)": round(prognose_avg - typisch_avg),
                "Full hours": int((gruppe["prognose"] >= voll).sum())
            })
        st.dataframe(pd.DataFrame(event_liste), hide_index=True)

    st.divider()
    st.subheader("Historical weekday pattern (last 12 months)")
    st.caption("Average occupancy by weekday and hour from recorded sensor data.")

    ph_id = parkhaeuser[parkhaeuser["title"] == titel]["id"].iloc[0]
    hist = belegung_typisch[belegung_typisch["id"] == ph_id]
    muster = hist.pivot(index="wochentag", columns="uhrzeit", values="belegung_typisch").reindex(range(7))

    fig, ax = plt.subplots(figsize=(11, 3.4))
    bild = ax.imshow(muster, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(24))
    ax.set_yticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.set_xlabel("Hour")
    cbar = fig.colorbar(bild, label="Typical occupancy in %")
    plot_stil(fig, ax, gitter=False, cbar=cbar)

    for zeile in range(7):
        for spalte in range(24):
            wert = muster.iloc[zeile, spalte]
            if not pd.isna(wert):
                farbe = "white" if (wert > 78 or wert < 22) else "#0F172A"
                ax.text(spalte, zeile, f"{wert:.0f}", ha="center", va="center", fontsize=7.5, color=farbe)
    st.pyplot(fig)
    plt.close(fig)


# ---------- Tab 6: live occupancy ----------
with tab_live:
    st.header("Live occupancy")
    stunde_jetzt = pd.Timestamp.now(tz="Europe/Zurich").hour
    st.caption(f"Real-time monitoring for **today ({heute:%d.%m.%Y}, {stunde_jetzt:02d}:00)** — independent of the sidebar date.")
    if datum != heute:
        st.info(f"Live data and forecast comparison always show right now ({heute:%d.%m.%Y} at {stunde_jetzt:02d}:00), not the selected sidebar date ({datum:%d.%m.%Y}).")

    if st.button(":material/refresh: Refresh"):
        live_daten_laden.clear()

    try:
        live = live_daten_laden()
    except Exception:
        live = None
        st.error("The live data of data.bs.ch is not available at the moment.")

    if live is not None:
        st.caption(f"Source: data.bs.ch (dataset 100088), last update: "
                   f"{live['published'].max():%d.%m.%Y %H:%M}")

        # Compare live occupancy against forecast for this hour across all car parks
        erwartet_alle = prognose[(prognose["datum"] == heute) & (prognose["uhrzeit"] == stunde_jetzt)][["id", "prognose"]]
        live_vergleich = pd.merge(live, erwartet_alle, on="id", how="left")
        live_vergleich["delta"] = live_vergleich["auslastung"] - live_vergleich["prognose"]
        live_vergleich["ist_geschlossen"] = (live_vergleich["status"] != "offen") | live_vergleich["id"].isin(offline_ids)
        live_vergleich["ist_eingefroren"] = (~live_vergleich["ist_geschlossen"]) & live_vergleich["id"].isin(eingefroren_ids)
        live_vergleich["ist_zuverlaessig"] = (~live_vergleich["ist_geschlossen"]) & (~live_vergleich["ist_eingefroren"])

        jetzt = live_vergleich[live_vergleich["title"] == titel]
        if len(jetzt) > 0:
            jetzt = jetzt.iloc[0]
            spalte1, spalte2, spalte3 = st.columns(3)
            if jetzt["ist_zuverlaessig"]:
                delta_text = (f"{jetzt['delta']:+.0f} percentage points vs. forecast"
                              if pd.notna(jetzt["delta"]) else None)
                spalte1.metric(f"{titel} now", f"{jetzt['auslastung']:.0f} %",
                               delta_text, delta_color="inverse")
                spalte2.metric("Free spaces", int(jetzt["free"]))
                spalte3.metric("Status", jetzt["status"])
            elif jetzt["ist_geschlossen"]:
                status_label = "⊘ closed (zu)" if jetzt["status"] != "offen" else "⊘ feed offline"
                spalte1.metric(f"{titel} now", "—", "Closed / feed offline", delta_color="off")
                spalte2.metric("Free spaces", "—")
                spalte3.metric("Status", status_label)
            else:
                spalte1.metric(f"{titel} now", "—", "Sensor frozen (>24h unchanged)", delta_color="off")
                spalte2.metric("Free spaces", "—")
                spalte3.metric("Status", "⚠ sensor frozen")
        else:
            st.info(f":material/block: **{titel}** is currently not in the live feed (closed or offline).")

        # Warnings only for open car parks with reliable (non-frozen) live sensors
        aktiv = live_vergleich[live_vergleich["ist_zuverlaessig"]]
        volle = aktiv[aktiv["auslastung"] >= voll]
        kandidaten = aktiv[(aktiv["auslastung"] < voll) & (aktiv["free"] >= MIN_FREIE_PLAETZE)][["id", "title", "free"]]

        if len(volle) == 0:
            st.success("No open car park with an active sensor is full at the moment.")

        for index, zeile in volle.iterrows():
            naechste = mit_distanz(kandidaten, zeile["id"])
            naechste = naechste.sort_values(["distanz", "free"], ascending=[True, False])
            if len(naechste) > 0:
                ziel = naechste.iloc[0]
                entfernung = "" if pd.isna(ziel["distanz"]) else f"{ziel['distanz']:.1f} km away, "
                st.error(f"**{zeile['title']}** is full → redirect to **{ziel['title']}** "
                         f"({entfernung}{int(ziel['free'])} free spaces)")
            else:
                st.error(f"**{zeile['title']}** is full and no other car park has enough free spaces.")

        links, rechts = st.columns([3, 2])

        with links:
            anzeige = live_vergleich.copy()
            # Closed ("zu") or frozen (>24h unchanged) sensors report misleading live occupancy (e.g. 0 free -> 100 %):
            # clear their live/diff values, flag each issue with its own icon, grey them out, and sort to the bottom.
            anzeige.loc[~anzeige["ist_zuverlaessig"], ["auslastung", "delta"]] = float("nan")
            anzeige["status_text"] = anzeige["status"]
            anzeige.loc[anzeige["ist_geschlossen"], "status_text"] = "⊘ closed (zu)"
            anzeige.loc[anzeige["ist_eingefroren"], "status_text"] = "⚠ sensor frozen"

            anzeige["title_anzeige"] = anzeige["title"]
            anzeige.loc[anzeige["ist_geschlossen"], "title_anzeige"] = "⊘ " + anzeige.loc[anzeige["ist_geschlossen"], "title"]
            anzeige.loc[anzeige["ist_eingefroren"], "title_anzeige"] = "⚠ " + anzeige.loc[anzeige["ist_eingefroren"], "title"]

            anzeige = anzeige.sort_values(["ist_zuverlaessig", "ist_eingefroren", "auslastung"],
                                          ascending=[False, False, False])
            anzeige = anzeige[["title_anzeige", "auslastung", "prognose", "delta", "free", "total", "status_text"]]
            anzeige["free"] = anzeige["free"].astype(int)
            anzeige["total"] = anzeige["total"].round().astype(int)

            def zeile_grau(zeile):
                if zeile["status_text"] != "offen":
                    return ["color: #94A3B8; background-color: rgba(148, 163, 184, 0.08)"] * len(zeile)
                return [""] * len(zeile)

            st.dataframe(anzeige.style.apply(zeile_grau, axis=1), hide_index=True, height="content",
                         placeholder="—", column_config={
                "title_anzeige": "Car park",
                "auslastung": st.column_config.ProgressColumn("Live (%)", min_value=0, max_value=100, format="%.0f %%"),
                "prognose": st.column_config.NumberColumn("Forecast (%)", format="%.0f %%"),
                "delta": st.column_config.NumberColumn("Diff (pp)", format="%+.0f"),
                "free": st.column_config.NumberColumn("Free", format="%d"),
                "total": st.column_config.NumberColumn("Capacity", format="%d"),
                "status_text": "Status"
            })
            st.caption(
                "**Legend (greyed rows excluded from live alerts):**  \n"
                "⚠ **Frozen sensor:** Live counter unchanged for >24h while reporting `offen` (filtered out as in notebook 01).  \n"
                "⊘ **Closed / offline:** Car park is closed (`zu`) or data feed stopped (>2 days stale).  \n"
                "*Live/Diff are hidden (`—`) and forecasts use clean historical fallback values.*"
            )

        with rechts:
            live_vergleich["farbe"] = "#2e9e44"
            live_vergleich.loc[live_vergleich["auslastung"] >= voll, "farbe"] = "#d62728"
            live_vergleich.loc[~live_vergleich["ist_zuverlaessig"], "farbe"] = "#94A3B8"
            live_vergleich["groesse"] = 20 + live_vergleich["total"] / 10
            st.map(live_vergleich, latitude="lat", longitude="lon", color="farbe", size="groesse")
