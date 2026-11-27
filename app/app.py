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
st.set_page_config(page_title="ParkPulse Basel", page_icon="🅿️", layout="wide")

# The model uses the occupancy and traffic from 91 days before (see notebook 01).
# That's why we can only make forecasts up to 91 days ahead.
TAGE_VORAUS = 91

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
    df = pd.read_csv("data/processed/parkhaus_stunden.csv")
    df["stunde"] = pd.to_datetime(df["stunde"], utc=True).dt.tz_convert("Europe/Zurich")
    return df


@st.cache_resource
def modell_laden():
    # The Random Forest saved at the end of notebook 03
    return joblib.load("models/parkhaus_modell.joblib")


df = daten_laden()
modell = modell_laden()

# List of all car parks with their capacity (we take the highest capacity, same as the correction in notebook 01)
parkhaeuser = df.groupby(["id", "title"], as_index=False)["total"].max()

# For some features we don't know the future value. Then we use the typical value from the last 12 months.
letztes_jahr = df[df["stunde"] >= df["stunde"].max() - pd.Timedelta(days=365)]

# Typical weather per month and hour (e.g. December at 14:00)
wetter_typisch = df.groupby(["monat", "uhrzeit"], as_index=False)[["temperatur", "niederschlag"]].mean()
wetter_typisch = wetter_typisch.rename(columns={"temperatur": "temperatur_typisch",
                                                "niederschlag": "niederschlag_typisch"})

# Typical traffic per weekday and hour.
# Why not the real traffic from 91 days before? The traffic counts are published as big files
# (several 100 MB per year), which is too much for the app. The API of the traffic counts gives
# other totals than these files (other counting stations), so the model would get wrong values.
verkehr_typisch = letztes_jahr.groupby(["wochentag", "uhrzeit"], as_index=False)[
    ["verkehr_vor_91_tagen", "lieferwagen_vor_91_tagen"]].mean()

# Typical occupancy per car park, weekday and hour (only used if the API has no value)
belegung_typisch = letztes_jahr.groupby(["id", "wochentag", "uhrzeit"], as_index=False)["auslastungen"].mean()
belegung_typisch = belegung_typisch.rename(columns={"auslastungen": "belegung_typisch"})


# ----------------------------------------------------------------------------------
# 3. Get the newest data from the web APIs
# ----------------------------------------------------------------------------------
# ttl = "time to live": after this many seconds, the data is loaded again from the API.

@st.cache_data(ttl=86400)
def standorte_laden():
    # Location of every car park (data.bs.ch, dataset 100044, same as in notebook 01)
    try:
        standorte = pd.read_csv(API + "100044/exports/csv?select=id,geo_point_2d", sep=";")
    except Exception:
        return pd.DataFrame(columns=["id", "lat", "lon"])

    standorte = standorte.dropna()
    # Location "47.56, 7.58" -> two columns lat and lon
    standorte[["lat", "lon"]] = standorte["geo_point_2d"].str.split(",", expand=True).astype(float)
    return standorte[["id", "lat", "lon"]]


@st.cache_data(ttl=60)
def live_daten_laden():
    # Live occupancy of all car parks (data.bs.ch, dataset 100088, updated every minute)
    live = pd.read_csv(API + "100088/exports/csv", sep=";")

    # Remove rows without capacity (the API also has an empty test row "Parkhaus" and Post Basel without capacity)
    live = live.dropna(subset=["total"])

    # Occupancy in % (same formula as in notebook 01)
    live["auslastung"] = (live["total"] - live["free"]) / live["total"] * 100

    # Location "47.56, 7.58" -> two columns lat and lon (for the map)
    live[["lat", "lon"]] = live["geo_point_2d"].str.split(",", expand=True).astype(float)

    # Time of the last measurement in Swiss time
    live["published"] = pd.to_datetime(live["published"], utc=True).dt.tz_convert("Europe/Zurich")
    return live


@st.cache_data(ttl=3600)
def belegung_median_91_laden(heute):
    # Occupancy of all car parks in the last 140 days (data.bs.ch, dataset 100014, same as in notebook 01).
    # For a date in the future, we compute the 8-week rolling median (91, 98, ..., 140 days before)
    # so single holidays or big events 91 days ago do not distort today's forecast.
    # where: last 140 days (91 + 7*7 extra weeks). select: only the 3 columns we need (makes the download smaller).
    parameter = {"select": "published, id, auslastungen",
                 "where": f"published >= date'{heute - dt.timedelta(days=TAGE_VORAUS + 49)}'",
                 "timezone": "Europe/Zurich"}
    # urlencode turns the parameters into a valid web address (e.g. spaces become %20)
    url = API + "100014/exports/csv?" + urlencode(parameter)
    try:
        belegung = pd.read_csv(url, sep=";")
    except Exception:
        # If the API doesn't answer, we return an empty table. The app then uses the typical values.
        return pd.DataFrame(columns=["id", "datum", "uhrzeit", "auslastung_median_91"])

    belegung["stunde"] = pd.to_datetime(belegung["published"], utc=True).dt.tz_convert("Europe/Zurich")

    # Extract local date and hour first (before shifting), so daylight saving time stays accurate
    belegung["datum"] = belegung["stunde"].dt.date
    belegung["uhrzeit"] = belegung["stunde"].dt.hour

    # One value per car park and hour (average, same as in notebook 01)
    belegung = belegung.groupby(["id", "datum", "uhrzeit"], as_index=False)["auslastungen"].mean()

    # Move every value forward by 91, 98, ..., 140 days (8 consecutive weeks, same idea as in notebook 01):
    # e.g. the occupancy of 1 September (and the 7 weeks before it) is used as feature for 1 December.
    alle_lags = []
    for woche in range(8):
        tage = TAGE_VORAUS + woche * 7
        hilfs = belegung.copy()
        hilfs["datum"] = hilfs["datum"] + dt.timedelta(days=tage)
        alle_lags.append(hilfs)

    # Combine all 8 shifted weeks and take the median per car park, date and hour
    belegung = pd.concat(alle_lags, ignore_index=True)
    belegung = belegung.groupby(["id", "datum", "uhrzeit"], as_index=False)["auslastungen"].median()
    belegung = belegung.rename(columns={"auslastungen": "auslastung_median_91"})
    return belegung


@st.cache_data(ttl=3600)
def wetter_prognose_laden():
    # Weather forecast for Basel for the next 16 days (open-meteo.com, free, no key needed)
    url = ("https://api.open-meteo.com/v1/forecast?latitude=47.56&longitude=7.59"
           "&hourly=temperature_2m,precipitation&timezone=Europe/Zurich&forecast_days=16")
    try:
        antwort = requests.get(url, timeout=10).json()   # the answer is JSON (like a Python dictionary)
    except Exception:
        return pd.DataFrame(columns=["datum", "uhrzeit", "temperatur", "niederschlag"])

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
    try:
        ferien = pd.read_csv(API + "100397/exports/csv", sep=";")
    except Exception:
        return []

    # Same loop as in notebook 01: all days between start and end
    schulfreie_tage = []
    for index, zeile in ferien.iterrows():
        schulfreie_tage.extend(pd.date_range(zeile["start_date"], zeile["end_date"]).date)
    return schulfreie_tage


# ----------------------------------------------------------------------------------
# 4. Major Basel events (copied from notebook 01)
# ----------------------------------------------------------------------------------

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


# ----------------------------------------------------------------------------------
# 5. The forecast
# ----------------------------------------------------------------------------------
# We calculate the forecast ONCE for all car parks, all hours and the next 91 days.
# The tabs below only filter this one table (e.g. one car park and one day).

@st.cache_data(ttl=3600)
def prognose_berechnen(heute):
    # 5.1 Empty table: every car park x every day x every hour (16 car parks * 91 days * 24 hours)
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
    tabelle["schulfrei"] = tabelle["datum"].isin(schulfreie_tage_laden())
    tabelle["herbstmesse"] = tabelle["datum"].isin(herbstmesse_tage(jahre))
    tabelle["fasnacht"] = tabelle["datum"].isin(fasnacht_tage(jahre))
    tabelle["weihnachtsmarkt"] = tabelle["datum"].isin(weihnachtsmarkt_tage(jahre))
    tabelle["fantasy_basel"] = tabelle["datum"].isin(fantasy_basel_tage(jahre))

    # 5.4 Weather: forecast for the next 16 days, after that the typical weather
    tabelle = pd.merge(tabelle, wetter_prognose_laden(), on=["datum", "uhrzeit"], how="left")
    tabelle = pd.merge(tabelle, wetter_typisch, on=["monat", "uhrzeit"], how="left")
    # fillna: where there is no forecast (empty), take the typical value
    tabelle["temperatur"] = tabelle["temperatur"].fillna(tabelle["temperatur_typisch"])
    tabelle["niederschlag"] = tabelle["niederschlag"].fillna(tabelle["niederschlag_typisch"])

    # 5.5 Traffic: typical traffic of this weekday and hour (see explanation in section 2)
    tabelle = pd.merge(tabelle, verkehr_typisch, on=["wochentag", "uhrzeit"], how="left")

    # 5.6 8-week rolling median occupancy (91–140 days before, API). If a value is missing, take the typical occupancy.
    tabelle = pd.merge(tabelle, belegung_median_91_laden(heute), on=["id", "datum", "uhrzeit"], how="left")
    tabelle = pd.merge(tabelle, belegung_typisch, on=["id", "wochentag", "uhrzeit"], how="left")
    tabelle["auslastung_median_91"] = tabelle["auslastung_median_91"].fillna(tabelle["belegung_typisch"])

    # 5.7 Car park as dummy columns (same as get_dummies in notebook 03): e.g. id_baselparkhauscity = True/False
    for spalte in modell.feature_names_in_:
        if spalte.startswith("id_"):
            tabelle[spalte] = tabelle["id"] == spalte[3:]   # spalte[3:] removes "id_" from the name

    # 5.8 Prediction. feature_names_in_ = the features in the same order as in the training
    X = tabelle[modell.feature_names_in_]
    tabelle["prognose"] = modell.predict(X)

    # Expected free spaces (capacity minus occupied spaces)
    tabelle["freie_plaetze"] = (tabelle["total"] * (100 - tabelle["prognose"]) / 100).round()

    # 5.9 Expected revenue per hour = occupied spaces x tariff of this hour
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


with st.spinner("Calculating the forecast for the next 3 months ..."):
    prognose = prognose_berechnen(heute)
    standorte = standorte_laden()


# ----------------------------------------------------------------------------------
# 6. Sidebar: the inputs of the user
# ----------------------------------------------------------------------------------

st.sidebar.title("🅿️ ParkPulse Basel")
st.sidebar.write("Planning and monitoring tool for the car parks of the city of Basel.")

titel = st.sidebar.selectbox("Car park", parkhaeuser["title"])
datum = st.sidebar.date_input("Date", value=heute, min_value=heute,
                              max_value=heute + dt.timedelta(days=TAGE_VORAUS - 1), format="DD.MM.YYYY")

st.sidebar.subheader("Thresholds")
voll = st.sidebar.slider("Car park counts as full from (%)", 70, 100, 90)
leer = st.sidebar.slider("Car park counts as empty below (%)", 0, 50, 25)
puffer = st.sidebar.slider("Safety buffer for reservations (% of capacity)", 0, 30, 15,
                           help="These spaces are never released, because the forecast can be wrong.")

st.sidebar.caption("Model: Random Forest (notebook 03). "
                   "On average, the forecast is off by about 9 percentage points.")


# ----------------------------------------------------------------------------------
# 7. The four tabs of the app
# ----------------------------------------------------------------------------------

tab_tag, tab_alle, tab_plan, tab_live = st.tabs(
    ["📅 Daily forecast", "🗺️ All car parks", "📆 3-month planning", "🔴 Live"])


# ---------- Tab 1: forecast for one car park and one day ----------
with tab_tag:
    # Only the rows of the chosen car park and day (24 rows, one per hour)
    tag = prognose[(prognose["title"] == titel) & (prognose["datum"] == datum)]
    kapazitaet = int(tag["total"].iloc[0])

    st.header(f"{titel} – {datum:%A, %d.%m.%Y}")

    # Show special days, because they change the demand a lot
    besonders = []
    if tag["feiertag_ch"].iloc[0]:
        besonders.append("public holiday in Basel")
    if tag["feiertag_de"].iloc[0]:
        besonders.append("public holiday in Germany")
    if tag["feiertag_fr"].iloc[0]:
        besonders.append("public holiday in France")
    if tag["schulfrei"].iloc[0]:
        besonders.append("school holidays")
    if tag["herbstmesse"].iloc[0]:
        besonders.append("Herbstmesse")
    if tag["fasnacht"].iloc[0]:
        besonders.append("Fasnacht")
    if tag["weihnachtsmarkt"].iloc[0]:
        besonders.append("Weihnachtsmarkt")
    if tag["fantasy_basel"].iloc[0]:
        besonders.append("Fantasy Basel")
    if len(besonders) > 0:
        st.info("Special day: " + ", ".join(besonders))

    # Key figures of the day
    spitze = tag.loc[tag["prognose"].idxmax()]   # the hour with the highest occupancy
    spalte1, spalte2, spalte3, spalte4, spalte5 = st.columns(5)
    spalte1.metric("Average occupancy", f"{tag['prognose'].mean():.0f} %")
    spalte2.metric(f"Peak (at {int(spitze['uhrzeit']):02d}:00)", f"{spitze['prognose']:.0f} %")
    spalte3.metric("Hours full", (tag["prognose"] >= voll).sum())
    spalte4.metric("Capacity", f"{kapazitaet} spaces")
    spalte5.metric("Expected revenue", f"CHF {tag['umsatz'].sum():,.0f}".replace(",", "'"))
    st.caption("Revenue: rough estimate, every occupied space pays the hourly tariff "
               "(season tickets are not taken into account).")

    # Chart: occupancy over the day with the two thresholds
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(tag["uhrzeit"], tag["prognose"], marker="o", label="Forecast")
    ax.axhline(voll, color="red", linestyle="--", label=f"Full ({voll} %)")
    ax.axhline(leer, color="green", linestyle="--", label=f"Empty ({leer} %)")
    ax.set_ylim(0, 105)
    ax.set_xticks(range(24))
    ax.set_xlabel("Hour")
    ax.set_ylabel("Occupancy in %")
    ax.legend()
    st.pyplot(fig)

    st.subheader("Recommended measures")
    links, rechts = st.columns(2)

    # Measure 1: redirect traffic if the car park will be full
    with links:
        st.markdown("**🚦 Redirect traffic**")
        volle_stunden = tag[tag["prognose"] >= voll]["uhrzeit"].tolist()
        if len(volle_stunden) == 0:
            st.success("No redirection needed, the car park should not be full.")
        else:
            st.warning(f"Expected to be full: {stunden_text(volle_stunden)}. Redirect the traffic to:")
            # Other car parks on the same day in the same hours (average of these hours)
            andere = prognose[(prognose["datum"] == datum) & (prognose["uhrzeit"].isin(volle_stunden))
                              & (prognose["title"] != titel)]
            alternativen = andere.groupby(["id", "title"], as_index=False)[["prognose", "freie_plaetze"]].mean()

            # Only car parks that are not full and still have enough free spaces
            alternativen = alternativen[(alternativen["prognose"] < voll)
                                        & (alternativen["freie_plaetze"] >= MIN_FREIE_PLAETZE)]

            # The closest car parks first, because the drivers don't want to drive far
            # (if the distance is unknown, the car parks with the most free spaces come first)
            alternativen = mit_distanz(alternativen, tag["id"].iloc[0])
            alternativen = alternativen.sort_values(["distanz", "freie_plaetze"], ascending=[True, False]).head(3)
            alternativen = alternativen[["title", "distanz", "prognose", "freie_plaetze"]]
            alternativen.columns = ["Car park", "Distance in km", "Occupancy in %", "Free spaces"]
            st.dataframe(alternativen.round({"Distance in km": 1, "Occupancy in %": 0, "Free spaces": 0}),
                         hide_index=True)

    # Measure 2: maintenance when the car park is almost empty
    with rechts:
        st.markdown("**🔧 Maintenance window**")
        leere_stunden = tag[tag["prognose"] < leer]["uhrzeit"].tolist()
        if len(leere_stunden) > 0:
            st.success(f"Maintenance possible: {stunden_text(leere_stunden)} (occupancy below {leer} %).")
        else:
            st.info(f"No hour below {leer} %. Look at the tab '3-month planning' to find a better day.")

    links, rechts = st.columns(2)

    # Measure 3: release spaces for tradespeople and suppliers
    with links:
        st.markdown("**🛠️ Reservations for tradespeople and suppliers**")
        # During business hours, the lowest number of free spaces counts (the fullest hour)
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
        st.markdown("**👥 Staff planning**")
        schichten = {"Early shift (06–14)": range(6, 14),
                     "Late shift (14–22)": range(14, 22),
                     "Night shift (22–06)": [22, 23, 0, 1, 2, 3, 4, 5]}
        personal = []
        for name, stunden in schichten.items():
            schicht = tag[tag["uhrzeit"].isin(stunden)]
            belegt = (kapazitaet - schicht["freie_plaetze"]).max()     # occupied spaces in the fullest hour
            personen = 1 + int(belegt // PLAETZE_PRO_PERSON)
            personal.append({"Shift": name, "Max. occupied spaces": int(belegt), "Staff": personen})
        st.dataframe(pd.DataFrame(personal), hide_index=True)
        st.caption(f"Rule: 1 person per shift + 1 person per {PLAETZE_PRO_PERSON} occupied spaces.")


# ---------- Tab 2: all car parks on the chosen day ----------
with tab_alle:
    st.header(f"All car parks – {datum:%A, %d.%m.%Y}")
    st.write("Forecast occupancy in % per hour. Red = full (redirect traffic), green = free spaces.")

    # pivot_table: one row per car park, one column per hour (same as in notebook 02)
    alle = prognose[prognose["datum"] == datum]
    uebersicht = alle.pivot_table(index="title", columns="uhrzeit", values="prognose")

    # Heatmap: imshow colours every cell, from green (0 %) over yellow to red (100 %)
    fig, ax = plt.subplots(figsize=(12, 6))
    bild = ax.imshow(uebersicht, cmap="RdYlGn_r", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(24))
    ax.set_yticks(range(len(uebersicht)), uebersicht.index)
    ax.set_xlabel("Hour")
    fig.colorbar(bild, label="Occupancy in %")

    # Write the value into every cell (row = car park, column = hour)
    for zeile in range(len(uebersicht)):
        for spalte in range(24):
            ax.text(spalte, zeile, f"{uebersicht.iloc[zeile, spalte]:.0f}", ha="center", va="center", fontsize=7)
    st.pyplot(fig)


# ---------- Tab 3: planning for the next 3 months ----------
with tab_plan:
    st.header(f"{titel} – planning for the next {TAGE_VORAUS} days")

    # All 91 days of the chosen car park
    ph = prognose[prognose["title"] == titel].copy()
    ph["voll"] = ph["prognose"] >= voll
    kapazitaet = int(ph["total"].iloc[0])

    # One row per day: average, peak and number of full hours
    plan = ph.groupby("datum").agg(average=("prognose", "mean"),
                                    peak=("prognose", "max"),
                                    full_hours=("voll", "sum"),
                                    revenue=("umsatz", "sum"))

    # Spaces we can release per day (same rule as in tab 1)
    geschaeftszeit = ph[(ph["uhrzeit"] >= GESCHAEFTSZEIT_START) & (ph["uhrzeit"] <= GESCHAEFTSZEIT_ENDE)]
    plan["releasable"] = geschaeftszeit.groupby("datum")["freie_plaetze"].min() - kapazitaet * puffer / 100
    plan["releasable"] = plan["releasable"].clip(lower=0)   # no negative numbers

    # A simple recommendation per day
    def empfehlung(zeile):
        if zeile["full_hours"] > 0:
            return "🚦 Redirect traffic"
        if zeile["average"] < leer:
            return "🔧 Good day for maintenance"
        if zeile["releasable"] > 0:
            return "🛠️ Release spaces"
        return "Normal"

    plan["recommendation"] = plan.apply(empfehlung, axis=1)   # axis=1: go through the table row by row

    # Chart: peak and average per day
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(plan.index, plan["peak"], label="Peak of the day")
    ax.plot(plan.index, plan["average"], label="Average of the day")
    ax.axhline(voll, color="red", linestyle="--", label=f"Full ({voll} %)")
    ax.axhline(leer, color="green", linestyle="--", label=f"Empty ({leer} %)")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Occupancy in %")
    ax.legend()
    st.pyplot(fig)

    # How many days of each recommendation?
    spalte1, spalte2, spalte3, spalte4 = st.columns(4)
    spalte1.metric("Days with redirection", (plan["full_hours"] > 0).sum())
    spalte2.metric("Days for maintenance", (plan["recommendation"] == "🔧 Good day for maintenance").sum())
    spalte3.metric("Days to release spaces", (plan["releasable"] > 0).sum())
    spalte4.metric("Expected revenue (3 months)", f"CHF {plan['revenue'].sum():,.0f}".replace(",", "'"))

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
    st.dataframe(tabelle, hide_index=True)

    # Download the plan as CSV (e.g. for Excel), lecture: "Uploading & Downloading Data"
    st.download_button("⬇️ Download plan as CSV", tabelle.to_csv(index=False),
                       file_name=f"plan_{titel}.csv", mime="text/csv")


# ---------- Tab 4: live occupancy ----------
with tab_live:
    st.header("Live occupancy")

    # The button deletes the saved live data, so the next line loads them again from the API
    if st.button("🔄 Refresh"):
        live_daten_laden.clear()

    try:
        live = live_daten_laden()
    except Exception:
        live = None
        st.error("The live data of data.bs.ch is not available at the moment.")

    if live is not None:
        st.caption(f"Source: data.bs.ch (dataset 100088), last update: "
                   f"{live['published'].max():%d.%m.%Y %H:%M}")

        # The chosen car park: live occupancy compared with our forecast for this hour
        jetzt = live[live["title"] == titel]
        if len(jetzt) > 0:
            jetzt = jetzt.iloc[0]
            stunde_jetzt = pd.Timestamp.now(tz="Europe/Zurich").hour
            erwartet = prognose[(prognose["title"] == titel) & (prognose["datum"] == heute)
                                & (prognose["uhrzeit"] == stunde_jetzt)]["prognose"].iloc[0]
            spalte1, spalte2, spalte3 = st.columns(3)
            spalte1.metric(f"{titel} now", f"{jetzt['auslastung']:.0f} %",
                           f"{jetzt['auslastung'] - erwartet:+.0f} percentage points vs. forecast", delta_color="inverse")
            spalte2.metric("Free spaces", int(jetzt["free"]))
            spalte3.metric("Status", jetzt["status"])

        # Warning for all open car parks that are full right now + where to send the cars
        # (closed car parks, status "zu", report 0 free spaces, but they are not really full)
        offen = live[live["status"] == "offen"]
        volle = offen[offen["auslastung"] >= voll]

        # Car parks that can take more cars: not full and enough free spaces
        kandidaten = offen[(offen["auslastung"] < voll) & (offen["free"] >= MIN_FREIE_PLAETZE)]
        kandidaten = kandidaten[["id", "title", "free"]]

        if len(volle) == 0:
            st.success("No car park is full at the moment.")

        # For every full car park: the closest car park that still has space
        for index, zeile in volle.iterrows():
            naechste = mit_distanz(kandidaten, zeile["id"])
            naechste = naechste.sort_values(["distanz", "free"], ascending=[True, False])
            if len(naechste) > 0:
                ziel = naechste.iloc[0]
                # Only show the distance if we know it (pd.isna = "is empty")
                entfernung = "" if pd.isna(ziel["distanz"]) else f"{ziel['distanz']:.1f} km away, "
                st.error(f"**{zeile['title']}** is full → redirect to **{ziel['title']}** "
                         f"({entfernung}{int(ziel['free'])} free spaces)")
            else:
                st.error(f"**{zeile['title']}** is full and no other car park has enough free spaces.")

        links, rechts = st.columns([3, 2])

        # Table with a bar for the occupancy (ProgressColumn)
        with links:
            anzeige = live.sort_values("auslastung", ascending=False)
            anzeige = anzeige[["title", "auslastung", "free", "total", "status"]]
            st.dataframe(anzeige, hide_index=True, column_config={
                "title": "Car park",
                "auslastung": st.column_config.ProgressColumn("Occupancy", min_value=0, max_value=100, format="%.0f %%"),
                "free": "Free",
                "total": "Capacity",
                "status": "Status"})

        # Map: red = full, green = free spaces. The bigger the circle, the bigger the car park.
        with rechts:
            live["farbe"] = "#2e9e44"
            live.loc[live["auslastung"] >= voll, "farbe"] = "#d62728"
            live["groesse"] = 20 + live["total"] / 10   # radius of the circle in metres
            st.map(live, latitude="lat", longitude="lon", color="farbe", size="groesse")
