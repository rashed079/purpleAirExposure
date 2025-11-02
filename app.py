# app.py — Deployment Exposure Dashboard (Python) with SD-card CSV ingestion
# Run with: streamlit run app.py

import os
import math
import time
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone, date
import streamlit as st
import folium
from folium.features import DivIcon
from streamlit_folium import st_folium
import matplotlib.pyplot as plt

# ========================================
# App config & constants
# ========================================
st.set_page_config(page_title="Deployment Exposure Dashboard", layout="wide")

WHO_24H = 15.0     # µg/m³
CAAQS_24H = 28.0   # µg/m³
DEFAULT_FIELDS = "pm2.5_atm,temperature,humidity,pressure"
POINTS_CAP = 7500
DEFAULT_AVG_MINS = 10

# ========================================
# Helpers
# ========================================
def to_epoch_seconds(dt: datetime) -> int:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    base = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return int((dt - base).total_seconds())

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2.0)**2 + math.cos(phi1)*math.cos(phi2)*math.sin(dlambda/2.0)**2
    c = 2*math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def geodesic_box(lat, lon, width_km, height_km):
    # Small-box approximation (good for camp-scale boxes)
    dLat = height_km / 110.574
    dLon = width_km  / (111.320 * math.cos(math.radians(lat)))
    latN = lat + dLat/2.0
    latS = lat - dLat/2.0
    lonE = lon + dLon/2.0
    lonW = lon - dLon/2.0
    return [(latS, lonW), (latS, lonE), (latN, lonE), (latN, lonW), (latS, lonW)]

def safe_get(url, headers=None, params=None):
    r = requests.get(url, headers=headers or {}, params=params or {}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json()

# --------- PurpleAir metadata via /v1/sensors?show=... (supports parent_id) ---------
def purpleair_meta(sensor_index: str, api_key: str) -> dict:
    """
    Get metadata for one sensor using /v1/sensors?show=...
    Avoids requesting sensor_index (included by default).
    Falls back if parent_id isn't supported by the server.
    """
    base = "https://api.purpleair.com/v1/sensors"
    # Try with parent_id first; if server rejects it, retry without it.
    field_variants = [
        "parent_id,name,latitude,longitude,last_seen",
        "name,latitude,longitude,last_seen",
    ]
    last_err = None
    for fields in field_variants:
        try:
            js = safe_get(
                base,
                headers={"X-API-Key": api_key},
                params={"show": str(sensor_index), "fields": fields},
            )
            flds = js.get("fields", []) or []
            data = js.get("data", []) or []
            if not data:
                raise RuntimeError(f"No metadata for sensor {sensor_index}")
            row = dict(zip(flds, data[0]))
            # Ensure sensor_index exists in the record even if not listed in fields
            if "sensor_index" not in row:
                try:
                    row["sensor_index"] = int(sensor_index)
                except Exception:
                    row["sensor_index"] = sensor_index
            # Coerce numeric coords if present
            for k in ("latitude", "longitude"):
                if k in row:
                    try:
                        row[k] = float(row[k])
                    except Exception:
                        row[k] = None
            # parent_id may be absent in the fallback path; that's fine
            return row
        except RuntimeError as e:
            # If server complains about an invalid field (e.g., parent_id), try next variant
            if "InvalidFieldValueError" in str(e):
                last_err = e
                continue
            raise
    # If both attempts failed, bubble the last error
    raise last_err or RuntimeError(f"Failed to fetch metadata for {sensor_index}")


def resolve_parent(sensor_index: str, api_key: str) -> str:
    """
    Prefer the parent id if present (>0); otherwise use the sensor itself.
    This keeps history calls stable across hardware variants.
    """
    meta = purpleair_meta(sensor_index, api_key)
    pid = meta.get("parent_id", 0) or 0
    try:
        pid_i = int(pid)
    except Exception:
        pid_i = 0
    try:
        sid_i = int(meta.get("sensor_index", sensor_index))
    except Exception:
        sid_i = int(sensor_index)
    return str(pid_i if pid_i > 0 else sid_i)


def purpleair_history(sensor_for_history: str, start_dt: datetime, end_dt: datetime,
                      avg_mins: int, api_key: str, fields: str = DEFAULT_FIELDS) -> pd.DataFrame:
    url = f"https://api.purpleair.com/v1/sensors/{sensor_for_history}/history"
    pts_per_day = int((24*60)/avg_mins)
    max_days = max(1, int((POINTS_CAP-100) / max(1, pts_per_day)))  # buffer
    frames = []
    cur = start_dt
    while cur < end_dt:
        chunk_end = min(cur + timedelta(days=max_days), end_dt)
        params = {
            "fields": fields,
            "average": str(int(avg_mins)),
            "start_time": str(to_epoch_seconds(cur)),
            "end_time": str(to_epoch_seconds(chunk_end)),
        }
        js = safe_get(url, headers={"X-API-Key": api_key}, params=params)
        flds = js.get("fields", [])
        rows = js.get("data", [])
        if rows:
            df = pd.DataFrame(rows, columns=flds)
            if "time_stamp" in df.columns:
                df["time_stamp"] = pd.to_datetime(df["time_stamp"], utc=True)
            else:
                df["time_stamp"] = pd.date_range(start=cur, end=chunk_end, periods=len(df), tz="UTC")
            df["sensor_for_history"] = sensor_for_history
            df["source"] = "PurpleAir"
            frames.append(df)
        cur = chunk_end
        time.sleep(0.2)  # be gentle on API
    if not frames:
        return pd.DataFrame(columns=["time_stamp"] + fields.split(",") + ["sensor_for_history","source"])
    out = pd.concat(frames, ignore_index=True)
    for c in ["pm2.5_atm","temperature","humidity","pressure"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out

# --------- SD-card CSV ingestion ---------
SD_TS_CANDIDATES = [
    "time_stamp","timestamp","time","date_time","datetime","date","ts","Time","Date","Timestamp"
]
SD_PM25_CANDIDATES = [
    "pm2.5_atm","pm2_5_atm","pm25_atm","pm25","pm2_5","pm2.5","PM2.5","pm","pm_atm","PM_ATM"
]
SD_TEMP_CANDIDATES = ["temperature","temp","Temperature","Temp"]
SD_HUM_CANDIDATES = ["humidity","rh","RH","Humidity"]
SD_PRES_CANDIDATES = ["pressure","baro","Pressure","Press"]

def _find_first(colnames, candidates):
    cols_lower = {c.lower(): c for c in colnames}
    for cand in candidates:
        if cand.lower() in cols_lower:
            return cols_lower[cand.lower()]
    return None

def _parse_any_timestamp(s):
    try:
        val = float(s)
        if val > 1e12:  # ms
            return pd.to_datetime(val, unit="ms", utc=True)
        else:           # s
            return pd.to_datetime(val, unit="s", utc=True)
    except Exception:
        try:
            return pd.to_datetime(s, utc=True, errors="coerce")
        except Exception:
            return pd.NaT

def _resample_to(df, avg_mins: int):
    if df.empty:
        return df
    return (
        df.set_index("time_stamp")
          .resample(f"{int(avg_mins)}T")
          .mean(numeric_only=True)
          .reset_index()
    )

def parse_sd_csv(file, avg_mins: int, fallback_lat: float, fallback_lon: float, index_num: int):
    try:
        df_raw = pd.read_csv(file)
    except Exception:
        file.seek(0)
        df_raw = pd.read_csv(file, encoding="latin-1")

    if df_raw.empty:
        return pd.DataFrame()

    ts_col  = _find_first(df_raw.columns, SD_TS_CANDIDATES)
    pm_col  = _find_first(df_raw.columns, SD_PM25_CANDIDATES)
    hum_col = _find_first(df_raw.columns, SD_HUM_CANDIDATES)
    tmp_col = _find_first(df_raw.columns, SD_TEMP_CANDIDATES)
    prs_col = _find_first(df_raw.columns, SD_PRES_CANDIDATES)
    lat_col = _find_first(df_raw.columns, ["latitude","lat","Latitude","Lat"])
    lon_col = _find_first(df_raw.columns, ["longitude","lon","Longitude","Lon"])

    if ts_col is None or pm_col is None:
        return pd.DataFrame()

    ts = df_raw[ts_col].apply(_parse_any_timestamp)
    ts = pd.to_datetime(ts, utc=True)
    df = pd.DataFrame({"time_stamp": ts})
    df["pm2.5_atm"] = pd.to_numeric(df_raw[pm_col], errors="coerce")
    df["humidity"] = pd.to_numeric(df_raw[hum_col], errors="coerce") if hum_col else np.nan
    df["temperature"] = pd.to_numeric(df_raw[tmp_col], errors="coerce") if tmp_col else np.nan
    df["pressure"] = pd.to_numeric(df_raw[prs_col], errors="coerce") if prs_col else np.nan

    lat = None; lon = None
    if lat_col and lon_col:
        lat_series = pd.to_numeric(df_raw[lat_col], errors="coerce")
        lon_series = pd.to_numeric(df_raw[lon_col], errors="coerce")
        if lat_series.notna().any() and lon_series.notna().any():
            lat = float(lat_series.dropna().iloc[0])
            lon = float(lon_series.dropna().iloc[0])

    df = df.dropna(subset=["time_stamp", "pm2.5_atm"])
    if df.empty:
        return df

    df = _resample_to(df, avg_mins)
    df["sensor_for_history"] = f"SD_{index_num}"
    df["source"] = "SD"
    df["latitude"]  = lat if lat is not None else fallback_lat
    df["longitude"] = lon if lon is not None else fallback_lon
    return df

def exposure_stats(df: pd.DataFrame, factor: float = 1.0):
    if df.empty:
        return {
            "overall_mean": np.nan,
            "overall_factor_who": np.nan,
            "overall_factor_caaqs": np.nan,
            "daily": pd.DataFrame(columns=["date","outdoor","sleeping","band"])
        }
    d = df.copy()
    d["date"] = d["time_stamp"].dt.tz_convert("UTC").dt.date
    outdoor = d["pm2.5_atm"].mean()
    def band(v):
        if v <= WHO_24H: return "≤ WHO (15)"
        if v <= CAAQS_24H: return "15–28"
        return "≥ CAAQS (28)"
    daily = d.groupby("date", as_index=False)["pm2.5_atm"].mean().rename(columns={"pm2.5_atm":"outdoor"})
    daily["sleeping"] = daily["outdoor"] * factor
    daily["band"] = daily["outdoor"].apply(band)
    return {
        "overall_mean": outdoor,
        "overall_factor_who": (outdoor / WHO_24H) if WHO_24H else np.nan,
        "overall_factor_caaqs": (outdoor / CAAQS_24H) if CAAQS_24H else np.nan,
        "daily": daily
    }

# ========================================
# Sidebar controls
# ========================================
st.sidebar.header("Settings")

data_mode = st.sidebar.radio(
    "Data source",
    ["PurpleAir API", "SD-card CSVs", "Both (combine)"],
    index=0
)

api_key = ""
if data_mode in ("PurpleAir API", "Both (combine)"):
    api_key = st.sidebar.text_input("PurpleAir Read API Key", os.getenv("PURPLEAIR_API_KEY",""), type="password")
    if not api_key:
        st.sidebar.info("Enter your PurpleAir API key (required for PurpleAir modes).")

# Areas
default_areas = pd.DataFrame([
    {"Area":"Greater Sudbury", "Lat":46.49, "Lon":-81.01, "BoxW_km":25, "BoxH_km":20},
    {"Area":"Timmins", "Lat":48.47, "Lon":-81.33, "BoxW_km":25, "BoxH_km":20},
    {"Area":"Sault Ste. Marie", "Lat":46.52, "Lon":-84.33, "BoxW_km":25, "BoxH_km":20},
])
uploaded_areas = st.sidebar.file_uploader("Optional: areas.csv (Area,Lat,Lon,BoxW_km,BoxH_km)", type=["csv"])
areas = pd.read_csv(uploaded_areas) if uploaded_areas is not None else default_areas

area_name = st.sidebar.selectbox("Deployment area", areas["Area"].tolist())
sel_area = areas[areas["Area"]==area_name].iloc[0]
N_nearest = st.sidebar.slider("Nearest PurpleAir sensors to average", min_value=1, max_value=5, value=3)

# Date window
today = date.today()
default_end = today
default_start = today - timedelta(days=7)
date_range = st.sidebar.date_input("Deployment date range", (default_start, default_end))
if isinstance(date_range, tuple):
    start_date, end_date = date_range
else:
    start_date, end_date = default_start, default_end

avg_mins = st.sidebar.selectbox("Averaging (minutes)", [10, 15, 30, 60], index=0)

sleep_option = st.sidebar.selectbox("Sleep condition", ["Tent (−10%)","House (Unknown Ventilation, −75%)","House (HVAC, −50%)"])
sleep_factor = {"Tent (−10%)":0.90, "House (Unknown Ventilation, −75%)":0.25, "House (HVAC, −50%)":0.50}[sleep_option]

# SD CSVs
sd_files = None
if data_mode in ("SD-card CSVs", "Both (combine)"):
    sd_files = st.sidebar.file_uploader(
        "Upload SD-card CSV file(s)",
        type=["csv"], accept_multiple_files=True
    )
    st.sidebar.caption("Auto-detects timestamp & PM2.5 columns; resamples to chosen averaging.")

# PurpleAir sensors list
sensors_df = None
if data_mode in ("PurpleAir API", "Both (combine)"):
    st.sidebar.markdown("---")
    st.sidebar.subheader("PurpleAir sensors")
    uploaded_sensors = st.sidebar.file_uploader("Optional: sensors.csv (sensor_index column). Leave empty to use sample 89123.", type=["csv"])
    sensors_df = pd.read_csv(uploaded_sensors) if uploaded_sensors is not None else pd.DataFrame({"sensor_index":[89123]})

# ========================================
# Title / header
# ========================================
st.title("Deployment Exposure Dashboard")
st.caption("Outdoor = full exposure; Sleeping = Outdoor × chosen factor. All values in µg/m³.")

left, right = st.columns([1,1])
with left:
    st.markdown(f"**Area:** {area_name}  \n**Center:** {sel_area['Lat']:.4f}, {sel_area['Lon']:.4f}")
with right:
    st.markdown(f"**Dates:** {start_date} → {end_date}  \n**Average:** {avg_mins} min  \n**Sleep:** {sleep_option}")

start_dt = datetime.combine(start_date, datetime.min.time()).replace(tzinfo=timezone.utc)
end_dt = datetime.combine(end_date, datetime.max.time()).replace(tzinfo=timezone.utc)

# ========================================
# Build data: PurpleAir
# ========================================
pa_meta = pd.DataFrame()
pa_data = pd.DataFrame()

if data_mode in ("PurpleAir API", "Both (combine)"):
    if not api_key:
        st.error("PurpleAir key required for this mode.")
        st.stop()

    meta_rows = []
    for sid in sensors_df["sensor_index"].astype(str).tolist():
        try:
            m = purpleair_meta(sid, api_key)
            for k in ["latitude","longitude","parent_id","sensor_index"]:
                if k not in m:
                    m[k] = None
            m["latitude"]  = pd.to_numeric(m["latitude"], errors="coerce")
            m["longitude"] = pd.to_numeric(m["longitude"], errors="coerce")
            m["sensor_for_history"] = resolve_parent(sid, api_key)
            meta_rows.append(m)
        except Exception as e:
            st.sidebar.error(f"Sensor {sid}: {e}")

    pa_meta = pd.DataFrame(meta_rows)
    if pa_meta.empty:
        if data_mode == "PurpleAir API":
            st.error("No valid PurpleAir sensors available.")
            st.stop()
    else:
        pa_meta["dist_km"] = np.nan
        mask = pa_meta["latitude"].notna() & pa_meta["longitude"].notna()
        pa_meta.loc[mask, "dist_km"] = pa_meta.loc[mask].apply(
            lambda r: haversine_km(sel_area["Lat"], sel_area["Lon"], float(r["latitude"]), float(r["longitude"])),
            axis=1
        )
        pa_meta = pa_meta.dropna(subset=["dist_km"])
        if pa_meta.empty and data_mode == "PurpleAir API":
            st.error("PurpleAir sensors have no coordinates; cannot compute nearest.")
            st.stop()

        meta_sorted = pa_meta.sort_values("dist_km").head(N_nearest)
        st.markdown(f"**Nearest PurpleAir sensors:** {', '.join(meta_sorted['sensor_for_history'].astype(str).tolist())}")

        frames = []
        for sid in meta_sorted["sensor_for_history"].astype(str).unique():
            try:
                df = purpleair_history(sid, start_dt, end_dt, int(avg_mins), api_key, fields=DEFAULT_FIELDS)
                frames.append(df)
            except Exception as e:
                st.error(f"History error for sensor {sid}: {e}")
        if frames:
            pa_data = pd.concat(frames, ignore_index=True)
            pa_data = pa_data.dropna(subset=["pm2.5_atm"])
            if not pa_data.empty:
                pa_data = pa_data.sort_values("time_stamp")
                pa_data["time_stamp"] = pd.to_datetime(pa_data["time_stamp"], utc=True)

# ========================================
# Build data: SD CSVs
# ========================================
sd_meta = pd.DataFrame(columns=["sensor_for_history","latitude","longitude"])
sd_data = pd.DataFrame()

if data_mode in ("SD-card CSVs", "Both (combine)") and sd_files:
    sd_frames = []
    sd_meta_rows = []
    for idx, f in enumerate(sd_files, start=1):
        df = parse_sd_csv(f, int(avg_mins), float(sel_area["Lat"]), float(sel_area["Lon"]), idx)
        if df.empty:
            st.warning(f"Skipped file '{getattr(f, 'name', f)}' (no usable timestamp/PM2.5 columns).")
            continue
        sd_frames.append(df)
        sd_meta_rows.append({
            "sensor_for_history": df["sensor_for_history"].iloc[0],
            "latitude": df["latitude"].iloc[0],
            "longitude": df["longitude"].iloc[0],
        })
    if sd_frames:
        sd_data = pd.concat(sd_frames, ignore_index=True)
        sd_data = sd_data.dropna(subset=["pm2.5_atm"])
        sd_data = sd_data.sort_values("time_stamp")
        sd_data["time_stamp"] = pd.to_datetime(sd_data["time_stamp"], utc=True)
        sd_meta = pd.DataFrame(sd_meta_rows)

# ========================================
# Combine according to mode
# ========================================
frames_all = []
if not pa_data.empty and data_mode in ("PurpleAir API", "Both (combine)"):
    frames_all.append(pa_data[["time_stamp","pm2.5_atm","temperature","humidity","pressure","sensor_for_history","source"]])
if not sd_data.empty and data_mode in ("SD-card CSVs", "Both (combine)"):
    frames_all.append(sd_data[["time_stamp","pm2.5_atm","temperature","humidity","pressure","sensor_for_history","source"]])

if not frames_all:
    st.warning("No data returned for the selected period/sources. Upload SD CSVs and/or check your PurpleAir key & dates.")
    st.stop()

data = pd.concat(frames_all, ignore_index=True)
data = data.sort_values("time_stamp")

# ========================================
# Metrics
# ========================================
def exposure_stats(df: pd.DataFrame, factor: float = 1.0):
    if df.empty:
        return {"overall_mean": np.nan, "overall_factor_who": np.nan, "overall_factor_caaqs": np.nan, "daily": pd.DataFrame(columns=["date","outdoor","sleeping","band"])}
    d = df.copy()
    d["date"] = d["time_stamp"].dt.tz_convert("UTC").dt.date
    outdoor = d["pm2.5_atm"].mean()
    def band(v):
        if v <= WHO_24H: return "≤ WHO (15)"
        if v <= CAAQS_24H: return "15–28"
        return "≥ CAAQS (28)"
    daily = d.groupby("date", as_index=False)["pm2.5_atm"].mean().rename(columns={"pm2.5_atm":"outdoor"})
    daily["sleeping"] = daily["outdoor"] * factor
    daily["band"] = daily["outdoor"].apply(band)
    return {
        "overall_mean": outdoor,
        "overall_factor_who": (outdoor / WHO_24H) if WHO_24H else np.nan,
        "overall_factor_caaqs": (outdoor / CAAQS_24H) if CAAQS_24H else np.nan,
        "daily": daily
    }

stats = exposure_stats(data, factor=sleep_factor)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Outdoor Avg (µg/m³)", f"{stats['overall_mean']:.1f}" if pd.notna(stats['overall_mean']) else "—")
k2.metric("WHO Factor (×15)", f"{stats['overall_factor_who']:.2f}" if pd.notna(stats['overall_factor_who']) else "—")
k3.metric("CAAQS Factor (×28)", f"{stats['overall_factor_caaqs']:.2f}" if pd.notna(stats['overall_factor_caaqs']) else "—")
k4.metric("Sleeping Avg (µg/m³)", f"{(stats['overall_mean']*sleep_factor):.1f}" if pd.notna(stats['overall_mean']) else "—")

# ========================================
# Charts
# ========================================
st.subheader("Time series (Outdoor vs. Sleeping)")
fig1, ax1 = plt.subplots(figsize=(10,4))
agg = data.groupby("time_stamp", as_index=False)["pm2.5_atm"].mean()
ax1.plot(agg["time_stamp"], agg["pm2.5_atm"], label="Outdoor")
ax1.plot(agg["time_stamp"], agg["pm2.5_atm"]*sleep_factor, label="Sleeping")
ax1.set_xlabel("Time"); ax1.set_ylabel("µg/m³"); ax1.legend()
st.pyplot(fig1, clear_figure=True)

st.subheader("Daily exposure (Outdoor; WHO/CAAQS reference)")
daily = stats["daily"]
fig2, ax2 = plt.subplots(figsize=(10,4))
ax2.barh(daily["date"].astype(str), daily["outdoor"])
ax2.axvline(WHO_24H, linestyle="--"); ax2.axvline(CAAQS_24H, linestyle="--")
ax2.set_xlabel("µg/m³"); ax2.set_ylabel("Date")
st.pyplot(fig2, clear_figure=True)

# ========================================
# Plain map with location box & community labels
# ========================================
st.subheader("Map (plain) with location box and community labels")

# Community labels (optional upload)
uploaded_coms = st.file_uploader("Optional: communities.csv (community,lat,lon)", type=["csv"], key="coms")
if uploaded_coms is not None:
    communities = pd.read_csv(uploaded_coms)
else:
    communities = pd.DataFrame([
        {"community":"Chelmsford","lat":46.6128,"lon":-81.1967},
        {"community":"Azilda","lat":46.5588,"lon":-81.1329},
        {"community":"Garson","lat":46.5602,"lon":-80.8697},
    ])

m = folium.Map(location=[sel_area["Lat"], sel_area["Lon"]], tiles="CartoDB Positron", zoom_start=8, control_scale=True)
poly = geodesic_box(sel_area["Lat"], sel_area["Lon"], float(sel_area["BoxW_km"]), float(sel_area["BoxH_km"]))
folium.Polygon(locations=poly, fill=True, fill_opacity=0.3, weight=2).add_to(m)

for _, r in communities.iterrows():
    folium.Marker(
        [r["lat"], r["lon"]],
        icon=DivIcon(icon_size=(150,24), icon_anchor=(0,0),
                     html=f'<div style="font-size:14px; color:#111; background:rgba(255,255,255,0.6); padding:2px 4px; border-radius:4px;">{r["community"]}</div>')
    ).add_to(m)

st_folium(m, height=420, use_container_width=True)

# ========================================
# Downloads
# ========================================
st.subheader("Downloads")
csv_out = data[["time_stamp","sensor_for_history","source","pm2.5_atm","temperature","humidity","pressure"]].copy()
st.download_button("Download time series (CSV)", data=csv_out.to_csv(index=False).encode("utf-8"),
                   file_name="exposure_timeseries.csv", mime="text/csv")

daily_out = daily.copy()
st.download_button("Download daily exposure (CSV)", data=daily_out.to_csv(index=False).encode("utf-8"),
                   file_name="daily_exposure.csv", mime="text/csv")

st.info("Run with:  streamlit run app.py  •  For PurpleAir modes, set PURPLEAIR_API_KEY or paste your key in the sidebar.  •  SD CSVs can be mixed with PurpleAir or used alone.")
