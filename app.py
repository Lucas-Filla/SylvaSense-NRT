import json
import os
from datetime import date, timedelta

import ee
import folium
import numpy as np
import streamlit as st
from rasterio.io import MemoryFile
from rasterio.transform import array_bounds
from streamlit_folium import st_folium

from inference import to_rgb
from src.data_pipeline import U_NET_BANDS, download, get_aoi, get_change_image, get_grid, init_ee
from src.predict import WEIGHTS, find_clearings, load_model, predict


@st.cache_resource
def get_model():
    return load_model()


@st.cache_resource
def connect():
    init_ee()


def years_back(day, years):
    try:
        return day.replace(year=day.year - years)
    except ValueError: #Feb 29
        return day.replace(year=day.year - years, day=28)


@st.cache_data(ttl=3600, max_entries=20, show_spinner=False)
def scan(longitude, latitude, size, end, days, years):
    """Downloads before/after imagery and runs the U-Net on it"""
    connect()
    after = (end - timedelta(days=days), end)
    before = tuple(years_back(d, years) for d in after)
    windows = [tuple(d.isoformat() for d in w) for w in (before, after)]

    image = get_change_image(get_aoi(longitude, latitude, size), *windows)
    raw = download(image, U_NET_BANDS + ['VALID'], longitude, latitude, size)
    valid = raw[-1] == 1
    probability = predict(get_model()[0], raw[:-1])
    return raw[:-1], valid, probability, windows


def to_geotiff(mask, transform):
    with MemoryFile() as memory:
        with memory.open(driver='GTiff', height=mask.shape[0], width=mask.shape[1], count=1,
                         dtype='uint8', crs='EPSG:4326', transform=transform, compress='lzw') as f:
            f.write(mask.astype(np.uint8), 1)
        return memory.read()


def to_geojson(clearings):
    return json.dumps({'type': 'FeatureCollection', 'features': [
        {'type': 'Feature', 'geometry': c['geometry'], 'properties': {'hectares': round(c['hectares'], 2)}}
        for c in clearings
    ]})


def build_map(raw, valid, clearings, transform, windows):
    size = raw.shape[1]
    west, south, east, north = array_bounds(size, size, transform)
    bounds = [[south, west], [north, east]]

    m = folium.Map(tiles=None)
    folium.TileLayer('OpenStreetMap', name='Street map').add_to(m)
    for when, (start, end) in zip(('before', 'after'), windows):
        #folium distorts the colors of anything that isn't already 8-bit RGBA. Cloudy pixels are see-through
        rgba = (np.dstack([to_rgb(raw, when), valid]) * 255).astype(np.uint8)
        folium.raster_layers.ImageOverlay(rgba, bounds, name=f"{when.title()} ({start} to {end})").add_to(m)
    if clearings:
        folium.GeoJson(
            to_geojson(clearings), name='Detected forest loss',
            style_function=lambda _: {'color': '#ff3b30', 'weight': 2, 'fillOpacity': 0.25},
            tooltip=folium.GeoJsonTooltip(['hectares'], ['Hectares'])
        ).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds(bounds)
    return m


st.set_page_config(page_title="SylvaSense NRT", layout="wide")
st.title("SylvaSense NRT: Amazon Rainforest Monitoring")
st.write("Compares recent Sentinel-2 imagery with the same season in an earlier year and flags new forest loss.")

if not os.path.exists(WEIGHTS):
    st.error(f"No trained model found at {WEIGHTS}. Run train.py first.")
    st.stop()

with st.sidebar.form("settings"):
    st.header("Target Settings")
    longitude = st.number_input("Longitude", -180.0, 180.0, -63.90, format="%.4f")
    latitude = st.number_input("Latitude", -60.0, 60.0, -8.76, format="%.4f")
    width_km = st.slider("Area width (km)", 3, 15, 8)
    end = st.date_input("Latest date", date.today(), min_value=date(2020, 1, 1), max_value=date.today())
    days = st.slider("Days of imagery to combine", 30, 180, 90, step=15,
                     help="Longer windows see through more cloud, shorter ones are more recent")
    years = st.radio("Compare with", [1, 2], format_func=lambda n: f"{n} year{'s' if n > 1 else ''} earlier", horizontal=True)
    if st.form_submit_button("Run scan", type="primary"):
        st.session_state.scan_settings = (longitude, latitude, width_km * 100, end, days, years)

#Settings live in session_state because clicking the map reruns this whole script
if 'scan_settings' not in st.session_state:
    st.info("Pick a location in the sidebar and press **Run scan**.")
    st.stop()

longitude, latitude, size, end, days, years = st.session_state.scan_settings
try:
    with st.spinner("Downloading satellite imagery and running the U-Net..."):
        raw, valid, probability, windows = scan(longitude, latitude, size, end, days, years)
except (ValueError, RuntimeError, ee.EEException) as e:
    st.error(f"Scan failed: {e}")
    st.stop()

threshold = st.slider("Detection threshold", 0.05, 0.95, float(get_model()[1]), step=0.05,
                      help="Lower catches more clearings but raises more false alarms")
transform = get_grid(longitude, latitude, size)
clearings = find_clearings((probability > threshold) & valid, transform, latitude)
total = sum(c['hectares'] for c in clearings)
clear_view = valid.mean()

a, b, c = st.columns(3)
a.metric("Forest loss detected", f"{total:,.1f} ha")
b.metric("Separate clearings", len(clearings))
c.metric("Area with a clear view", f"{clear_view:.0%}")
if clear_view < 0.8:
    st.warning("Clouds hid part of this area, so some clearings may be missing. Try combining more days.")

st_folium(build_map(raw, valid, clearings, transform, windows), height=600, use_container_width=True, returned_objects=[])
st.caption("Red outlines are model predictions, not confirmed deforestation. "
           "The model can't tell whether clearing was legal, and fire or flooding can look similar.")

if clearings:
    st.subheader("Largest clearings")
    st.dataframe([
        {'Hectares': round(c['hectares'], 1), 'Latitude': round(c['latitude'], 5), 'Longitude': round(c['longitude'], 5)}
        for c in clearings[:20]
    ], hide_index=True)
    left, right = st.columns(2)
    left.download_button("Download outlines (GeoJSON)", to_geojson(clearings), "clearings.geojson")
    right.download_button("Download mask (GeoTIFF)", to_geotiff((probability > threshold) & valid, transform), "clearings.tif")
