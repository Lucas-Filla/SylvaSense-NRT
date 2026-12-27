import json
import os
from datetime import date

import folium
import numpy as np
import requests
import streamlit as st
from rasterio.errors import RasterioError
from rasterio.transform import array_bounds
from streamlit_folium import st_folium

from inference import to_rgb
from src.data_pipeline import get_grid
from src.nrt import list_clearings, scan
from src.patterns import MODEL, cleared_map, fishbone_score
from src.predict import WEIGHTS, load_model

NEW, OLD = '#ff3b30', '#ffb000'


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data(ttl=6 * 3600, max_entries=5, show_spinner=False)
def run_scan(longitude, latitude, size, end, days):
    bar = st.progress(0.0, "Building the 'before' picture from last year's dry season...")
    result = scan(get_model()[0], longitude, latitude, size, end, days,
                  progress=lambda done, day: bar.progress(done, f"Checking the satellite pass from {day}..."))
    bar.empty()
    return result


@st.cache_data(max_entries=50, show_spinner="Looking for fishbone patterns in the surrounding 50 km...")
def surroundings(longitude, latitude):
    area = cleared_map(longitude, latitude)
    return area, fishbone_score(area)


def shape_name(straightness):
    return "Straight-edged" if straightness > .7 else "Irregular"


def when(clearing, key):
    #loss from before the scan window has no real date, only the day we first noticed it
    return clearing[key] if clearing['new'] else 'before this scan'


def to_geojson(clearings):
    return json.dumps({'type': 'FeatureCollection', 'features': [{
        'type': 'Feature', 'geometry': c['geometry'],
        'properties': {
            'hectares': round(c['hectares'], 2),
            'status': 'New' if c['new'] else 'Older',
            'last_seen_as_forest': when(c, 'last_forest'),
            'confirmed': when(c, 'confirmed'),
            'shape': shape_name(c['straightness']),
        }} for c in clearings]})


def build_map(result, clearings, transform):
    size = result['before'].shape[1]
    west, south, east, north = array_bounds(size, size, transform)
    bounds = [[south, west], [north, east]]

    m = folium.Map(tiles=None)
    folium.TileLayer('OpenStreetMap', name='Street map').add_to(m)
    both = np.concatenate([result['before'], result['after']])
    for date_name, name in (('before', 'Last year'), ('after', 'Newest clear view')):
        #folium distorts the colors of anything that isn't already 8-bit RGBA. Cloudy pixels are see-through
        rgba = (np.dstack([to_rgb(both, date_name), result['visible']]) * 255).astype(np.uint8)
        folium.raster_layers.ImageOverlay(rgba, bounds, name=name).add_to(m)
    if clearings:
        fields = ['hectares', 'status', 'last_seen_as_forest', 'confirmed', 'shape']
        folium.GeoJson(
            to_geojson(clearings), name='Forest loss (red = new, orange = older)',
            style_function=lambda f: {'color': NEW if f['properties']['status'] == 'New' else OLD, 'weight': 2, 'fillOpacity': 0.2},
            tooltip=folium.GeoJsonTooltip(fields, ['Hectares', 'Status', 'Last seen as forest', 'Confirmed', 'Shape'])
        ).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds(bounds)
    return m


st.set_page_config(page_title="SylvaSense NRT", layout="wide")
st.title("SylvaSense NRT: Amazon Rainforest Monitoring")
st.write("Checks every new Sentinel-2 pass for forest loss, and looks for the road patterns that come with it.")

if not os.path.exists(WEIGHTS):
    st.error(f"No trained model found at {WEIGHTS}.")
    st.stop()

with st.sidebar.form("settings"):
    st.header("Target Settings")
    longitude = st.number_input("Longitude", -80.0, -45.0, -63.90, format="%.4f")
    #north of the equator June-September is the rainy season, so the "before" picture would be cloudy
    latitude = st.number_input("Latitude", -18.0, 0.0, -8.76, format="%.4f")
    width_km = st.slider("Area width (km)", 6, 13, 8)
    end = st.date_input("Latest date", date.today(), min_value=date(2020, 1, 1), max_value=date.today())
    days = st.slider("Days to look back", 30, 120, 60, step=15, help="Loss inside this window is marked new")
    if st.form_submit_button("Run scan", type="primary"):
        st.session_state.scan_settings = (longitude, latitude, width_km * 100, end, days)

#Settings live in session_state because clicking the map reruns this whole script
if 'scan_settings' not in st.session_state:
    st.info("Pick a location in the sidebar and press **Run scan**.")
    st.stop()

longitude, latitude, size, end, days = st.session_state.scan_settings
try:
    result = run_scan(longitude, latitude, size, end, days)
    area, fishbone = surroundings(longitude, latitude)
except (ValueError, RasterioError, requests.RequestException) as e:
    st.error(f"Scan failed: {e}")
    st.stop()

threshold = st.slider("Detection threshold", 0.1, 0.9, float(get_model()[1]), step=0.05,
                      help="Lower catches more but raises more false alarms")
transform = get_grid(longitude, latitude, size)
clearings = list_clearings(result, threshold, transform, latitude)
new = [c for c in clearings if c['new']]

a, b, c, d = st.columns(4)
a.metric("New forest loss", f"{sum(x['hectares'] for x in new):,.1f} ha")
b.metric("New clearings", len(new))
c.metric("Newest usable photo", result['dates'][-1])
d.metric("Fishbone pattern nearby", "Yes" if fishbone > MODEL['threshold'] else "No", help=f"Score: {fishbone:.2f} out of 1")

st_folium(build_map(result, clearings, transform), height=600, use_container_width=True, returned_objects=[])
st.caption(f"Based on {len(result['dates'])} usable satellite passes since {result['dates'][0]}. Outlines are model predictions, "
           "not proof. Loss is confirmed after two clear views in a row, so cloudy weeks cause delays. "
           "A fishbone pattern is a sign of road-driven settlement, not evidence that clearing was illegal.")

left, right = st.columns([2, 1])
with left:
    st.subheader("Clearings")
    if clearings:
        st.dataframe([{
            'Status': 'New' if x['new'] else 'Older', 'Hectares': round(x['hectares'], 1),
            'Last seen as forest': when(x, 'last_forest'), 'Confirmed': when(x, 'confirmed'),
            'Shape': shape_name(x['straightness']), 'Latitude': round(x['latitude'], 5), 'Longitude': round(x['longitude'], 5),
        } for x in clearings], hide_index=True)
        st.download_button("Download outlines (GeoJSON)", to_geojson(clearings), "clearings.geojson")
    else:
        st.write("No forest loss found.")
with right:
    st.subheader("Surrounding 50 km")
    st.image(area, caption="White = cleared by the end of 2025", clamp=True, use_container_width=True)
