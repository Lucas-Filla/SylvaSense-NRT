# SylvaSense-NRT: A Near-Real-Time Deforestation Tracker

Sylva = Latin for *wood, **forest**, or woodland*<br>
Sense = We're sensing that ***sylva***<br>
NRT = Near-real-time

SylvaSense NRT checks every new ***Sentinel-2*** satellite pass over the Amazon for forest loss. A ***U-Net*** compares each photo with last year's dry season, and loss is confirmed once two clear photos in a row agree. It also looks at the surrounding 50 km for the "fishbone" road pattern that often comes with deforestation.

![Dashboard](results/dashboard.png)
*A scan in Pará, Brazil, from October 2026. Much of the loss here looks like fire damage spreading from the road, and smoke can make the outlines larger than the real area.*

## Results

I replayed every satellite pass from May to December 2026 in order, as if it were live, on three regions that weren't used for training or tuning.

| Method | Clearings caught | Typical delay | Within 15 days | Flagged area that was real |
|---|---|---|---|---|
| NDVI drop (simple method) | 36 of 36 | 5 days | 92% | 29% |
| **SylvaSense U-Net** | **36 of 36** | **5 days** | **94%** | **82%** |

The simple method is just as fast, but most of what it flags is wrong. The U-Net's advantage is that you can trust its alerts.

- **Clearings** are places of at least half a hectare where a [GLAD](https://glad.umd.edu/) alert and a lasting drop in moisture both confirm the loss.
- **Delay** is counted from the first clear photo where the loss was visible.

**Fishbone detector:** finds about 83% of fishbones with 11% false alarms (cross-validated on 212 map squares that were labeled by eye).

## How it works

1. **Before picture:** a cloud-free blend of last year's June to September photos.
2. **New photos:** each satellite pass is read straight from a free public archive, usually within hours of being published.
3. **Detection:** the U-Net compares the two using visible light, near-infrared, short-wave infrared, and NDVI (a measure of plant health).
4. **Confirmation:** two clear views in a row must agree, which filters out most leftover cloud and haze.
5. **Pattern check:** a Fourier transform looks for evenly spaced cleared strips in the surrounding 50 km.

## Running it

You need Python 3.10+. The trained model is included, and the dashboard needs no account or API key.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Reproduce the results (about 8 GB of downloads):

```bash
python -m src.nrt_dataset
python evaluate_nrt.py
```

Train it yourself (a GPU is strongly recommended), or run the tests:

```bash
python train_nrt.py --steps 4000
python -m pytest
```

`src/generate_dataset.py`, `train.py`, `evaluate.py` and `inference.py` are my first version, which compared yearly blends from Google Earth Engine. They need an Earth Engine project id in `.env`.

## Limitations

- **It can't tell whether clearing is illegal.** A fishbone is a sign of road-driven settlement, and many began as legal, government-planned projects.
- **Fire counts as forest loss.** Smoke and very dry forest can also make the outlines too large.
- **The rainy season is slower and less reliable.** The tested clearings were from May to early November. Clouds add delays, and flooding or cloud shadow can cause false alarms.
- **It misses brand-new fishbones** that are still only thin roads.
- **Small-scale logging** of a few trees is hard to see at 10 m per pixel.
- **It only covers the Amazon south of the equator.**

## Motivation

Sustainability is a very important practice to me, and illegal logging / deforestation goes directly against it. This project serves as a chance for me to directly support sustainability while enhancing my programming knowledge and skills.

## Tech Stack
- **Data:** Sentinel-2 (AWS Open Data, Google Earth Engine), Hansen Global Forest Change, GLAD alerts
- **AI/ML:** PyTorch / U-Net
- **Geospatial:** Rasterio, Shapely, NumPy, SciPy
- **Dashboard:** Streamlit, Folium

## Resources that helped me

https://www.geeksforgeeks.org/machine-learning/u-net-architecture-explained/<br>
https://earthengine.google.com/<br>
https://developers.google.com/earth-engine/datasets/catalog/UMD_hansen_global_forest_change_2025_v1_13<br>
https://www.nasa.gov/missions/landsat/landsat-top-10-international-deforestation-patterns-in-tropical-rainforests/
