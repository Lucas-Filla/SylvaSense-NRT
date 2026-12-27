import numpy as np
import torch
from rasterio.features import shapes, sieve
from shapely.geometry import shape

from src.data_pipeline import U_NET_BANDS, normalize
from src.models.unet import UNet

WEIGHTS = "weights/unet_change.pth"


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def load_model(path=WEIGHTS, device=None):
    """Returns the trained model and the probability cutoff picked during training"""
    device = device or get_device()
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = UNet(in_channels=len(U_NET_BANDS), out_channels=1).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, checkpoint['threshold']


def predict(model, raw, window=256, stride=128, batch_size=8):
    """Slides an overlapping window over a (12, H, W) raw image and blends the results into one probability map"""
    device = next(model.parameters()).device
    _, H, W = raw.shape
    #pad so the windows cover every pixel, including the edges
    pad_h = max(window - H, 0) + (-max(H - window, 0)) % stride
    pad_w = max(window - W, 0) + (-max(W - window, 0)) % stride
    x = np.pad(normalize(raw), ((0, 0), (0, pad_h), (0, pad_w)), mode='symmetric')

    #windows count most at their center, where the U-Net has the most context
    ramp = np.hanning(window + 2)[1:-1]
    weight = np.outer(ramp, ramp).astype(np.float32)

    total = np.zeros(x.shape[1:], dtype=np.float32)
    weights = np.zeros_like(total)
    corners = [(r, c) for r in range(0, x.shape[1] - window + 1, stride)
                      for c in range(0, x.shape[2] - window + 1, stride)]

    with torch.no_grad():
        for i in range(0, len(corners), batch_size):
            batch = corners[i:i+batch_size]
            tiles = np.stack([x[:, r:r+window, c:c+window] for r, c in batch])
            probs = torch.sigmoid(model(torch.from_numpy(tiles).to(device))).cpu().numpy()[:, 0]
            for (r, c), p in zip(batch, probs):
                total[r:r+window, c:c+window] += p * weight
                weights[r:r+window, c:c+window] += weight

    return (total / weights)[:H, :W]


def pixel_hectares(transform, lat):
    """Area of one pixel. Degrees of longitude shrink away from the equator"""
    meters = 111319.49
    return transform.a * meters * np.cos(np.radians(lat)) * -transform.e * meters / 10000


def find_clearings(mask, transform, lat, min_hectares=0.5):
    """Turns a prediction mask into a list of separate clearings, largest first"""
    hectares = pixel_hectares(transform, lat)
    min_pixels = max(int(np.ceil(min_hectares / hectares)), 1)
    mask = sieve(mask.astype(np.uint8), min_pixels) #removes specks, fills pinholes

    clearings = []
    for geometry, _ in shapes(mask, mask=mask == 1, transform=transform):
        polygon = shape(geometry)
        point = polygon.representative_point()
        clearings.append({
            'hectares': polygon.area / abs(transform.a * transform.e) * hectares,
            'latitude': point.y,
            'longitude': point.x,
            'geometry': geometry,
        })
    return sorted(clearings, key=lambda c: -c['hectares'])
