"""
Pipeline diagram with real IGN imagery (D013, 2026 run).

    DPVM_OUTPUTS=/path/to/outputs python3 assets/build_pipeline_svg.py

Needs the outputs of a D013 2026 run (arrays_characteristics_13_2026.geojson) in
DPVM_OUTPUTS. Downloads the BD ORTHO, the LiDAR HD surface model and the BD TOPO
buildings from the Géoplateforme (cached in ~/.cache/dpvm-diagram) and writes
assets/pipeline.svg and docs/assets/pipeline.svg (images embedded; step 1 animated
with SMIL, static renderers show the final state).

  1 classification   a 4 x 3 grid of 60 m patches (299 px x 0.2 m): the grid appears, then
                     every patch is classified at once (green positive, red negative)
  2 segmentation     one positive patch, PV mask
  3 characterization the same patch on the LiDAR HD surface model (shaded), azimuth arrows
  4 post-processing  another place: rooftop rows kept (green), a pool cover off buildings
                     dropped (red); BD TOPO buildings in white
"""
import base64, io, math, os, urllib.parse, urllib.request
import geopandas as gpd, numpy as np
from PIL import Image, ImageEnhance
from shapely.geometry import box

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.expanduser("~/.cache/dpvm-diagram"); os.makedirs(CACHE, exist_ok=True)
DATA = os.environ.get("DPVM_OUTPUTS", ".")
INK, MUTED, LINE, ACC = "#1d1d1f", "#6e6e73", "#b9bcc2", "#2a6fdb"
GREEN, RED = "#2f9e44", "#e03131"

P, NC, NR = 60, 4, 3                          # patch side (m), patches
SEARCH = (909700, 6241700, 910300, 6242300)   # residential area where the grid is chosen
PP = (880032, 6260548)                        # post-processing example (centre, Lambert 93)
POST = (PP[0] - 40, PP[1] - 30, PP[0] + 40, PP[1] + 30)


def get(url, path):
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)
    return path


def wms(layer, bbox, w, h, fmt="image/jpeg"):
    q = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS=layer, STYLES="", CRS="EPSG:2154",
             BBOX=",".join(map(str, bbox)), WIDTH=w, HEIGHT=h, FORMAT=fmt)
    name = f"{layer.split('.')[0][:12]}_{int(bbox[0])}_{int(bbox[1])}_{int(bbox[2] - bbox[0])}_{w}x{h}"
    return get("https://data.geopf.fr/wms-r?" + urllib.parse.urlencode(q), os.path.join(CACHE, name))


def ortho(bbox, w, h):
    return Image.open(wms("ORTHOIMAGERY.ORTHOPHOTOS", bbox, w, h)).convert("RGB")


def buildings(bbox):
    q = dict(SERVICE="WFS", VERSION="2.0.0", REQUEST="GetFeature", TYPENAMES="BDTOPO_V3:batiment",
             BBOX=",".join(map(str, bbox)) + ",EPSG:2154", SRSNAME="EPSG:2154", OUTPUTFORMAT="application/json")
    path = get("https://data.geopf.fr/wfs/ows?" + urllib.parse.urlencode(q),
               os.path.join(CACHE, f"bati_{int(bbox[0])}_{int(bbox[1])}.geojson"))
    return gpd.read_file(path).set_crs(2154, allow_override=True)


def dsm_shade(bbox, w, h, out):
    """LiDAR HD surface model (elevation, native 0.5 m) -> hillshade x normalised height, grey."""
    path = wms("IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93", bbox, w, h, "image/x-bil;bits=32")
    z = np.fromfile(path, dtype="<f4").reshape(h, w)
    z = np.asarray(Image.fromarray(z, "F").resize((w * 3, h * 3), Image.BICUBIC), dtype=float)
    gy, gx = np.gradient(z, (bbox[2] - bbox[0]) / (w * 3))
    slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    lo, hi = np.percentile(z, 2), np.percentile(z, 98)
    v = np.clip(0.35 + 0.45 * np.clip(hs, 0, 1) + 0.3 * np.clip((z - lo) / max(hi - lo, 1), 0, 1), 0, 1)
    im = Image.fromarray((v * 255).astype(np.uint8)).convert("RGB").resize(out, Image.BICUBIC)
    return ImageEnhance.Contrast(im).enhance(1.15)


def b64(im, q=82):
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------ detections
def load(name, bb, pad=300):
    g = gpd.read_file(f"{DATA}/{name}").to_crs(2154)
    return g.cx[bb[0] - pad:bb[2] + pad, bb[1] - pad:bb[3] + pad]


RAW, FIN = load("arrays_13_2026.geojson", SEARCH), load("arrays_characteristics_13_2026.geojson", SEARCH)
RAW_P, FIN_P = load("arrays_13_2026.geojson", POST, 20), load("arrays_characteristics_13_2026.geojson", POST, 20)
RAW_P = RAW_P.assign(kept=RAW_P.geometry.apply(lambda g: FIN_P.intersects(g).any()))


def grid(x0, y0):
    out = []
    for r in range(NR):
        for c in range(NC):
            b = box(x0 + c * P, y0 + (NR - 1 - r) * P, x0 + (c + 1) * P, y0 + (NR - r) * P)
            out.append(dict(r=r, c=c, geom=b, n=int(RAW.intersects(b).sum()), nk=int(FIN.within(b).sum())))
    return out


cands = []
for x0 in range(SEARCH[0], SEARCH[2] - NC * P, 20):
    for y0 in range(SEARCH[1], SEARCH[3] - NR * P, 20):
        g = grid(x0, y0); npos = sum(p["n"] > 0 for p in g)
        if 3 <= npos <= 5:
            cands.append((sum(p["nk"] for p in g), x0, y0))
_, X0, Y0 = max(cands)
AREA = (X0, Y0, X0 + NC * P, Y0 + NR * P)
patches = grid(X0, Y0)
zp = max(patches, key=lambda p: p["nk"])            # the patch shown in steps 2 and 3
PATCH = zp["geom"].bounds
raw_z, fin_z = RAW.cx[PATCH[0] - 5:PATCH[2] + 5, PATCH[1] - 5:PATCH[3] + 5], FIN.cx[PATCH[0] - 5:PATCH[2] + 5, PATCH[1] - 5:PATCH[3] + 5]
print("grid", AREA, "positive", sum(p["n"] > 0 for p in patches), "/ 12; patch", zp["r"], zp["c"], "rows", zp["nk"],
      "; post: kept", int((RAW_P.kept & RAW_P.within(box(*POST))).sum()), "dropped", int((~RAW_P.kept & RAW_P.intersects(box(*POST))).sum()))

# ------------------------------------------------------------------ svg helpers
IW, IH = 210, 158


def mapper(bb, x, y, w, h):
    sx, sy = w / (bb[2] - bb[0]), h / (bb[3] - bb[1])
    return lambda X, Y: (x + (X - bb[0]) * sx, y + (bb[3] - Y) * sy)


def path_of(geom, f):
    out = []
    for g in getattr(geom, "geoms", [geom]):
        for ring in [g.exterior, *g.interiors]:
            out.append("M" + " L".join("%.1f,%.1f" % f(c[0], c[1]) for c in ring.coords) + " Z")
    return " ".join(out)


def picture(x, y, w, h, im, overlay, clip):
    return (f'<clipPath id="{clip}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3"/></clipPath>'
            f'<g clip-path="url(#{clip})"><image href="{b64(im)}" x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none"/>'
            f'{overlay}</g><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="none" stroke="{INK}" stroke-opacity=".15"/>')


def anim(t_on, t_off=0.97, T=6.0):
    """opacity 0 -> 1 at t_on (fraction of the period), back to 0 at t_off; loops."""
    return (f'<animate attributeName="opacity" dur="{T}s" repeatCount="indefinite" calcMode="discrete" '
            f'keyTimes="0;{t_on};{t_off};1" values="0;1;1;0"/>')


# ------------------------------------------------------------------ layout (A1)
W, TOP, BH = 1240, 140, 268
CX = [165, 455, 745, 1035]
PY = TOP + 20
NAMES = ["Classification", "Segmentation", "Characterization", "Post-processing"]
SUBS = ["InceptionV3", "DeepLabV3", "tilt, azimuth, kWp", "filters, carports"]

# 1. classification: phase 1 the grid (t = 0.2), phase 2 all patches classified at once (t = 0.5)
x1 = CX[0] - IW / 2
cw, ch = IW / NC, IH / NR
lines = "".join(f'<path d="M{x1 + c * cw:.1f},{PY} V{PY + IH}"/>' for c in range(1, NC))
lines += "".join(f'<path d="M{x1},{PY + r * ch:.1f} H{x1 + IW}"/>' for r in range(1, NR))
ov1 = f'<g stroke="#fff" stroke-width="1.5">{lines}{anim(0.2)}</g><g>'
for p in patches:
    x, y = x1 + p["c"] * cw, PY + p["r"] * ch
    col = GREEN if p["n"] else RED
    sw = 3 if p is zp else 2
    ov1 += (f'<rect x="{x + 2:.1f}" y="{y + 2:.1f}" width="{cw - 4:.1f}" height="{ch - 4:.1f}" fill="{col}" '
            f'fill-opacity="{.22 if p["n"] else .12}" stroke="{col}" stroke-width="{sw}"/>')
ov1 += anim(0.5) + "</g>"
pic1 = picture(x1, PY, IW, IH, ortho(AREA, 800, 600), ov1, "c1")

# 2. segmentation: one positive patch, PV mask
x2 = CX[1] - IH / 2
f2 = mapper(PATCH, x2, PY, IH, IH)
ov2 = "".join(f'<path d="{path_of(g, f2)}" fill="{ACC}" fill-opacity=".55" stroke="#fff" stroke-width="1.2"/>' for g in raw_z.geometry)
pic2 = picture(x2, PY, IH, IH, ortho(PATCH, 600, 600), ov2, "c2")

# 3. characterization: the same patch on the surface model, azimuth arrows
x3 = CX[2] - IH / 2
f3 = mapper(PATCH, x3, PY, IH, IH)
ov3 = ""
for _, r in fin_z.iterrows():
    ov3 += f'<path d="{path_of(r.geometry, f3)}" fill="{ACC}" fill-opacity=".35" stroke="{ACC}" stroke-width="1"/>'
    if np.isfinite(r.azimuth):
        c = r.geometry.centroid; a, b = f3(c.x, c.y)
        dx, dy = math.sin(math.radians(r.azimuth)), -math.cos(math.radians(r.azimuth))
        ov3 += f'<path d="M{a:.1f},{b:.1f} l{11 * dx:.1f},{11 * dy:.1f}" stroke="{INK}" stroke-width="1.5" marker-end="url(#ac)"/>'
pic3 = picture(x3, PY, IH, IH, dsm_shade(PATCH, 120, 120, (600, 600)), ov3, "c3")

# 4. post-processing: another place; rooftop rows kept, off-building detection dropped
x4 = CX[3] - IW / 2
f4 = mapper(POST, x4, PY, IW, IH)
base = ImageEnhance.Color(ortho(POST, 800, 600)).enhance(0.35)
ov4 = "".join(f'<path d="{path_of(g, f4)}" fill="#fff" fill-opacity=".30" stroke="none"/>' for g in buildings(POST).geometry)
ov4 += "".join(f'<path d="{path_of(g, f4)}" fill="{GREEN}" fill-opacity=".30" stroke="{GREEN}" stroke-width="2"/>' for g in FIN_P.geometry)
ov4 += "".join(f'<path d="{path_of(g, f4)}" fill="{RED}" fill-opacity=".25" stroke="{RED}" stroke-width="2"/>'
               for g in RAW_P[~RAW_P.kept].geometry)
pic4 = picture(x4, PY, IW, IH, base, ov4, "c4")

body = [f'<rect x="{c - 125}" y="{TOP}" width="250" height="{BH}" rx="6" fill="#fff" stroke="{INK}" stroke-width="1.3"/>' for c in CX]
body += [pic1, pic2, pic3, pic4]
for i, c in enumerate(CX):
    body.append(f'<text x="{c}" y="{PY + IH + 42}" font-size="22" class="b" text-anchor="middle"><tspan class="a">{i + 1} </tspan>{NAMES[i]}</text>')
    body.append(f'<text x="{c}" y="{PY + IH + 70}" font-size="17" class="m" text-anchor="middle">{SUBS[i]}</text>')
for a, b in ((290, 330), (580, 620), (870, 910)):
    body.append(f'<path d="M{a + 2},{TOP + BH / 2} H{b - 4}" stroke="{INK}" stroke-width="1.3" fill="none" marker-end="url(#ar)"/>')

src = (f'<g font-size="17" text-anchor="middle"><text x="130" y="52" class="m">BD ORTHO 20 cm</text>'
       f'<text x="400" y="52" class="m">Model weights</text><text x="745" y="52" class="m">Surface models</text>'
       f'<text x="1035" y="52" class="m">External sources</text></g><g fill="none" stroke="{LINE}" stroke-width="1.3">'
       f'<path d="M130,64 V{TOP - 4}" marker-end="url(#ar)"/><path d="M400,64 V96 M210,96 H455"/>'
       f'<path d="M210,96 V{TOP - 4}" marker-end="url(#ar)"/><path d="M455,96 V{TOP - 4}" marker-end="url(#ar)"/>'
       f'<path d="M745,64 V{TOP - 4}" marker-end="url(#ar)"/><path d="M1035,64 V{TOP - 4}" marker-end="url(#ar)"/></g>')
y0 = TOP + BH + 4
out = (f'<g fill="none" stroke="{LINE}" stroke-width="1.3"><path d="M455,{y0} V{y0 + 46}" marker-end="url(#ar)"/>'
       f'<path d="M1035,{y0} V{y0 + 46}" marker-end="url(#ar)"/></g>'
       f'<text x="455" y="{y0 + 76}" class="c" text-anchor="middle">arrays_{{tag}}.geojson</text>'
       f'<text x="1035" y="{y0 + 76}" class="c" text-anchor="middle">characteristics_{{tag}}.csv</text>'
       f'<text x="1035" y="{y0 + 100}" class="c" text-anchor="middle">arrays_characteristics_{{tag}}.geojson</text>')
H = y0 + 128
head = (f'<style>text{{font-family:"Helvetica Neue",Helvetica,Arial,sans-serif;fill:{INK}}}.m{{fill:{MUTED}}}.a{{fill:{ACC}}}'
        f'.c{{font-family:Menlo,"SF Mono",monospace;font-size:16px}}.b{{font-weight:600}}</style>'
        f'<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
        f'<path d="M0,1 L9,5 L0,9" fill="none" stroke="{INK}" stroke-width="1.6"/></marker>'
        f'<marker id="ac" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="4" markerHeight="4" orient="auto">'
        f'<path d="M0,0 L10,5 L0,10 Z" fill="{INK}"/></marker></defs>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{head}'
       f'<rect width="{W}" height="{H}" fill="#fff"/>{src}{"".join(body)}{out}'
       f'<text x="{W - 20}" y="{H - 12}" font-size="12" class="m" text-anchor="end">Images © IGN (BD ORTHO, LiDAR HD, BD TOPO)</text></svg>')
for out_path in (os.path.join(HERE, "pipeline.svg"), os.path.join(HERE, "..", "docs", "assets", "pipeline.svg")):
    open(out_path, "w").write(svg)
print("written", round(len(svg) / 1e3), "kB")
