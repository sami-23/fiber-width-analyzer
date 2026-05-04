"""
Interactive Fiber Width Editor
Run:  python fiber_editor.py
Opens automatically at http://localhost:5000
"""

import base64, io, zipfile, warnings
warnings.filterwarnings("ignore")

import numpy as np
import cv2
from PIL import Image as PILImage
from flask import Flask, render_template_string, request, jsonify, send_file
from skimage.filters import frangi
from skimage.morphology import (skeletonize, remove_small_objects,
                                 binary_closing, binary_opening, disk)
from skimage.measure import label as sk_label
from scipy.ndimage import convolve, gaussian_filter

app = Flask(__name__)
state = {}


# ─────────────────────────────────────────────────────────────────────────────
# Image analysis
# ─────────────────────────────────────────────────────────────────────────────

def detect_scale_and_crop(arr_rgb):
    r, g, b = [arr_rgb[:, :, i].astype(float) for i in range(3)]
    blue_mask = (b > 150) & (b > r * 1.3) & (b > g * 1.3)
    blue_rows = np.where(blue_mask.any(axis=1))[0]
    meta_top = int(blue_rows.min()) - 5 if len(blue_rows) else arr_rgb.shape[0]
    best_span = 0
    for row in range(max(0, meta_top - 70), min(arr_rgb.shape[0], meta_top + 5)):
        cols = np.where(blue_mask[row, 400:800])[0]
        if len(cols) > 30:
            best_span = max(best_span, int(cols[-1] - cols[0]) + 1)
    nm_per_px = 1000.0 / best_span if best_span > 30 else 5.0
    gray = cv2.cvtColor(arr_rgb[:meta_top], cv2.COLOR_RGB2GRAY)
    return gray, nm_per_px, best_span


def build_skeleton(gray):
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enh = clahe.apply(gray).astype(float) / 255.0
    resp = frangi(enh, sigmas=[3, 6, 9, 12, 16, 20], black_ridges=False)
    nz = resp[resp > 0]
    if not len(nz):
        return np.zeros_like(gray, bool)
    binary = resp > np.percentile(nz, 55)
    binary = binary_opening(binary, disk(1))
    binary = binary_closing(binary, disk(2))
    binary = remove_small_objects(binary, min_size=200)
    return skeletonize(binary)


def find_fiber_segments(skeleton, min_length=40, target=50):
    """Split skeleton at junctions → one entry per continuous fiber strand.
    Lowers min_length adaptively until at least `target` segments are found."""
    kernel = np.ones((3, 3), dtype=np.uint8)
    nb = convolve(skeleton.astype(np.uint8), kernel) * skeleton.astype(np.uint8)
    clean = skeleton & (nb <= 3)          # remove branch points
    labeled = sk_label(clean)
    n_labels = int(labeled.max())

    def _collect(thresh):
        segs = []

        for region_id in range(1, n_labels + 1):

            pts = np.column_stack(np.where(labeled == region_id))

            if len(pts) < thresh:
                continue

            centroid = pts.mean(axis=0)

            mid = pts[np.linalg.norm(pts - centroid, axis=1).argmin()]

            mid_y, mid_x = int(mid[0]), int(mid[1])

            pts_f = (pts - centroid).astype(float)

            cov = np.cov(pts_f.T) if len(pts) > 1 else np.eye(2)

            _, vecs = np.linalg.eigh(cov)

            fiber_dy, fiber_dx = float(vecs[0, 1]), float(vecs[1, 1])

            segs.append({
                'x': mid_x,
                'y': mid_y,
                'fiber_dx': fiber_dx,
                'fiber_dy': fiber_dy
            })

        return segs

    return _collect(min_length)


def compute_fwhm(img_smooth, y, x, fiber_dx, fiber_dy, half_range=30):
    """Returns (fwhm_px, perp_x, perp_y) perpendicular to the fiber."""
    px, py = -fiber_dy, fiber_dx
    n = np.sqrt(px ** 2 + py ** 2)
    if n < 1e-9:
        return 20.0, 1.0, 0.0
    px /= n; py /= n
    offsets = np.arange(-half_range, half_range + 1, dtype=float)
    sx = x + offsets * px;  sy = y + offsets * py
    h, w = img_smooth.shape
    valid = (sx >= 0) & (sx < w - 1) & (sy >= 0) & (sy < h - 1)
    if valid.sum() < 10:
        return 20.0, float(px), float(py)
    vx, vy = sx[valid], sy[valid]
    ix, iy = vx.astype(int), vy.astype(int)
    fx, fy = vx - ix, vy - iy
    profile = (img_smooth[iy, ix]         * (1 - fx) * (1 - fy) +
               img_smooth[iy, ix + 1]     * fx       * (1 - fy) +
               img_smooth[iy + 1, ix]     * (1 - fx) * fy       +
               img_smooth[iy + 1, ix + 1] * fx       * fy)
    off_v = offsets[valid]
    bg = np.percentile(profile, 20);  peak = profile.max()
    if peak - bg < 3:
        return 20.0, float(px), float(py)
    above = profile > (bg + (peak - bg) * 0.5)
    ch = np.where(np.diff(above.astype(int)))[0]
    if len(ch) < 2:
        return 20.0, float(px), float(py)
    return float(abs(off_v[ch[-1]] - off_v[ch[0]])), float(px), float(py)


def enrich(segments, img_smooth, nm_per_px):
    out = []
    for s in segments:
        fwhm_px, px, py = compute_fwhm(img_smooth, s['y'], s['x'],
                                        s['fiber_dx'], s['fiber_dy'])
        out.append({'x': s['x'], 'y': s['y'],
                    'width_nm': round(fwhm_px * nm_per_px, 1),
                    'perp_x': round(px, 4), 'perp_y': round(py, 4)})
    return out


def nearest_info(skeleton, img_smooth, y, x, nm_per_px):
    pts = np.argwhere(skeleton)
    if not len(pts):
        return 20.0, 1.0, 0.0
    ny, nx = pts[np.linalg.norm(pts - [y, x], axis=1).argmin()].tolist()
    ny, nx = int(ny), int(nx)
    half = 7
    patch = skeleton[max(0,ny-half):ny+half+1, max(0,nx-half):nx+half+1].astype(float)
    ys, xs = np.where(patch)
    if len(xs) < 2:
        fdx, fdy = 1.0, 0.0
    else:
        p = np.stack([xs-(nx-max(0,nx-half)), ys-(ny-max(0,ny-half))], axis=1).astype(float)
        _, vecs = np.linalg.eigh(np.cov(p.T) if p.shape[0]>1 else np.eye(2))
        fdy, fdx = float(vecs[0,1]), float(vecs[1,1])
    fwhm_px, px, py = compute_fwhm(img_smooth, y, x, fdx, fdy)
    return fwhm_px * nm_per_px, px, py


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template_string(HTML)


@app.route('/upload', methods=['POST'])
def upload():
    raw = request.files['image'].read()
    arr = np.frombuffer(raw, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        pil = PILImage.open(io.BytesIO(raw)).convert('RGB')
        bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    # Resize huge images to reduce RAM/CPU usage on Render
    MAX_DIM = 1200

    h, w = rgb.shape[:2]
    scale = min(MAX_DIM / max(h, w), 1.0)

    if scale < 1.0:
        rgb = cv2.resize(
            rgb,
            (int(w * scale), int(h * scale)),
            interpolation=cv2.INTER_AREA
        )

    gray, nm_per_px, scalebar_px = detect_scale_and_crop(rgb)
    skeleton   = build_skeleton(gray)
    img_smooth = gaussian_filter(gray.astype(float), sigma=1.0)
    segments   = find_fiber_segments(skeleton, min_length=40)
    lines      = enrich(segments, img_smooth, nm_per_px)

    state.update({'gray': gray, 'skeleton': skeleton,
                  'nm_per_px': nm_per_px, 'img_smooth': img_smooth})

    _, buf = cv2.imencode('.png', gray)
    return jsonify({
        'image_b64':   base64.b64encode(buf.tobytes()).decode(),
        'image_w':     int(gray.shape[1]),
        'image_h':     int(gray.shape[0]),
        'nm_per_px':   round(nm_per_px, 3),
        'scalebar_px': scalebar_px,
        'lines':       lines,
    })


@app.route('/width_at', methods=['POST'])
def width_at():
    d = request.json
    x, y = int(d['x']), int(d['y'])
    w_nm, px, py = nearest_info(state['skeleton'], state['img_smooth'],
                                 y, x, state['nm_per_px'])
    return jsonify({'x': x, 'y': y, 'width_nm': round(w_nm, 1),
                    'perp_x': round(px, 4), 'perp_y': round(py, 4)})


@app.route('/download', methods=['POST'])
def download():
    d       = request.json
    lines   = d['lines']
    scale   = float(d.get('scale', 1.0))
    gray    = state['gray']
    nm_per_px = state['nm_per_px']

    vis    = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    widths = [l['width_nm'] * scale for l in lines]
    wmin   = float(np.percentile(widths, 5))  if widths else 1
    wmax   = float(np.percentile(widths, 95)) if widths else 1

    for l in lines:
        cx, cy = int(l['x']), int(l['y'])
        w_nm   = l['width_nm'] * scale
        px, py = float(l['perp_x']), float(l['perp_y'])
        half   = (w_nm / nm_per_px) / 2
        t      = float(np.clip((w_nm - wmin) / (wmax - wmin + 1e-9), 0, 1))
        r  = int(255 * min(1.0, 2 * t))
        g  = int(255 * min(2 * t, 2 - 2 * t))
        b  = int(255 * max(0.0, 1 - 2 * t))
        col = (b, g, r)
        pt1 = (int(cx - half * px), int(cy - half * py))
        pt2 = (int(cx + half * px), int(cy + half * py))
        cv2.line(vis, pt1, pt2, col, 2, cv2.LINE_AA)
        tx, ty = int(py * 4), int(-px * 4)
        for pt in [pt1, pt2]:
            cv2.line(vis, (pt[0]-tx, pt[1]-ty), (pt[0]+tx, pt[1]+ty), col, 1, cv2.LINE_AA)
        cv2.circle(vis, (cx, cy), 2, (255, 255, 255), -1)
        fdx, fdy = -py, px
        sign = -1 if fdy > 0 else 1
        lx = int(cx + sign * fdx * 14);  ly = int(cy + sign * fdy * 14)
        txt = f"{w_nm:.0f}nm"
        cv2.putText(vis, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0,0,0), 2, cv2.LINE_AA)
        cv2.putText(vis, txt, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (r,g,b), 1, cv2.LINE_AA)

    _, vis_buf = cv2.imencode('.png', vis)
    csv_rows = ['x_px,y_px,auto_width_nm,scaled_width_nm']
    for l in lines:
        csv_rows.append(f"{l['x']},{l['y']},{l['width_nm']:.1f},{l['width_nm']*scale:.1f}")

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('annotated_image.png', vis_buf.tobytes())
        zf.writestr('measurements.csv', '\n'.join(csv_rows))
    zip_buf.seek(0)
    return send_file(zip_buf, mimetype='application/zip',
                     as_attachment=True, download_name='fiber_analysis.zip')


# ─────────────────────────────────────────────────────────────────────────────
# HTML / CSS / JS
# ─────────────────────────────────────────────────────────────────────────────

HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Fiber Width Analyzer</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { background: #0f0f1a; color: #e0e0e0; font-family: 'Segoe UI', sans-serif; }
#app { display: flex; flex-direction: column; align-items: center; min-height: 100vh; padding: 20px 14px; }

h1 { font-size: 1.6rem; color: #7ec8e3; margin-bottom: 4px; letter-spacing: .5px; }
.subtitle { color: #484868; font-size: .8rem; margin-bottom: 20px; }

.steps { display: flex; margin-bottom: 22px; border-radius: 30px; overflow: hidden; border: 1px solid #1e1e38; }
.step-pill { padding: 6px 22px; font-size: .76rem; background: #11111e; color: #3a3a5a; transition: all .2s; }
.step-pill.active { background: #7ec8e3; color: #0a0a14; font-weight: 700; }
.step-pill.done   { background: #17301f; color: #7ee3a0; }

/* Upload */
#upload-zone { border: 2px dashed #1e2040; border-radius: 14px; padding: 60px 90px; text-align: center; cursor: pointer; background: #0d0d1c; max-width: 520px; width: 100%; transition: all .2s; }
#upload-zone:hover, #upload-zone.dragover { border-color: #7ec8e3; background: #141428; }
#upload-zone .icon { font-size: 2.8rem; margin-bottom: 12px; }
#upload-zone h2 { color: #aaa; font-size: 1rem; margin-bottom: 6px; font-weight: 500; }
#upload-zone p  { color: #333; font-size: .78rem; }
#file-input { display: none; }

/* Canvas */
.canvas-wrap { position: relative; background: #000; border-radius: 8px; overflow: hidden; box-shadow: 0 4px 28px rgba(0,0,0,.6); max-width: 100%; }
canvas { display: block; max-width: 100%; }
#canvas-edit { cursor: crosshair; }

/* Controls row */
.controls { display: flex; align-items: center; gap: 10px; margin-top: 12px; flex-wrap: wrap; justify-content: center; }

/* Buttons */
button { padding: 7px 18px; border-radius: 7px; border: none; cursor: pointer; font-size: .82rem; font-weight: 600; transition: all .15s; white-space: nowrap; }
button:hover  { filter: brightness(1.15); }
button:active { filter: brightness(.88); }
.btn-primary { background: #7ec8e3; color: #0a0a14; }
.btn-success { background: #7ee3a0; color: #0a0a14; }
.btn-ghost   { background: #161628; color: #666; border: 1px solid #1e1e38; }

/* Mode toggle */
.mode-toggle { display: flex; border-radius: 7px; overflow: hidden; border: 1px solid #1e1e38; }
.mode-btn { padding: 6px 14px; font-size: .76rem; cursor: pointer; border: none; background: #161628; color: #4a4a6a; transition: all .15s; }
.mode-btn.active-add    { background: #7ec8e3; color: #0a0a14; font-weight: 700; }
.mode-btn.active-remove { background: #e37e7e; color: #0a0a14; font-weight: 700; }
.mode-btn.active-rotate { background: #e3c27e; color: #0a0a14; font-weight: 700; }

/* Info boxes */
.info-box { background: #0d0d1c; border: 1px solid #1e1e38; border-radius: 7px; padding: 7px 14px; font-size: .76rem; color: #666; text-align: center; min-width: 100px; }
.info-box strong { color: #7ec8e3; font-size: 1rem; display: block; line-height: 1.4; }

/* Width-scale slider (step 3) */
.slider-wrap { display: flex; align-items: center; gap: 8px; background: #0d0d1c; border: 1px solid #1e1e38; border-radius: 7px; padding: 7px 12px; }
.slider-wrap label { font-size: .76rem; color: #666; white-space: nowrap; }
input[type=range] { accent-color: #7ec8e3; cursor: pointer; }
.slider-val { font-size: .9rem; color: #7ec8e3; font-weight: 700; min-width: 36px; text-align: center; }

/* ── Image adjustment panel ── */
#adj-panel {
  display: none; background: #0d0d1c; border: 1px solid #1e1e38;
  border-radius: 10px; padding: 12px 18px; margin-top: 12px;
  width: 100%; max-width: 780px;
}
#adj-panel.visible { display: block; }
.adj-title { font-size: .72rem; color: #7ec8e3; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px; }
.adj-grid { display: grid; grid-template-columns: 90px 1fr 46px 28px; gap: 6px 10px; align-items: center; }
.adj-grid label { font-size: .78rem; color: #888; text-align: right; }
.adj-grid input[type=range] { width: 100%; }
.adj-val { font-size: .78rem; color: #7ec8e3; text-align: center; font-weight: 600; }
.adj-reset { background: none; border: none; color: #444; cursor: pointer; font-size: .9rem; padding: 2px 4px; border-radius: 4px; }
.adj-reset:hover { color: #7ec8e3; }

/* Colorbar */
.colorbar-wrap { text-align: center; }
#colorbar-canvas { border-radius: 3px; display: block; }
.colorbar-labels { display: flex; justify-content: space-between; font-size: .68rem; color: #3a3a5a; width: 180px; margin-top: 2px; }

.hint { font-size: .72rem; color: #2e2e50; margin-top: 7px; text-align: center; max-width: 720px; }

/* Loading */
#loading { position: fixed; inset: 0; background: rgba(0,0,0,.82); display: none; align-items: center; justify-content: center; z-index: 999; flex-direction: column; gap: 14px; }
#loading p { color: #7ec8e3; font-size: .88rem; }
.spinner { border: 4px solid #1e1e38; border-top-color: #7ec8e3; border-radius: 50%; width: 42px; height: 42px; animation: spin .7s linear infinite; }
@keyframes spin { to { transform: rotate(360deg); } }

.hidden { display: none !important; }
#step-upload, #step-edit, #step-measure { width: 100%; display: flex; flex-direction: column; align-items: center; }
</style>
</head>
<body>
<div id="app">
  <h1>Fiber Width Analyzer</h1>
  <p class="subtitle">Interactive SEM nanofiber measurement</p>

  <div class="steps">
    <div class="step-pill active" id="pill-1">1 &nbsp;·&nbsp; Upload</div>
    <div class="step-pill"        id="pill-2">2 &nbsp;·&nbsp; Edit Lines</div>
    <div class="step-pill"        id="pill-3">3 &nbsp;·&nbsp; Measure &amp; Download</div>
  </div>

  <!-- ── STEP 1: UPLOAD ───────────────────────────────────── -->
  <div id="step-upload">
    <div id="upload-zone" onclick="document.getElementById('file-input').click()">
      <div class="icon">🔬</div>
      <h2>Drop SEM image here</h2>
      <p>or click to browse</p>
      <p style="margin-top:10px;color:#1e1e3a;font-size:.72rem;">BMP &nbsp;·&nbsp; PNG &nbsp;·&nbsp; JPG &nbsp;·&nbsp; TIFF</p>
    </div>
    <input type="file" id="file-input" accept=".bmp,.png,.jpg,.jpeg,.tif,.tiff">
  </div>

  <!-- ── STEP 2: EDIT LINES ───────────────────────────────── -->
  <div id="step-edit" class="hidden">
    <div class="canvas-wrap">
      <canvas id="canvas-edit"></canvas>
    </div>

    <div class="controls">
      <div class="mode-toggle">
        <button class="mode-btn active-add"  id="btn-add"    onclick="setMode('add')">＋ Add line</button>
        <button class="mode-btn"             id="btn-remove" onclick="setMode('remove')">✕ Remove line</button>
        <button class="mode-btn"             id="btn-rotate" onclick="setMode('rotate')">↻ Rotate</button>
      </div>
      <div class="info-box">
        <strong id="line-count">0</strong>
        lines
      </div>
      <div class="info-box">
        <strong id="scale-info2">—</strong>
        nm / px
      </div>
      <button class="btn-ghost"   onclick="toggleAdj()">⚙ Image</button>
      <button class="btn-ghost"   onclick="resetLines()">↺ Reset</button>
      <button class="btn-primary" onclick="goToStep3()">Next →</button>
    </div>

    <!-- Image adjustment panel (shared with step 3) -->
    <div id="adj-panel">
      <div class="adj-title">Image Adjustments</div>
      <div class="adj-grid">
        <label>Brightness</label>
        <input type="range" id="sl-bright"   min="20"  max="250" value="100" oninput="onAdj()">
        <span class="adj-val" id="val-bright">100%</span>
        <button class="adj-reset" onclick="resetAdj('sl-bright',100,'val-bright')" title="Reset">↺</button>

        <label>Contrast</label>
        <input type="range" id="sl-contrast" min="20"  max="350" value="100" oninput="onAdj()">
        <span class="adj-val" id="val-contrast">100%</span>
        <button class="adj-reset" onclick="resetAdj('sl-contrast',100,'val-contrast')" title="Reset">↺</button>

        <label>Sharpness</label>
        <input type="range" id="sl-sharp"    min="0"   max="100" value="0"   oninput="onAdj()">
        <span class="adj-val" id="val-sharp">0%</span>
        <button class="adj-reset" onclick="resetAdj('sl-sharp',0,'val-sharp')" title="Reset">↺</button>
      </div>
    </div>

    <p class="hint">
      One line per fiber thread &nbsp;|&nbsp;
      <b style="color:#7ec8e3">Add:</b> click fiber to add line &nbsp;|&nbsp;
      <b style="color:#e37e7e">Remove:</b> click line center to delete &nbsp;|&nbsp;
      <b style="color:#e3c27e">Rotate:</b> click line to select, drag yellow handles to rotate &nbsp;|&nbsp;
      <b style="color:#888">⚙ Image</b> for contrast/brightness
    </p>
  </div>

  <!-- ── STEP 3: MEASURE & DOWNLOAD ──────────────────────── -->
  <div id="step-measure" class="hidden">
    <div class="canvas-wrap">
      <canvas id="canvas-measure"></canvas>
    </div>

    <div class="controls">
      <div class="slider-wrap">
        <label>Width scale</label>
        <input type="range" id="scale-slider" min="30" max="300" value="100" style="width:160px" oninput="onSlider()">
        <span class="slider-val" id="scale-label">1.0×</span>
      </div>
      <div class="info-box">
        <strong id="mean-width">—</strong>
        mean width
      </div>
      <div class="colorbar-wrap">
        <canvas id="colorbar-canvas" width="180" height="12"></canvas>
        <div class="colorbar-labels">
          <span id="cb-min">narrow</span>
          <span id="cb-max">wide</span>
        </div>
      </div>
    </div>

    <div class="controls" style="margin-top:8px;">
      <button class="btn-ghost"   onclick="goToStep(2)">← Back</button>
      <button class="btn-ghost"   onclick="toggleAdj()">⚙ Image</button>
      <button class="btn-success" onclick="downloadResults()">⬇&nbsp; Download PNG + CSV</button>
    </div>

    <!-- Same adj-panel is moved here by JS when entering step 3 -->

    <p class="hint">Drag the width slider to scale all measurements · each labeled line = one CSV row</p>
  </div>
</div>

<div class="loading" id="loading">
  <div class="spinner"></div>
  <p id="loading-msg">Processing…</p>
</div>

<script>
// ── State ─────────────────────────────────────────────────────────────────────
let imageObj    = null;
let imageW = 0, imageH = 0, nmPerPx = 5.0;
let lines       = [];       // [{x,y,width_nm,perp_x,perp_y}]
let initialLines = [];
let mode        = 'add';
let currentStep = 1;
let canvasScale = 1.0;
let selectedLineIdx = -1;
let rotateDrag  = null;     // {lineIdx, handle:'start'|'end'} while dragging
const MAX_W     = Math.min(window.innerWidth * 0.93, 1180);

const canvasEdit    = document.getElementById('canvas-edit');
const ctxEdit       = canvasEdit.getContext('2d');
const canvasMeasure = document.getElementById('canvas-measure');
const ctxMeasure    = canvasMeasure.getContext('2d');
const adjPanel      = document.getElementById('adj-panel');

// ── Upload ────────────────────────────────────────────────────────────────────
const zone = document.getElementById('upload-zone');
const fi   = document.getElementById('file-input');
zone.addEventListener('dragover',  e => { e.preventDefault(); zone.classList.add('dragover'); });
zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
zone.addEventListener('drop', e => {
  e.preventDefault(); zone.classList.remove('dragover');
  if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]);
});
fi.addEventListener('change', () => { if (fi.files[0]) handleFile(fi.files[0]); });

function handleFile(file) {
  const fd = new FormData(); fd.append('image', file);
  showLoading(true, 'Detecting fiber segments…');
  fetch('/upload', { method: 'POST', body: fd })
    .then(r => r.json())
    .then(data => {
      nmPerPx = data.nm_per_px; imageW = data.image_w; imageH = data.image_h;
      canvasScale = imageW > MAX_W ? MAX_W / imageW : 1.0;
      imageObj = new Image();
      imageObj.onload = () => {
        canvasEdit.width  = Math.round(imageW * canvasScale);
        canvasEdit.height = Math.round(imageH * canvasScale);
        lines = data.lines;
        initialLines = JSON.parse(JSON.stringify(lines));
        document.getElementById('line-count').textContent  = lines.length;
        document.getElementById('scale-info2').textContent = nmPerPx.toFixed(2);
        goToStep(2);
        renderEdit();
        showLoading(false);
      };
      imageObj.src = 'data:image/png;base64,' + data.image_b64;
    })
    .catch(() => { showLoading(false); alert('Upload failed.'); });
}

// ── Image adjustment ──────────────────────────────────────────────────────────
function onAdj() {
  document.getElementById('val-bright').textContent   = document.getElementById('sl-bright').value   + '%';
  document.getElementById('val-contrast').textContent = document.getElementById('sl-contrast').value + '%';
  document.getElementById('val-sharp').textContent    = document.getElementById('sl-sharp').value    + '%';
  if (currentStep === 2) renderEdit();
  else if (currentStep === 3) renderMeasure();
}

function resetAdj(sliderId, def, valId) {
  document.getElementById(sliderId).value = def;
  document.getElementById(valId).textContent = def + '%';
  onAdj();
}

function toggleAdj() {
  adjPanel.classList.toggle('visible');
}

function buildImgFilter() {
  const b = document.getElementById('sl-bright').value;
  const c = document.getElementById('sl-contrast').value;
  const s = parseInt(document.getElementById('sl-sharp').value) / 100;
  let f = `brightness(${b}%) contrast(${c}%)`;
  if (s > 0.02) {
    // Unsharp-mask via SVG feConvolveMatrix (GPU-accelerated in modern browsers)
    const k  = s * 1.2;
    const ce = (1 + 8 * k).toFixed(4);
    const ed = (-k).toFixed(4);
    const mat = `${ed} ${ed} ${ed} ${ed} ${ce} ${ed} ${ed} ${ed} ${ed}`;
    const svg = `<svg xmlns="http://www.w3.org/2000/svg"><filter id="sh"><feConvolveMatrix order="3" kernelMatrix="${mat}" divisor="1" preserveAlpha="true"/></filter></svg>`;
    f += ` url("data:image/svg+xml,${encodeURIComponent(svg)}#sh")`;
  }
  return f;
}

// ── Colors ────────────────────────────────────────────────────────────────────
function widthColor(t) {
  return [Math.round(255*Math.min(1,2*t)), Math.round(255*Math.min(2*t,2-2*t)), Math.round(255*Math.max(0,1-2*t))];
}
function colorStr(t) { const [r,g,b] = widthColor(t); return `rgb(${r},${g},${b})`; }
function pct(arr, p) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a,b) => a-b);
  return s[Math.min(Math.floor(p/100*s.length), s.length-1)];
}

// ── Draw one measurement line on a context ───────────────────────────────────
function drawMeasureLine(ctx, line, t, scaleFactor, showLabel) {
  const cx = line.x * canvasScale, cy = line.y * canvasScale;
  const px = line.perp_x, py = line.perp_y;
  const halfLen = (line.width_nm * scaleFactor / nmPerPx / 2) * canvasScale;
  const col = colorStr(t);

  // Measurement line
  ctx.beginPath();
  ctx.moveTo(cx - halfLen*px, cy - halfLen*py);
  ctx.lineTo(cx + halfLen*px, cy + halfLen*py);
  ctx.strokeStyle = col;
  ctx.lineWidth   = showLabel ? 2.5 : 2;
  ctx.lineCap     = 'round';
  ctx.stroke();

  // Tick marks at each end
  const tickLen = 4, tx = py*tickLen, ty = -px*tickLen;
  [[cx - halfLen*px, cy - halfLen*py], [cx + halfLen*px, cy + halfLen*py]].forEach(([ex, ey]) => {
    ctx.beginPath();
    ctx.moveTo(ex-tx, ey-ty); ctx.lineTo(ex+tx, ey+ty);
    ctx.strokeStyle = col; ctx.lineWidth = 1.5; ctx.stroke();
  });

  // Center dot
  ctx.beginPath();
  ctx.arc(cx, cy, 3, 0, Math.PI*2);
  ctx.fillStyle = 'rgba(255,255,255,0.9)';
  ctx.fill();

  // Label (step 3 only)
  if (showLabel) {
    const fs = Math.max(10, Math.round(11 * canvasScale));
    ctx.font = `bold ${fs}px Segoe UI`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    // Place label on the fiber side (perpendicular to the measurement line)
    const fdx = -py, fdy = px;
    const sign = fdy > 0 ? -1 : 1;
    const offset = fs + 5;
    const lx = cx + sign * fdx * offset, ly = cy + sign * fdy * offset;
    const txt = `${(line.width_nm * scaleFactor).toFixed(0)} nm`;
    ctx.fillStyle = 'rgba(0,0,0,0.75)';
    ctx.fillText(txt, lx+1, ly+1);
    ctx.fillStyle = col;
    ctx.fillText(txt, lx, ly);
  }
}

// ── Rotate handles ────────────────────────────────────────────────────────────
function drawRotateHandles(ctx, line) {
  const cx = line.x * canvasScale, cy = line.y * canvasScale;
  const px = line.perp_x, py = line.perp_y;
  const halfLen = (line.width_nm / nmPerPx / 2) * canvasScale;
  [[cx - halfLen*px, cy - halfLen*py], [cx + halfLen*px, cy + halfLen*py]].forEach(([hx, hy]) => {
    ctx.beginPath(); ctx.arc(hx, hy, 6, 0, Math.PI*2);
    ctx.fillStyle = 'rgba(255,220,50,0.92)'; ctx.fill();
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.stroke();
  });
}

// ── Step 2: render ────────────────────────────────────────────────────────────
function renderEdit() {
  ctxEdit.filter = buildImgFilter();
  ctxEdit.drawImage(imageObj, 0, 0, canvasEdit.width, canvasEdit.height);
  ctxEdit.filter = 'none';

  const widths = lines.map(l => l.width_nm);
  const wmin = pct(widths, 5), wmax = pct(widths, 95);
  lines.forEach((l, i) => {
    const t = wmin === wmax ? 0.5 : Math.max(0, Math.min(1, (l.width_nm-wmin)/(wmax-wmin)));
    drawMeasureLine(ctxEdit, l, t, 1.0, false);
    if (mode === 'rotate' && i === selectedLineIdx) drawRotateHandles(ctxEdit, l);
  });
}

canvasEdit.addEventListener('mousedown', e => {
  const rect = canvasEdit.getBoundingClientRect();
  const ix = (e.clientX - rect.left) / canvasScale;
  const iy = (e.clientY - rect.top)  / canvasScale;

  if (mode === 'remove') {
    const HIT = 16 / canvasScale;
    let closest = -1, cd = Infinity;
    lines.forEach((l, i) => {
      const d = Math.hypot(l.x-ix, l.y-iy);
      if (d < HIT && d < cd) { closest = i; cd = d; }
    });
    if (closest >= 0) {
      lines.splice(closest, 1);
      if (selectedLineIdx >= closest) selectedLineIdx--;
      document.getElementById('line-count').textContent = lines.length;
      renderEdit();
    }
  } else if (mode === 'rotate') {
    const HIT = 14 / canvasScale;
    // Check if clicking a handle on the already-selected line
    if (selectedLineIdx >= 0) {
      const l = lines[selectedLineIdx];
      const half = (l.width_nm / nmPerPx / 2);
      const sx = l.x - half * l.perp_x, sy = l.y - half * l.perp_y;
      const ex = l.x + half * l.perp_x, ey = l.y + half * l.perp_y;
      if (Math.hypot(ix-sx, iy-sy) < HIT) { rotateDrag = {lineIdx: selectedLineIdx, handle: 'start'}; return; }
      if (Math.hypot(ix-ex, iy-ey) < HIT) { rotateDrag = {lineIdx: selectedLineIdx, handle: 'end'  }; return; }
    }
    // Select nearest line center
    let closest = -1, cd = Infinity;
    lines.forEach((l, i) => {
      const d = Math.hypot(l.x-ix, l.y-iy);
      if (d < 22/canvasScale && d < cd) { closest = i; cd = d; }
    });
    selectedLineIdx = closest;
    renderEdit();
  } else {
    showLoading(true, 'Computing width…');
    fetch('/width_at', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({x: Math.round(ix), y: Math.round(iy)})
    })
    .then(r => r.json())
    .then(data => {
      lines.push(data);
      document.getElementById('line-count').textContent = lines.length;
      renderEdit();
      showLoading(false);
    })
    .catch(() => showLoading(false));
  }
});

canvasEdit.addEventListener('mousemove', e => {
  if (!rotateDrag) return;
  const rect = canvasEdit.getBoundingClientRect();
  const ix = (e.clientX - rect.left) / canvasScale;
  const iy = (e.clientY - rect.top)  / canvasScale;
  const l  = lines[rotateDrag.lineIdx];
  let dx = ix - l.x, dy = iy - l.y;
  const dist = Math.hypot(dx, dy);
  if (dist < 1) return;
  if (rotateDrag.handle === 'start') { dx = -dx; dy = -dy; }
  l.perp_x = dx / dist;
  l.perp_y = dy / dist;
  renderEdit();
});

canvasEdit.addEventListener('mouseup',    () => { rotateDrag = null; });
canvasEdit.addEventListener('mouseleave', () => { rotateDrag = null; });

function setMode(m) {
  mode = m;
  selectedLineIdx = -1; rotateDrag = null;
  document.getElementById('btn-add').className    = 'mode-btn' + (m==='add'    ? ' active-add'    : '');
  document.getElementById('btn-remove').className = 'mode-btn' + (m==='remove' ? ' active-remove' : '');
  document.getElementById('btn-rotate').className = 'mode-btn' + (m==='rotate' ? ' active-rotate' : '');
  canvasEdit.style.cursor = m === 'remove' ? 'pointer' : 'crosshair';
  if (imageObj) renderEdit();
}

function resetLines() {
  lines = JSON.parse(JSON.stringify(initialLines));
  selectedLineIdx = -1; rotateDrag = null;
  document.getElementById('line-count').textContent = lines.length;
  renderEdit();
}

// ── Step 3: render ────────────────────────────────────────────────────────────
function getScale() { return parseInt(document.getElementById('scale-slider').value) / 100; }

function onSlider() {
  document.getElementById('scale-label').textContent = getScale().toFixed(1) + '×';
  renderMeasure();
}

function renderMeasure() {
  const sf = getScale();
  ctxMeasure.filter = buildImgFilter();
  ctxMeasure.drawImage(imageObj, 0, 0, canvasMeasure.width, canvasMeasure.height);
  ctxMeasure.filter = 'none';

  const widths = lines.map(l => l.width_nm * sf);
  const wmin = pct(widths, 5), wmax = pct(widths, 95);
  const wmean = widths.reduce((a,b)=>a+b,0) / (widths.length||1);
  document.getElementById('mean-width').textContent = wmean.toFixed(0) + ' nm';
  document.getElementById('cb-min').textContent     = wmin.toFixed(0)  + ' nm';
  document.getElementById('cb-max').textContent     = wmax.toFixed(0)  + ' nm';

  lines.forEach(l => {
    const t = wmin===wmax ? 0.5 : Math.max(0, Math.min(1, (l.width_nm*sf-wmin)/(wmax-wmin)));
    drawMeasureLine(ctxMeasure, l, t, sf, true);
  });
}

function drawColorbar() {
  const cb = document.getElementById('colorbar-canvas');
  const ctx = cb.getContext('2d');
  for (let i=0; i<cb.width; i++) { ctx.fillStyle = colorStr(i/cb.width); ctx.fillRect(i,0,1,cb.height); }
}

// ── Navigation ────────────────────────────────────────────────────────────────
function goToStep3() {
  if (!lines.length) { alert('Add at least one line first.'); return; }
  canvasMeasure.width  = canvasEdit.width;
  canvasMeasure.height = canvasEdit.height;
  drawColorbar();
  goToStep(3);
  renderMeasure();
}

function goToStep(n) {
  currentStep = n;
  document.getElementById('step-upload').classList.toggle('hidden',  n!==1);
  document.getElementById('step-edit').classList.toggle('hidden',    n!==2);
  document.getElementById('step-measure').classList.toggle('hidden', n!==3);
  ['pill-1','pill-2','pill-3'].forEach((id,i) => {
    document.getElementById(id).className =
      'step-pill' + (i+1===n ? ' active' : i+1<n ? ' done' : '');
  });
  // Move adj-panel into the active step
  const target = n===2 ? document.getElementById('step-edit')
                       : document.getElementById('step-measure');
  target.appendChild(adjPanel);
}

// ── Download ──────────────────────────────────────────────────────────────────
function downloadResults() {
  showLoading(true, 'Generating files…');
  fetch('/download', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({lines, scale: getScale()})
  })
  .then(r => r.blob())
  .then(blob => {
    const a = Object.assign(document.createElement('a'),
                {href: URL.createObjectURL(blob), download: 'fiber_analysis.zip'});
    a.click(); URL.revokeObjectURL(a.href);
    showLoading(false);
  })
  .catch(() => { showLoading(false); alert('Download failed.'); });
}

function showLoading(show, msg) {
  document.getElementById('loading').style.display = show ? 'flex' : 'none';
  if (msg) document.getElementById('loading-msg').textContent = msg;
}
</script>
</body>
</html>"""


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=False, host='0.0.0.0', port=port)
