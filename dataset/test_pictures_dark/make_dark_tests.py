"""Phone-screen test pictures for YoloPAPI: 4 bright, realistic lamps on a near-black screen, no spill.
Shown full screen on a phone (landscape) in a dark room and filmed by the Mac camera.
Lamp = flat bright disc (lens of an RGB LED behind black paper) with a slightly hotter centre and a
thin glow that fades within ~0.6 radius. White = slightly warm white (all three dies on);
red = red die only (G, B nearly 0), with a little less light than the white.
Writes dark_01_<state>_<pattern>.png + truth.csv + contact sheet."""
import csv, cv2, numpy as np

W, H = 2400, 1080                 # 20:9 phone screen, landscape
R, SPACING = 62, 360              # lamp radius and centre spacing (px)
SEED = 20261126
WHITE = np.array([1.00, 0.97, 0.90])      # RGB, slightly warm
RED = np.array([1.00, 0.05, 0.03])        # red die
SETS = [("too_high", "WWWW"), ("slightly_high", "WWWR"), ("on_slope", "WWRR"),
        ("slightly_low", "WRRR"), ("too_low", "RRRR"),
        ("on_slope_reversed", "RRWW"), ("slightly_high_reversed", "RWWW")]


def lamp_field(cx, cy, yy, xx):
    d = np.hypot(xx - cx, yy - cy)
    disc = np.clip(R - d + 0.5, 0, 1)                             # anti-aliased flat lens
    hot = 0.25 * np.exp(-(d / (0.45 * R)) ** 2)                   # slightly hotter centre
    glow = 0.35 * np.exp(-np.clip(d - R, 0, None) / (0.22 * R)) * (d > R - 0.5)   # thin glow, no spill
    return disc * (0.85 + hot), glow


def render(pattern, rng):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lin = np.full((H, W, 3), 0.0025, np.float32)                  # near-black screen (~2 grey levels)
    x0 = W / 2 - 1.5 * SPACING + rng.uniform(-15, 15)
    cy = H / 2 + rng.uniform(-10, 10)
    centres = []
    for k, c in enumerate(pattern):
        cx = x0 + k * SPACING
        core, glow = lamp_field(cx, cy, yy, xx)
        col, gain = (WHITE, 1.0) if c == "W" else (RED, 0.9)
        gain *= rng.uniform(0.95, 1.05)
        lin += ((core + glow) * gain)[..., None] * col
        centres.append((cx, cy))
    lin = np.clip(lin, 0, 1)
    srgb = np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
    img = np.round(srgb[..., ::-1] * 255).astype(np.uint8)       # BGR for OpenCV
    return img, centres


rng = np.random.default_rng(SEED)
rows, thumbs = [], []
for i, (state, pat) in enumerate(SETS, 1):
    img, cs = render(pat, rng)
    name = f"dark_{i:02d}_{state}_{pat}.png"
    cv2.imwrite(name, img)
    xs = [c[0] for c in cs]; y = cs[0][1]
    box = (min(xs) - 2 * R, y - 1.85 * R, max(xs) + 2 * R, y + 1.85 * R)   # label style: ~1 diameter sideways
    rows.append(dict(file=name, pattern=pat, white_lights=pat.count("W"), state=state,
                     x1=round(box[0]), y1=round(box[1]), x2=round(box[2]), y2=round(box[3]),
                     **{f"cx{k+1}": round(c[0], 1) for k, c in enumerate(cs)}, cy=round(y, 1), radius=R))
    thumbs.append((name, img))
with open("truth.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
TW = 600
sheet = np.full((len(thumbs) * (TW * H // W + 40) + 10, TW + 20, 3), 40, np.uint8)
y = 10
for name, img in thumbs:
    t = cv2.resize(img, (TW, TW * H // W), interpolation=cv2.INTER_AREA)
    sheet[y:y + t.shape[0], 10:10 + TW] = t
    cv2.putText(sheet, name, (12, y + t.shape[0] + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    y += t.shape[0] + 40
cv2.imwrite("contact_sheet.png", sheet)
print("\n".join(r["file"] for r in rows))
