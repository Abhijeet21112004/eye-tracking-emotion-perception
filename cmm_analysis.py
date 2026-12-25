"""
CMM 3XX project - eye movements during emotion perception (Happy / Angry / Neutral).

Pipeline
  1. Load the gaze CSVs (E1 Happy, E2 Angry, E3 Neutral) and epoch every trial from
     stimulus onset to offset (1000 ms = first 120 samples at 120 Hz).
  2. Block-wise drift correction using the central fixation square as a required
     fixation location (Hornof & Halverson, 2002).
  3. Fixations: I-VT fixation filter (Salvucci & Goldberg, 2000; Olsen, 2012).
  4. Saccades: Engbert & Kliegl (2003) adaptive velocity-threshold algorithm.
  5. Faces: Haar cascade face detection -> crop -> MediaPipe Face Mesh landmarks
     -> eyes / nose / mouth areas of interest (limited-radius Voronoi AOIs,
     Hessels et al., 2016).
  6. Map gaze samples, fixations and saccade landing points into the cropped-face
     coordinate system and label the facial region each one falls in.
  7. Counts, percentages, plots, statistics and the trial-wise CSV export.
  8. Additional analysis: does gaze shift from the central start position towards the
     eyes (or mouth) differently for happy, angry and neutral faces?

Run from this folder:  python cmm_analysis.py
Expected layout:
  data/E1.csv, data/E2.csv, data/E3.csv
  images/...            face images (any sub-folders; matched by file name, case-insensitive)
  outputs/              created automatically
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- config
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
IMAGE_DIR = ROOT / "images"
OUT_DIR = ROOT / "outputs"
SET_NAME = "Set_X"  # replace with the assigned dataset folder name, e.g. "Set_7"

BLOCKS = {"E1": "Happy", "E2": "Angry", "E3": "Neutral"}
REGIONS = ["Eyes", "Nose", "Mouth"]
ALL_LABELS = REGIONS + ["Other face", "Off face"]

# Recording and display
FS = 120.0                       # eye-tracker sampling rate (Hz) -> 8.33 ms per sample
EPOCH_MS = 1000                  # stimulus duration
EPOCH_N = int(round(FS * EPOCH_MS / 1000))   # 120 samples
MIN_SAMPLES = EPOCH_N // 2       # trials with < 50 % of the epoch are excluded
SCREEN_W_PX, SCREEN_H_PX = 1920, 1080
SCREEN_DIAG_IN = 24.0
VIEW_DIST_CM = 60.0              # not reported in the handout -> typical desktop distance assumed
PX_CM = SCREEN_DIAG_IN * 2.54 * 16 / np.hypot(16, 9) / SCREEN_W_PX

# Offline drift correction: the central fixation square shown for 1000 ms before every face
# is a required fixation location (Hornof & Halverson, 2002).
DRIFT_CORRECTION = True
FIXATION_SQUARE_PX = (SCREEN_W_PX / 2, SCREEN_H_PX / 2)
ONSET_WINDOW_SAMPLES = 6         # first 50 ms after face onset: too early for a saccade off the square
# Fixations already in progress at face onset began on the fixation square (and their position is
# anchored by the drift correction), so they are left out of the region analysis.
EXCLUDE_ONSET_FIXATIONS = True

# I-VT fixation filter (Olsen, 2012 defaults)
NOISE_MEDIAN_SAMPLES = 3         # moving-median noise reduction before velocity calculation
IVT_VELOCITY = 30.0              # deg/s
MERGE_MAX_GAP_MS = 75.0
MERGE_MAX_ANGLE = 0.5            # deg
MIN_FIXATION_MS = 60.0

# Engbert & Kliegl (2003) saccade detection
EK_LAMBDA = 6.0                  # threshold = lambda x median-based SD of velocity
EK_MIN_SAMPLES = 2               # >= 16.7 ms at 120 Hz
SACCADE_MIN_AMPLITUDE = 0.5      # deg; below tracker accuracy otherwise
MAX_PHYSIOLOGICAL_VELOCITY = 1000.0   # deg/s; faster sample-to-sample jumps are artefacts

# Face processing
CROP_MARGIN = 0.30               # enlarge the Haar face box by 30 % on every side
AOI_RADIUS_IOD = 0.6             # AOI radius as a fraction of the inter-ocular distance


# ----------------------------------------------------------------------------- units
def height_to_px(xy):
    """Dataset units -> screen pixels (origin top-left, y down).

    Every coordinate in the CSVs is an integer number of pixels divided by 1080 and
    measured from the screen centre (x spans +-0.889, y spans +-0.5), i.e. PsychoPy
    'height' units with y pointing up.
    """
    return np.column_stack([SCREEN_W_PX / 2 + xy[:, 0] * SCREEN_H_PX,
                            SCREEN_H_PX / 2 - xy[:, 1] * SCREEN_H_PX])


def px_to_deg(px):
    """Screen pixels -> degrees of visual angle from the screen centre."""
    off_cm = (px - [SCREEN_W_PX / 2, SCREEN_H_PX / 2]) * PX_CM
    return np.degrees(np.arctan(off_cm / VIEW_DIST_CM))


def runs(mask):
    """(start, end) index pairs (inclusive) of consecutive True values."""
    edges = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1))


# ----------------------------------------------------------------------------- data
# E2 logs 03F_AN_Oh.png, but the Angry folder only holds 03F_AN_O.png (the one folder image
# the data otherwise never uses), so the two names refer to the same stimulus.
IMAGE_ALIASES = {"03f_an_oh": "03f_an_o"}


def image_key(image_name):
    """Dataset image name -> lower-case file stem used to find the image file."""
    stem = Path(image_name).stem.lower()
    return IMAGE_ALIASES.get(stem, stem)


def mouth_state(image_name):
    """NimStim suffix: _O / _Oh = open mouth, _C = closed mouth."""
    return "Open" if Path(image_name).stem.split("_")[-1].upper().startswith("O") else "Closed"


def load_trials():
    trials = []
    for block, emotion in BLOCKS.items():
        with open(DATA_DIR / f"{block}.csv", newline="", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            next(reader)
            for row_no, row in enumerate(reader, start=1):
                raw = np.array([[float(v) for v in cell.split(",")] for cell in row[2:] if cell.strip()])
                xy = raw[:EPOCH_N]                       # epoch: stimulus onset -> offset
                trials.append(dict(
                    trial_id=f"{block}_{row_no:03d}", block=block, emotion=emotion,
                    participant=row[0], image=row[1], image_key=image_key(row[1]),
                    mouth=mouth_state(row[1]), n_raw=len(raw), n_samples=len(xy),
                    valid=len(xy) >= MIN_SAMPLES, xy_raw=xy, xy=xy, px=height_to_px(xy),
                    deg=px_to_deg(height_to_px(xy))))
    return trials


def drift_correct(trials):
    """Block-wise drift correction.

    Calibration was evidently redone per block: each participant x block has its own stable gaze
    offset. At face onset the participant is still on the central square, so the median onset gaze
    over a block's trials estimates that block's offset, which is then subtracted from every sample.
    The estimate precedes any processing of the face, so it cannot absorb emotion effects.
    """
    onset = {}
    for t in trials:
        if t["valid"]:
            onset.setdefault((t["participant"], t["block"]), []).append(
                np.median(t["px"][:ONSET_WINDOW_SAMPLES], axis=0))
    offsets = {k: np.median(v, axis=0) - FIXATION_SQUARE_PX for k, v in onset.items()}
    for t in trials:
        off = offsets.get((t["participant"], t["block"]), np.zeros(2)) if DRIFT_CORRECTION else np.zeros(2)
        t["drift_px"] = off
        t["px"] = height_to_px(t["xy_raw"]) - off
        t["xy"] = t["xy_raw"] - [off[0] / SCREEN_H_PX, -off[1] / SCREEN_H_PX]
        t["deg"] = px_to_deg(t["px"])
    rows = []
    for (participant, block), off in sorted(offsets.items()):
        deg = px_to_deg(np.array([FIXATION_SQUARE_PX]) + off)[0]
        rows.append(dict(participant=participant, block=block, emotion=BLOCKS[block],
                         n_trials=len(onset[(participant, block)]), dx_px=off[0], dy_px=off[1],
                         offset_deg=np.hypot(*deg)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- events
def ivt_fixations(deg):
    """I-VT fixation filter: denoise, classify, merge adjacent fixations, discard short ones."""
    from scipy.ndimage import median_filter

    deg = median_filter(deg, size=(NOISE_MEDIAN_SAMPLES, 1), mode="nearest")
    vel = np.zeros(len(deg))
    vel[1:-1] = np.hypot(*(deg[2:] - deg[:-2]).T) * FS / 2   # 3-sample (~17 ms) window
    vel[0], vel[-1] = vel[1], vel[-2]
    fixations = []
    for s, e in runs(vel < IVT_VELOCITY):
        if fixations:
            ps, pe = fixations[-1]
            gap_ms = (s - pe - 1) * 1000 / FS
            shift = np.hypot(*(deg[s:e + 1].mean(0) - deg[ps:pe + 1].mean(0)))
            if gap_ms <= MERGE_MAX_GAP_MS and shift <= MERGE_MAX_ANGLE:
                fixations[-1] = (ps, e)
                continue
        fixations.append((s, e))
    return [(s, e) for s, e in fixations if (e - s + 1) * 1000 / FS >= MIN_FIXATION_MS]


def ek_velocity(deg):
    """Engbert & Kliegl 5-sample moving-window velocity (deg/s, per axis)."""
    v = np.zeros_like(deg)
    v[2:-2] = (deg[4:] + deg[3:-1] - deg[1:-3] - deg[:-4]) * FS / 6
    v[1] = (deg[2] - deg[0]) * FS / 2
    v[-2] = (deg[-1] - deg[-3]) * FS / 2
    return v


def ek_saccades(deg):
    """Engbert & Kliegl (2003): elliptic threshold at lambda x median-based SD."""
    v = ek_velocity(deg)
    sd = np.sqrt(np.maximum(np.median(v ** 2, 0) - np.median(v, 0) ** 2, 1e-9))
    radius = EK_LAMBDA * sd
    above = (v[:, 0] / radius[0]) ** 2 + (v[:, 1] / radius[1]) ** 2 > 1
    candidates = []
    for s, e in runs(above):                      # join runs split by a single sample
        if candidates and s - candidates[-1][1] <= 2:
            candidates[-1] = (candidates[-1][0], e)
        else:
            candidates.append((s, e))
    raw_speed = np.r_[0, np.hypot(*np.diff(deg, axis=0).T) * FS]
    saccades, rejected = [], 0
    for s, e in candidates:
        if e - s + 1 < EK_MIN_SAMPLES or e == len(deg) - 1:   # too short / landing not seen
            continue
        if np.hypot(*(deg[e] - deg[s])) < SACCADE_MIN_AMPLITUDE:
            continue
        if raw_speed[s:e + 1].max() > MAX_PHYSIOLOGICAL_VELOCITY:
            rejected += 1
            continue
        saccades.append((s, e))
    return saccades, radius, rejected


def detect_events(trials):
    fix_rows, sac_rows = [], []
    for t in trials:
        t["fixations"], t["saccades"], t["ek_threshold"], t["artefacts"] = [], [], (np.nan, np.nan), 0
        if not t["valid"]:
            continue
        d, xy, raw = t["deg"], t["xy"], t["xy_raw"]
        t["fixations"] = ivt_fixations(d)
        t["saccades"], t["ek_threshold"], t["artefacts"] = ek_saccades(d)
        for k, (s, e) in enumerate(t["fixations"], start=1):
            fix_rows.append(dict(
                trial_id=t["trial_id"], block=t["block"], emotion=t["emotion"],
                participant=t["participant"], image=t["image"], mouth=t["mouth"],
                fixation=k, start_sample=s, end_sample=e,
                onset_ms=s * 1000 / FS, duration_ms=(e - s + 1) * 1000 / FS,
                x=xy[s:e + 1, 0].mean(), y=xy[s:e + 1, 1].mean(),
                x_raw=raw[s:e + 1, 0].mean(), y_raw=raw[s:e + 1, 1].mean(), starts_at_onset=s == 0))
        for k, (s, e) in enumerate(t["saccades"], start=1):
            speed = np.hypot(*ek_velocity(d)[s:e + 1].T)
            sac_rows.append(dict(
                trial_id=t["trial_id"], block=t["block"], emotion=t["emotion"],
                participant=t["participant"], image=t["image"], mouth=t["mouth"],
                saccade=k, start_sample=s, end_sample=e,
                onset_ms=s * 1000 / FS, duration_ms=(e - s + 1) * 1000 / FS,
                start_x=xy[s, 0], start_y=xy[s, 1], end_x=xy[e, 0], end_y=xy[e, 1],
                end_x_raw=raw[e, 0], end_y_raw=raw[e, 1], amplitude_deg=np.hypot(*(d[e] - d[s])), peak_velocity=speed.max()))
    return pd.DataFrame(fix_rows), pd.DataFrame(sac_rows)


# ----------------------------------------------------------------------------- faces
def find_images():
    """Lower-case file stem -> path, searched recursively (dataset names vary in case)."""
    index = {}
    if IMAGE_DIR.exists():
        for p in sorted(IMAGE_DIR.rglob("*")):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                index.setdefault(p.stem.lower(), p)
    return index


def read_image(path):
    import cv2
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def _landmark_ids(connections):
    return sorted({i for pair in connections for i in pair})


def analyse_faces(image_keys, image_index):
    """Haar face box -> crop -> Face Mesh landmarks -> feature centres and AOI radius."""
    import cv2
    import mediapipe as mp

    fm = mp.solutions.face_mesh_connections
    ids = dict(right_eye=_landmark_ids(fm.FACEMESH_RIGHT_EYE), left_eye=_landmark_ids(fm.FACEMESH_LEFT_EYE),
               nose=_landmark_ids(fm.FACEMESH_NOSE), mouth=_landmark_ids(fm.FACEMESH_LIPS),
               oval=_landmark_ids(fm.FACEMESH_FACE_OVAL))
    haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    faces, problems = {}, []
    with mp.solutions.face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1,
                                         refine_landmarks=True, min_detection_confidence=0.5) as mesh:
        for key in sorted(image_keys):
            if key not in image_index:
                problems.append((key, "image file not found"))
                continue
            img = read_image(image_index[key])
            h_img, w_img = img.shape[:2]
            gray = cv2.equalizeHist(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
            boxes = haar.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=6, minSize=(80, 80))
            if len(boxes) == 0:
                problems.append((key, "no face found by Haar cascade"))
                continue
            x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
            x0, y0 = max(0, int(x - CROP_MARGIN * w)), max(0, int(y - CROP_MARGIN * h))
            x1, y1 = min(w_img, int(x + w + CROP_MARGIN * w)), min(h_img, int(y + h + CROP_MARGIN * h))
            crop = img[y0:y1, x0:x1]
            result = mesh.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            if not result.multi_face_landmarks:
                problems.append((key, "no landmarks found by Face Mesh"))
                continue
            lm = np.array([[p.x * crop.shape[1], p.y * crop.shape[0]]
                           for p in result.multi_face_landmarks[0].landmark])
            centres = {name: lm[ids[name]].mean(0) for name in ("right_eye", "left_eye", "nose", "mouth")}
            iod = np.hypot(*(centres["left_eye"] - centres["right_eye"]))
            faces[key] = dict(
                path=image_index[key], image_size=(w_img, h_img), haar_box=(x, y, w, h),
                crop_box=(x0, y0, x1, y1), landmarks=lm, ids=ids, centres=centres, iod=iod,
                radius=AOI_RADIUS_IOD * iod, oval_hull=cv2.convexHull(lm[ids["oval"]].astype(np.float32)))
    return faces, problems


def screen_to_crop(px, face):
    """Screen pixels -> cropped-face pixels (the image is shown full-screen, so scale = image/screen)."""
    w_img, h_img = face["image_size"]
    x0, y0, _, _ = face["crop_box"]
    return np.column_stack([px[:, 0] * w_img / SCREEN_W_PX - x0, px[:, 1] * h_img / SCREEN_H_PX - y0])


def crop_to_unit(cxy, face):
    """Cropped-face pixels -> -1..+1 coordinates of the crop (y up), as asked in the handout."""
    x0, y0, x1, y1 = face["crop_box"]
    return np.column_stack([2 * cxy[:, 0] / (x1 - x0) - 1, 1 - 2 * cxy[:, 1] / (y1 - y0)])


def label_points(cxy, face):
    """Limited-radius Voronoi AOIs: nearest feature centre within the radius, else other/off face."""
    import cv2

    names = np.array(["Eyes", "Eyes", "Nose", "Mouth"])
    c = np.array([face["centres"][k] for k in ("right_eye", "left_eye", "nose", "mouth")])
    dist = np.linalg.norm(cxy[:, None, :] - c[None], axis=2)
    nearest = names[dist.argmin(1)]
    inside = np.array([cv2.pointPolygonTest(face["oval_hull"], (float(x), float(y)), False) >= 0 for x, y in cxy])
    return np.where(dist.min(1) <= face["radius"], nearest, np.where(inside, "Other face", "Off face"))


def label_samples(trials, faces):
    """Region label for every gaze sample (used for the dwell-time course)."""
    for t in trials:
        face = faces.get(t["image_key"])
        t["sample_regions"] = label_points(screen_to_crop(t["px"], face), face) if (face and t["valid"]) else None


def add_regions(fix, sac, faces):
    """Map fixation centroids and saccade landing points to the crop and label their region.

    region uses the drift-corrected position; region_uncorrected keeps the raw position
    for the sensitivity check.
    """
    for df, xcol, ycol in ((fix, "x", "y"), (sac, "end_x", "end_y")):
        for col in ("crop_x", "crop_y", "crop_u", "crop_v", "region", "region_uncorrected"):
            df[col] = np.nan if col.startswith("crop") else "No face data"
        for key, idx in df.groupby(df["image"].map(image_key)).groups.items():
            if key not in faces:
                continue
            cxy = screen_to_crop(height_to_px(df.loc[idx, [xcol, ycol]].to_numpy()), faces[key])
            df.loc[idx, ["crop_x", "crop_y"]] = cxy
            df.loc[idx, ["crop_u", "crop_v"]] = crop_to_unit(cxy, faces[key])
            df.loc[idx, "region"] = label_points(cxy, faces[key])
            raw = screen_to_crop(height_to_px(df.loc[idx, [xcol + "_raw", ycol + "_raw"]].to_numpy()), faces[key])
            df.loc[idx, "region_uncorrected"] = label_points(raw, faces[key])
    return fix, sac


# ----------------------------------------------------------------------------- export
def export_trialwise(trials, fix, sac, path):
    """One row per trial; Fixation_1.., Saccade_1.. columns as required by the handout."""
    fix_by = {k: g for k, g in fix.groupby("trial_id")} if len(fix) else {}
    sac_by = {k: g for k, g in sac.groupby("trial_id")} if len(sac) else {}
    rows = []
    for t in trials:
        row = dict(trial_id=t["trial_id"], block=t["block"], emotion=t["emotion"],
                   participant=t["participant"], image=t["image"], mouth=t["mouth"],
                   n_samples_recorded=t["n_raw"], n_samples_epoch=t["n_samples"],
                   included=t["valid"], drift_correction_dx_px=round(t["drift_px"][0], 1),
                   drift_correction_dy_px=round(t["drift_px"][1], 1),
                   n_fixations=len(t["fixations"]), n_saccades=len(t["saccades"]))
        for _, f in fix_by.get(t["trial_id"], pd.DataFrame()).iterrows():
            p = f"Fixation_{int(f.fixation)}_"
            row.update({p + "x": round(f.x, 5), p + "y": round(f.y, 5),
                        p + "onset_ms": round(f.onset_ms, 1), p + "duration_ms": round(f.duration_ms, 1),
                        p + "region": f.get("region", "")})
        for _, s in sac_by.get(t["trial_id"], pd.DataFrame()).iterrows():
            p = f"Saccade_{int(s.saccade)}_"
            row.update({p + "start_x": round(s.start_x, 5), p + "start_y": round(s.start_y, 5),
                        p + "end_x": round(s.end_x, 5), p + "end_y": round(s.end_y, 5),
                        p + "onset_ms": round(s.onset_ms, 1), p + "duration_ms": round(s.duration_ms, 1),
                        p + "amplitude_deg": round(s.amplitude_deg, 3),
                        p + "peak_velocity_deg_s": round(s.peak_velocity, 1),
                        p + "landing_region": s.get("region", "")})
        rows.append(row)
    out = pd.DataFrame(rows)
    base = [c for c in out.columns if not c.startswith(("Fixation_", "Saccade_"))]
    numbered = lambda prefix: sorted((c for c in out.columns if c.startswith(prefix)),
                                     key=lambda c: int(c.split("_")[1]))   # stable sort keeps field order
    out[base + numbered("Fixation_") + numbered("Saccade_")].to_csv(path, index=False)


# ----------------------------------------------------------------------------- results
EMOTIONS = list(BLOCKS.values())
EMOTION_COLOURS = {"Happy": "#2a78d6", "Angry": "#eb6834", "Neutral": "#1baf7a"}   # validated categorical slots 1-3
INK, INK_MUTED, GRID, POOLED = "#0b0b0b", "#52514e", "#e4e3df", "#7a7975"
TIME_BIN_MS = 100
EARLY_WINDOW_MS = (0, 300)       # gaze still at the central start position
LATE_WINDOW_MS = (500, 1000)     # after the first face-driven saccades


def region_summary(df, col="region"):
    """Number and percentage of events per region, for each emotion and pooled."""
    rows = []
    for emotion, g in [(e, df[df.emotion == e]) for e in EMOTIONS] + [("All", df)]:
        counts = g[col].value_counts().reindex(ALL_LABELS, fill_value=0)
        in_aoi = counts[REGIONS].sum()
        for region in ALL_LABELS:
            rows.append(dict(emotion=emotion, region=region, n=int(counts[region]),
                             pct_of_all=100 * counts[region] / max(len(g), 1),
                             pct_of_eyes_nose_mouth=100 * counts[region] / in_aoi if region in REGIONS else np.nan))
    return pd.DataFrame(rows)


def participant_percentages(df):
    """% of each participant's events (per emotion) landing in each region."""
    tab = pd.crosstab([df.participant, df.emotion], df.region).reindex(columns=ALL_LABELS, fill_value=0)
    return tab.div(tab.sum(axis=1), axis=0) * 100


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
    ax.tick_params(colors=INK_MUTED, labelcolor=INK)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def plot_region_distribution(df, what, path):
    """Left: pooled number and % per region. Right: % per region by emotion (mean +- SEM over participants)."""
    import matplotlib.pyplot as plt

    labels = ["Eyes", "Nose", "Mouth", "Elsewhere"]
    collapsed = df.assign(region=df.region.replace({"Other face": "Elsewhere", "Off face": "Elsewhere"}))
    pooled = collapsed.region.value_counts().reindex(labels, fill_value=0)
    pct = participant_percentages(df)
    pct["Elsewhere"] = pct["Other face"] + pct["Off face"]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1, 1.7]))
    x = np.arange(len(labels))
    bars = ax0.bar(x, 100 * pooled / pooled.sum(), width=0.6, color=POOLED, edgecolor="white", linewidth=2)
    for b, n in zip(bars, pooled):
        ax0.annotate(f"{100 * n / pooled.sum():.1f}%\nn = {n}", (b.get_x() + b.get_width() / 2, b.get_height()),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, color=INK)
    ax0.set_title(f"All emotions ({pooled.sum()} {what.lower()})", fontsize=10, color=INK, loc="left")

    width = 0.26
    for i, emotion in enumerate(EMOTIONS):
        sub = pct.xs(emotion, level="emotion")[labels]
        n_e = (collapsed.emotion == emotion).sum()
        share = collapsed[collapsed.emotion == emotion].region.value_counts().reindex(labels, fill_value=0) / n_e * 100
        ax1.bar(x + (i - 1) * width, share, width=width, color=EMOTION_COLOURS[emotion], edgecolor="white",
                linewidth=2, label=f"{emotion} (n = {n_e})",
                yerr=sub.std(ddof=1) / np.sqrt(len(sub)), error_kw=dict(ecolor=INK_MUTED, lw=1, capsize=2))
    ax1.set_title("By emotion (bars: pooled %, whiskers: SEM across participants)", fontsize=10, color=INK, loc="left")
    ax1.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in (ax0, ax1):
        style_axes(ax)
        ax.set_xticks(x, labels)
        ax.set_ylabel(f"% of {what.lower()}", color=INK)
    top = max(ax0.get_ylim()[1], ax1.get_ylim()[1]) * 1.12
    ax0.set_ylim(0, top)
    ax1.set_ylim(0, top)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def dwell_time_course(trials):
    """% of gaze samples on each region per 100 ms bin: participant x emotion means."""
    n_bins = int(EPOCH_MS / TIME_BIN_MS)
    per_bin = int(FS * TIME_BIN_MS / 1000)
    rows = []
    for t in trials:
        if t.get("sample_regions") is None:
            continue
        labels = t["sample_regions"]
        for b in range(n_bins):
            chunk = labels[b * per_bin:(b + 1) * per_bin]
            if len(chunk) == 0:
                continue
            row = dict(participant=t["participant"], emotion=t["emotion"], bin_ms=b * TIME_BIN_MS + TIME_BIN_MS / 2)
            row.update({r: 100 * np.mean(chunk == r) for r in REGIONS})
            rows.append(row)
    return pd.DataFrame(rows).groupby(["participant", "emotion", "bin_ms"], as_index=False)[REGIONS].mean()


def gaze_shift_table(trials):
    """Per trial: % of gaze samples on the eyes and mouth early vs late, and the shift between them.

    A trial needs at least half of each window recorded.
    """
    per_ms = FS / 1000
    e0, e1 = (int(v * per_ms) for v in EARLY_WINDOW_MS)
    l0, l1 = (int(v * per_ms) for v in LATE_WINDOW_MS)
    rows = []
    for t in trials:
        labels = t.get("sample_regions")
        if labels is None or len(labels) < l0 + (l1 - l0) // 2:
            continue
        early, late = labels[e0:e1], labels[l0:l1]
        row = dict(participant=t["participant"], emotion=t["emotion"], mouth=t["mouth"])
        for region in ("Eyes", "Mouth"):
            row[f"{region.lower()}_early"] = 100 * np.mean(early == region)
            row[f"{region.lower()}_late"] = 100 * np.mean(late == region)
            row[f"{region.lower()}_shift"] = row[f"{region.lower()}_late"] - row[f"{region.lower()}_early"]
        rows.append(row)
    return pd.DataFrame(rows)


def plot_gaze_shift(tc, shift, path):
    """A-B: time course of eye and mouth dwell by emotion. C: each participant's shift towards the eyes."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1.2, 1]))
    for ax, region, letter in zip(axes[:2], ("Eyes", "Mouth"), "AB"):
        for emotion in EMOTIONS:
            g = tc[tc.emotion == emotion].groupby("bin_ms")[region]
            m, se = g.mean(), g.std(ddof=1) / np.sqrt(g.count())
            ax.fill_between(m.index, m - se, m + se, color=EMOTION_COLOURS[emotion], alpha=0.15, lw=0)
            ax.plot(m.index, m, color=EMOTION_COLOURS[emotion], lw=2, marker="o", ms=4, label=emotion)
        for window, name in ((EARLY_WINDOW_MS, "early"), (LATE_WINDOW_MS, "late")):
            ax.axvspan(*window, color=GRID, alpha=0.45, lw=0)
            ax.text(np.mean(window), 0.98, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=8, color=INK_MUTED)
        ax.set_title(f"{letter}  Gaze on the {region.lower()}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Time from face onset (ms)", color=INK)
        ax.set_ylabel("% of gaze samples (mean ± SEM)", color=INK)
        ax.set_xlim(0, EPOCH_MS)
        style_axes(ax)

    ax = axes[2]
    per_p = shift.groupby(["participant", "emotion"]).eyes_shift.mean().unstack("emotion")[EMOTIONS]
    x = np.arange(len(EMOTIONS))
    for _, row in per_p.iterrows():
        ax.plot(x, row.values, color=GRID, lw=1, zorder=1)
    for i, emotion in enumerate(EMOTIONS):
        ax.scatter(np.full(len(per_p), i), per_p[emotion], s=18, color=EMOTION_COLOURS[emotion],
                   edgecolors="white", linewidths=0.8, zorder=2)
        m, se = per_p[emotion].mean(), per_p[emotion].std(ddof=1) / np.sqrt(len(per_p))
        ax.errorbar(i + 0.22, m, yerr=se, fmt="o", color=INK, ms=5, capsize=3, lw=1.2, zorder=3)
    ax.axhline(0, color=INK_MUTED, lw=0.8)
    ax.set_xticks(x, EMOTIONS)
    ax.set_xlim(-0.5, len(EMOTIONS) - 0.3)
    ax.set_title("C  Shift towards the eyes (late − early)", fontsize=10, color=INK, loc="left")
    ax.set_ylabel("Change in % gaze on eyes", color=INK)
    style_axes(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_face_examples(fix, faces, path):
    """Method check: one cropped face per emotion with landmarks, AOIs and every fixation on it."""
    import cv2
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    outline = [pe.withStroke(linewidth=2.5, foreground=INK)]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.6))
    for ax, emotion in zip(axes, EMOTIONS):
        sub = fix[(fix.emotion == emotion) & fix.crop_x.notna()]
        key = sub.image.map(image_key).value_counts().index[0]
        face = faces[key]
        x0, y0, x1, y1 = face["crop_box"]
        w, h = x1 - x0, y1 - y0
        ax.imshow(cv2.cvtColor(read_image(face["path"])[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        # draw the actual AOI partition: label every 2nd pixel, then outline where the label changes
        gx, gy = np.meshgrid(np.arange(0, w, 2), np.arange(0, h, 2))
        labels = label_points(np.column_stack([gx.ravel(), gy.ravel()]).astype(float), face).reshape(gx.shape)
        codes = pd.Series(labels.ravel()).map({k: i for i, k in enumerate(ALL_LABELS)}).to_numpy().reshape(gx.shape)
        edge = np.zeros(codes.shape, bool)
        edge[:, 1:] |= codes[:, 1:] != codes[:, :-1]
        edge[1:, :] |= codes[1:, :] != codes[:-1, :]
        ax.imshow(np.dstack([np.ones(edge.shape)] * 3 + [edge * 0.9]), extent=(0, w, h, 0), interpolation="nearest")
        r = face["radius"]
        for name, label, dx, dy, ha in (("right_eye", "Eyes", 0, -0.45, "center"), ("left_eye", "Eyes", 0, -0.45, "center"),
                                         ("nose", "Nose", 0.45, 0, "left"), ("mouth", "Mouth", 0, 0.55, "center")):
            cx, cy = face["centres"][name]
            ax.text(cx + dx * r, cy + dy * r, label, color="white", fontsize=8, ha=ha, va="center", path_effects=outline)
        pts = sub[sub.image.map(image_key) == key]
        ax.scatter(pts.crop_x, pts.crop_y, s=16, c="#eb6834", edgecolors="white", linewidths=0.8, zorder=3)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_title(f"{emotion}: {Path(pts.image.iloc[0]).stem} ({len(pts)} fixations)", fontsize=9, color=INK, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_drift_correction(fix, faces, path):
    """All fixations on the average face, before and after block-wise drift correction."""
    import cv2
    import matplotlib.pyplot as plt

    mean_face = np.mean([cv2.cvtColor(read_image(f["path"]), cv2.COLOR_BGR2GRAY).astype(float)
                         for f in faces.values()], axis=0)
    centres = {k: np.mean([f["centres"][k] + f["crop_box"][:2] for f in faces.values()], axis=0)
               for k in ("right_eye", "left_eye", "nose", "mouth")}
    view = (760, 1160, 740, 340)   # x0, x1, y1, y0 in screen px around the face
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.8))
    for ax, (xcol, ycol, title) in zip(axes, (("x_raw", "y_raw", "Before correction"),
                                              ("x", "y", "After block-wise drift correction"))):
        px = height_to_px(fix[[xcol, ycol]].to_numpy())
        off = 100 * (fix["region_uncorrected" if xcol == "x_raw" else "region"] == "Off face").mean()
        ax.imshow(mean_face, cmap="gray", vmin=0, vmax=255)
        ax.scatter(px[:, 0], px[:, 1], s=4, c="#eb6834", alpha=0.35, lw=0)
        for c in centres.values():
            ax.plot(*c, "+", color="white", ms=9, mew=1.5)
        ax.plot(*FIXATION_SQUARE_PX, "s", mfc="none", mec="white", ms=6)
        ax.set_xlim(view[0], view[1])
        ax.set_ylim(view[2], view[3])
        ax.set_title(f"{title} ({off:.0f}% off face)", fontsize=10, color=INK, loc="left")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def friedman_line(wide, label):
    from scipy import stats

    wide = wide[EMOTIONS].dropna()
    chi2, p = stats.friedmanchisquare(*[wide[e] for e in EMOTIONS])
    means = ", ".join(f"{e} {wide[e].mean():.1f}%" for e in EMOTIONS)
    return f"  {label}: Friedman chi2(2) = {chi2:.2f}, p = {p:.3f} (n = {len(wide)} participants; {means})"


def wilcoxon_lines(wide, label):
    from scipy import stats

    out = []
    for a, b in (("Happy", "Neutral"), ("Angry", "Neutral"), ("Happy", "Angry")):
        pair = wide[[a, b]].dropna()
        res = stats.wilcoxon(pair[a], pair[b])
        out.append(f"    {label} {a} vs {b}: W = {res.statistic:.1f}, p = {res.pvalue:.3f} "
                   f"(mean difference {(pair[a] - pair[b]).mean():+.1f} points)")
    return out


def statistics_report(fix, sac, shift, drift, fix_all):
    from scipy import stats

    with_onset = region_summary(fix_all).query("emotion == 'All'").set_index("region").pct_of_all
    lines = [f"FIXATIONS ANALYSED: {len(fix)} of {len(fix_all)} "
             f"({len(fix_all) - len(fix)} already in progress at face onset excluded)",
             "  with onset fixations included (% per region): "
             + ", ".join(f"{r} {with_onset[r]:.1f}" for r in ALL_LABELS),
             f"DRIFT CORRECTION ({len(drift)} participant x block offsets)",
             f"  offset size: median {drift.offset_deg.median():.2f} deg, "
             f"range {drift.offset_deg.min():.2f}-{drift.offset_deg.max():.2f} deg"]
    for name, df in (("Fixations", fix), ("Saccade landings", sac)):
        before = region_summary(df, "region_uncorrected").query("emotion == 'All'").set_index("region").pct_of_all
        after = region_summary(df).query("emotion == 'All'").set_index("region").pct_of_all
        lines.append(f"  {name} % per region, uncorrected -> corrected: "
                     + ", ".join(f"{r} {before[r]:.1f} -> {after[r]:.1f}" for r in ALL_LABELS))
    for name, df in (("FIXATIONS", fix), ("SACCADE LANDINGS", sac)):
        lines.append(name)
        d = df[df.region.isin(REGIONS)]
        tab = pd.crosstab(d.emotion, d.region).reindex(index=EMOTIONS, columns=REGIONS, fill_value=0)
        chi2, p, dof, _ = stats.chi2_contingency(tab)
        v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
        lines.append(f"  Region x emotion (eyes/nose/mouth only, pooled events): chi2({dof}) = {chi2:.2f}, "
                     f"p = {p:.4f}, Cramer's V = {v:.3f}")
        pp = participant_percentages(df)
        for region in REGIONS:
            lines.append(friedman_line(pp[region].unstack("emotion"), f"% on {region.lower()}"))
    import statsmodels.formula.api as smf

    lines.append(f"ADDITIONAL ANALYSIS: shift in gaze from {EARLY_WINDOW_MS[0]}-{EARLY_WINDOW_MS[1]} ms "
                 f"to {LATE_WINDOW_MS[0]}-{LATE_WINDOW_MS[1]} ms ({len(shift)} trials)")
    for region in ("eyes", "mouth"):
        wide = shift.groupby(["participant", "emotion"])[f"{region}_shift"].mean().unstack("emotion")
        lines.append(friedman_line(wide, f"{region} shift (points)").replace("%", " pts"))
        lines += wilcoxon_lines(wide, region)
        model = smf.mixedlm(f"{region}_late ~ C(emotion, Treatment('Neutral')) + {region}_early",
                            shift, groups=shift["participant"]).fit()
        for term, label in (("Happy", "Happy vs Neutral"), ("Angry", "Angry vs Neutral")):
            name = f"C(emotion, Treatment('Neutral'))[T.{term}]"
            lo, hi = model.conf_int().loc[name]
            lines.append(f"    LMM {region}_late ~ emotion + {region}_early + (1|participant): {label} "
                         f"b = {model.params[name]:+.1f} points, 95% CI [{lo:.1f}, {hi:.1f}], "
                         f"p = {model.pvalues[name]:.4f}")
    lines.append("MOUTH FIXATIONS BY MOUTH STATE (% of fixations, pooled)")
    for emotion in EMOTIONS:
        g = fix[fix.emotion == emotion]
        parts = [f"{m} {100 * (g[g.mouth == m].region == 'Mouth').mean():.1f}% (n = {(g.mouth == m).sum()})"
                 for m in ("Open", "Closed")]
        lines.append(f"  {emotion}: " + ", ".join(parts))
    return "\n".join(lines)


# ----------------------------------------------------------------------------- main
def describe(trials, fix, sac):
    valid = [t for t in trials if t["valid"]]
    print(f"Trials: {len(trials)} recorded, {len(valid)} included "
          f"(< {MIN_SAMPLES} samples excluded: {len(trials) - len(valid)})")
    for block, emotion in BLOCKS.items():
        v = [t for t in valid if t["block"] == block]
        f = fix[fix.block == block]
        s = sac[sac.block == block]
        print(f"  {block} {emotion:<7} trials {len(v):>3} | fixations {len(f):>4} "
              f"({len(f) / len(v):.2f}/trial, median {f.duration_ms.median():.0f} ms) | "
              f"saccades {len(s):>4} ({len(s) / len(v):.2f}/trial, median amp {s.amplitude_deg.median():.2f} deg)")
    print(f"  saccade candidates rejected as artefacts (> {MAX_PHYSIOLOGICAL_VELOCITY:.0f} deg/s): "
          f"{sum(t['artefacts'] for t in trials)}")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    trials = load_trials()
    drift = drift_correct(trials)
    drift.round(2).to_csv(OUT_DIR / "drift_offsets.csv", index=False)
    fix, sac = detect_events(trials)
    describe(trials, fix, sac)
    print(f"  drift offsets per participant x block: median {drift.offset_deg.median():.2f} deg, "
          f"max {drift.offset_deg.max():.2f} deg")
    first = sac[sac.saccade == 1]
    print(f"  first saccades directed upwards: {(first.end_y > first.start_y).mean():.1%} (n = {len(first)})")

    image_index = find_images()
    if image_index:
        import matplotlib
        matplotlib.use("Agg")

        faces, problems = analyse_faces({t["image_key"] for t in trials}, image_index)
        print(f"Faces processed: {len(faces)} images")
        for key, why in problems:
            print(f"  WARNING {key}: {why}")
        fix, sac = add_regions(fix, sac, faces)
        fix_face = fix[~fix.starts_at_onset] if EXCLUDE_ONSET_FIXATIONS else fix
        label_samples(trials, faces)
        tc = dwell_time_course(trials)
        shift = gaze_shift_table(trials)
        shift.round(2).to_csv(OUT_DIR / "gaze_shift_trials.csv", index=False)

        for name, df in (("fixation", fix_face), ("saccade_landing", sac)):
            summary = region_summary(df)
            summary.round(1).to_csv(OUT_DIR / f"{name}_region_counts.csv", index=False)
            print(f"\n{name.replace('_', ' ').title()} counts:\n"
                  + summary.pivot(index="region", columns="emotion", values="n")[EMOTIONS + ["All"]]
                  .reindex(ALL_LABELS).to_string())
        plot_region_distribution(fix_face, "Fixations", OUT_DIR / "fig_fixation_distribution.png")
        plot_region_distribution(sac, "Saccade landings", OUT_DIR / "fig_saccade_distribution.png")
        plot_gaze_shift(tc, shift, OUT_DIR / "fig_gaze_shift.png")
        plot_face_examples(fix_face, faces, OUT_DIR / "fig_face_regions.png")
        plot_drift_correction(fix, faces, OUT_DIR / "fig_drift_correction.png")
        report = statistics_report(fix_face, sac, shift, drift, fix)
        (OUT_DIR / "statistics.txt").write_text(report, encoding="utf-8")
        print("\n" + report)
        pd.DataFrame([dict(image=k, crop_box=v["crop_box"], iod_px=round(v["iod"], 1), aoi_radius_px=round(v["radius"], 1),
                           **{f"{c}_centre": tuple(np.round(v["centres"][c], 1)) for c in v["centres"]})
                      for k, v in faces.items()]).to_csv(OUT_DIR / "face_regions.csv", index=False)
    else:
        print(f"No face images found in {IMAGE_DIR} - region labelling skipped.")

    fix.to_csv(OUT_DIR / "fixations_long.csv", index=False)
    sac.to_csv(OUT_DIR / "saccades_long.csv", index=False)
    export_trialwise(trials, fix, sac, OUT_DIR / f"{SET_NAME}.csv")
    print(f"Saved {OUT_DIR / (SET_NAME + '.csv')} and long-format fixation/saccade tables.")


if __name__ == "__main__":
    main()
