"""
Whole-toe average temperatures for digits 1, 3 and 5 of each foot scan.

SAM 3 segments every toe in the optical (RGB) image with the text prompt "toe".
The five toes of the scanned foot are ordered from the big toe outward, and each
toe is sampled with a band along its long axis (like the phalanx segments in
hand_pipeline), clipped to the eroded toe mask so no pixel off the toe is read.

Scans with too few toes are retried with the optical image rotated. Scans with
too many are not: they usually have both feet in frame, and a retry can combine
toes from both feet into a false match.

Usage:
    python foot_pipeline.py              # all foot scans
    python foot_pipeline.py --limit 50   # first 50 scans only (quick check)
    python foot_pipeline.py --debug      # also save a labelled overlay per scan
"""
import argparse
import os
import shutil
import time
import zipfile
from pathlib import Path

import cv2
import flyr
import numpy as np
import pandas as pd
import torch
from transformers import Sam3Model, Sam3Processor

from hand_pipeline import optical_to_thermal, print_run_times, segment_mask

SAM3_MODEL_ID = "facebook/sam3"
TOE_PROMPT = "toe"
DETECTION_THRESHOLD = 0.4  # SAM 3 instance score; real toes scored 0.43-0.88 on samples
MASK_THRESHOLD = 0.5

TOE_DIGITS = (1, 3, 5)
TOES_PER_FOOT = 5
# Retry order for scans with too few toes: degrees -> (rotate, rotate back)
RETRY_ROTATIONS = {
    90: (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE),
    180: (cv2.ROTATE_180, cv2.ROTATE_180),
    270: (cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE),
}

# Two masks overlapping by more than this fraction of the smaller one are the
# same toe segmented twice; the lower-scoring one is dropped.
DUPLICATE_OVERLAP = 0.5
# A toe must lie mostly inside the thermal footprint to be measurable.
MIN_FRACTION_IN_THERMAL = 0.5
# Toes of one foot sit within this many toe-widths of a neighbour; toes of the
# other foot (sometimes in frame) are further away and form a separate group.
NEIGHBOUR_DISTANCE_TOE_WIDTHS = 2.0
# Shrink each toe mask by this many thermal pixels so edge pixels, which mix in
# background and are sensitive to optical/thermal misalignment, are excluded.
EDGE_ERODE_THERMAL_PX = 1.0
# Sampling band along the toe's long axis, as a fraction of the toe's width.
# The band is also clipped to the eroded toe mask, so it can never leave the toe.
TOE_BAND_WIDTH_FRACTION = 0.5
MIN_TOE_BAND_WIDTH_PX = 2  # thermal pixels

FOOT_ZIPS = ["LFoot(1).zip", "RFoot(1).zip"]
THERMAL_INPUT_DIR = "raw_thermal_scans"
FOOT_SUBDIRS = ("LFoot", "RFoot")
OUTPUT_DIR = "toe_results"
FAILED_IMAGES_DIR = os.path.join(OUTPUT_DIR, "failed_images")
DEBUG_DIR = os.path.join(OUTPUT_DIR, "debug_overlays")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "toe_temperatures_summary.csv")

STATUS_OK = "OK"
TEMP_COLUMNS = [f"D{d}_Toe_Avg_C" for d in TOE_DIGITS]


def extracted_files(subdir):
    """Return {zip-style relative path: size} for the files already extracted into subdir."""
    files = {}
    for root, _, names in os.walk(os.path.join(THERMAL_INPUT_DIR, subdir)):
        for name in names:
            path = os.path.join(root, name)
            files[os.path.relpath(path, THERMAL_INPUT_DIR).replace(os.sep, "/")] = os.path.getsize(path)
    return files


def extract_zip_files():
    """Make each foot folder match its zip, replacing any scans left by a different zip."""
    for zip_name, subdir in zip(FOOT_ZIPS, FOOT_SUBDIRS):
        if not os.path.exists(zip_name):
            continue
        with zipfile.ZipFile(zip_name, 'r') as zip_ref:
            expected = {i.filename: i.file_size for i in zip_ref.infolist() if not i.is_dir()}
            if extracted_files(subdir) != expected:
                print(f"Extracting {zip_name} into '{THERMAL_INPUT_DIR}'...")
                shutil.rmtree(os.path.join(THERMAL_INPUT_DIR, subdir), ignore_errors=True)
                zip_ref.extractall(THERMAL_INPUT_DIR)


def load_toe_segmenter():
    """Load SAM 3 on the GPU in bfloat16 when available, otherwise on the CPU."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = Sam3Model.from_pretrained(SAM3_MODEL_ID, torch_dtype=dtype).to(device).eval()
    processor = Sam3Processor.from_pretrained(SAM3_MODEL_ID)
    return model, processor


def segment_toes(model, processor, optical_rgb):
    """Return (masks, scores): boolean masks (N, H, W) in optical pixels and their SAM 3 scores."""
    inputs = processor(images=optical_rgb, text=TOE_PROMPT, return_tensors="pt").to(model.device)
    inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)
    with torch.no_grad():
        outputs = model(**inputs)
    result = processor.post_process_instance_segmentation(
        outputs, threshold=DETECTION_THRESHOLD, mask_threshold=MASK_THRESHOLD,
        target_sizes=inputs["original_sizes"].tolist(),
    )[0]
    masks = result["masks"].cpu().numpy().astype(bool)
    scores = result["scores"].float().cpu().numpy()
    return masks, scores


def remove_duplicate_masks(masks, scores):
    """Drop masks that mostly overlap a higher-scoring mask. Returns kept indices, best first."""
    areas = masks.sum(axis=(1, 2))
    kept = []
    for i in np.argsort(-scores):
        if areas[i] == 0:
            continue
        if all((masks[i] & masks[j]).sum() <= DUPLICATE_OVERLAP * min(areas[i], areas[j]) for j in kept):
            kept.append(int(i))
    return kept


def thermal_footprint(opt_shape, therm_shape, pip):
    """Boolean mask of the optical pixels that fall inside the thermal image."""
    opt_h, opt_w = opt_shape
    therm_h, therm_w = therm_shape
    v, u = np.mgrid[0:opt_h, 0:opt_w]
    tx, ty = optical_to_thermal((u + 0.5) / opt_w, (v + 0.5) / opt_h, opt_w, opt_h, therm_w, pip)
    return (tx >= 0) & (tx < therm_w) & (ty >= 0) & (ty < therm_h)


def mask_centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()])


def select_foot_toes(masks, footprint):
    """
    Indices of the toes belonging to the scanned foot: masks mostly inside the
    thermal footprint, then the largest group of mutually neighbouring toes.
    """
    inside = [i for i, m in enumerate(masks) if (m & footprint).sum() >= MIN_FRACTION_IN_THERMAL * m.sum()]
    if len(inside) <= 1:
        return inside

    centroids = np.array([mask_centroid(masks[i]) for i in inside])
    toe_width = np.median([np.sqrt(masks[i].sum()) for i in inside])
    linked = np.linalg.norm(centroids[:, None] - centroids[None], axis=2) <= NEIGHBOUR_DISTANCE_TOE_WIDTHS * toe_width

    # Connected components of the neighbour graph
    group = [-1] * len(inside)
    for start in range(len(inside)):
        if group[start] >= 0:
            continue
        stack = [start]
        while stack:
            k = stack.pop()
            if group[k] < 0:
                group[k] = start
                stack.extend(np.nonzero(linked[k])[0].tolist())

    def group_area(g):
        return sum(masks[inside[k]].sum() for k in range(len(inside)) if group[k] == g)

    best = max(set(group), key=group_area)
    return [inside[k] for k in range(len(inside)) if group[k] == best]


def find_foot_toes(model, processor, optical_rgb, footprint, rotation=None):
    """Segment at the given RETRY_ROTATIONS angle. Returns (masks in original orientation, foot toe indices)."""
    if rotation is None:
        masks, scores = segment_toes(model, processor, optical_rgb)
    else:
        rotate, rotate_back = RETRY_ROTATIONS[rotation]
        masks, scores = segment_toes(model, processor, cv2.rotate(optical_rgb, rotate))
        unrotated = [cv2.rotate(m.astype(np.uint8), rotate_back).astype(bool) for m in masks]
        masks = np.array(unrotated).reshape(-1, *optical_rgb.shape[:2])
    masks = masks[remove_duplicate_masks(masks, scores)]
    return masks, select_foot_toes(masks, footprint)


def find_foot_toes_with_retry(model, processor, optical_rgb, footprint):
    """
    Returns (masks, foot toe indices, rotation in degrees). Too few toes triggers
    a retry at each rotation until exactly TOES_PER_FOOT are found; if none does,
    the original orientation's result is kept so the scan is flagged as before.
    """
    masks, foot = find_foot_toes(model, processor, optical_rgb, footprint)
    if len(foot) < TOES_PER_FOOT:
        for rotation in RETRY_ROTATIONS:
            retry_masks, retry_foot = find_foot_toes(model, processor, optical_rgb, footprint, rotation)
            if len(retry_foot) == TOES_PER_FOOT:
                return retry_masks, retry_foot, rotation
    return masks, foot, 0


def order_toes_from_big_toe(masks):
    """
    Order toe masks digit 1 (big toe) to digit 5. Toes are sorted along the line
    through their centroids; the big toe is the larger of the two end toes.
    Works at any image rotation.
    """
    centroids = np.array([mask_centroid(m) for m in masks])
    centred = centroids - centroids.mean(axis=0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    order = list(np.argsort(centred @ axis))
    if masks[order[-1]].sum() > masks[order[0]].sum():
        order.reverse()
    return [int(i) for i in order]


def thermal_pixel_centres_in_optical(therm_shape, opt_shape, pip):
    """Optical pixel coords (x, y) of every thermal pixel centre; inverse of optical_to_thermal."""
    therm_h, therm_w = therm_shape
    opt_h, opt_w = opt_shape
    crop_x1, crop_y1, crop_x2, crop_y2 = pip.crop_box
    crop_w, crop_h = crop_x2 - crop_x1, crop_y2 - crop_y1

    scale = opt_w / therm_w / pip.real_to_ir
    dst_w, dst_h = round(crop_w * scale), round(crop_h * scale)
    origin_x = opt_w // 2 - dst_w // 2 + pip.offset_x
    origin_y = opt_h // 2 - dst_h // 2 + pip.offset_y

    ty, tx = np.mgrid[0:therm_h, 0:therm_w]
    ox = origin_x + (tx + 0.5 - crop_x1) * dst_w / crop_w
    oy = origin_y + (ty + 0.5 - crop_y1) * dst_h / crop_h
    return ox, oy, dst_w / crop_w


def toe_mask_to_thermal(mask, therm_shape, pip):
    """Project an optical toe mask onto the thermal grid, excluding edge pixels."""
    ox, oy, optical_px_per_thermal_px = thermal_pixel_centres_in_optical(therm_shape, mask.shape, pip)

    erode_px = int(round(EDGE_ERODE_THERMAL_PX * optical_px_per_thermal_px))
    if erode_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        mask = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)

    xi, yi = np.floor(ox).astype(int), np.floor(oy).astype(int)
    valid = (xi >= 0) & (xi < mask.shape[1]) & (yi >= 0) & (yi < mask.shape[0])
    thermal_mask = np.zeros(therm_shape, dtype=bool)
    thermal_mask[valid] = mask[yi[valid], xi[valid]]
    return thermal_mask


def toe_axis(mask):
    """
    Toe centre line in optical pixels: the two ends of the mask along its long
    axis (through the centroid), plus the toe's width across that axis.
    """
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float) + 0.5
    centre = pts.mean(axis=0)
    major, minor = np.linalg.svd(pts - centre, full_matrices=False)[2]
    along, across = (pts - centre) @ major, (pts - centre) @ minor
    return centre + along.min() * major, centre + along.max() * major, across.max() - across.min()


def toe_band_mask(mask, therm_shape, pip):
    """
    Thermal pixels to sample for a toe: a rectangular band along the toe's long
    axis, intersected with the eroded toe footprint so it stays on the toe.
    """
    opt_h, opt_w = mask.shape
    p1, p2, toe_width = toe_axis(mask)
    t1, t2 = (optical_to_thermal(x / opt_w, y / opt_h, opt_w, opt_h, therm_shape[1], pip) for x, y in (p1, p2))

    optical_px_per_thermal_px = thermal_pixel_centres_in_optical(therm_shape, mask.shape, pip)[2]
    band_width = max(MIN_TOE_BAND_WIDTH_PX, TOE_BAND_WIDTH_FRACTION * toe_width / optical_px_per_thermal_px)

    # segment_mask draws in pixel-index coords (pixel i centred on i), optical_to_thermal returns edges-at-integers
    t1, t2 = np.subtract(t1, 0.5), np.subtract(t2, 0.5)
    band = segment_mask(therm_shape, t1, t2, band_width) == 255
    return band & toe_mask_to_thermal(mask, therm_shape, pip)


def foot_side(file_path: str):
    """Return 'Left' or 'Right' from the _LF/_RF filename suffix, or None if unknown."""
    suffix = Path(file_path).stem.upper().rsplit("_", 1)[-1]
    return {"LF": "Left", "RF": "Right"}.get(suffix)


def save_debug_overlay(path, optical_rgb, masks, labels, sampled_points=()):
    """Toe outlines and labels, plus a dot at the optical position of every sampled thermal pixel."""
    img = cv2.cvtColor(optical_rgb, cv2.COLOR_RGB2BGR)
    for mask, label in zip(masks, labels):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        colour = (0, 255, 0) if label else (0, 0, 255)
        cv2.drawContours(img, contours, -1, colour, 3)
        if label:
            x, y = mask_centroid(mask).astype(int)
            cv2.putText(img, label, (x - 20, y), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
    for x, y in sampled_points:
        cv2.circle(img, (int(x), int(y)), 2, (0, 255, 255), -1)
    cv2.imwrite(path, img)


def process_scan(model, processor, file_path: str, debug=False):
    """Return a summary row; Status is STATUS_OK only when all three toe temperatures were measured."""
    image_name = Path(file_path).stem
    row = {"Image_Name": image_name, "Status": None, "Toes_Found": None, "Rotation": None}

    try:
        thermogram = flyr.unpack(file_path)
        raw_celsius = thermogram.celsius
        optical_rgb = thermogram.optical
        pip = thermogram.pip_info
    except Exception as e:
        print(f"[{image_name}] Could not unpack file ({e}).")
        row["Status"] = "UNREADABLE FLIR FILE"
        return row

    if optical_rgb is None or pip is None:
        row["Status"] = "NO OPTICAL/ALIGNMENT DATA"
        return row

    footprint = thermal_footprint(optical_rgb.shape[:2], raw_celsius.shape, pip)
    masks, foot, row["Rotation"] = find_foot_toes_with_retry(model, processor, optical_rgb, footprint)
    row["Toes_Found"] = len(foot)

    labels = [""] * len(masks)
    sampled_points = []
    if len(foot) != TOES_PER_FOOT:
        row["Status"] = f"FOUND {len(foot)} TOES - REVIEW IMAGE"
    else:
        ordered = [foot[i] for i in order_toes_from_big_toe(masks[foot])]
        row["Status"] = STATUS_OK
        for digit in TOE_DIGITS:
            toe = ordered[digit - 1]
            labels[toe] = f"D{digit}"
            thermal_mask = toe_band_mask(masks[toe], raw_celsius.shape, pip)
            pixels = raw_celsius[thermal_mask]
            if debug:
                ox, oy, _ = thermal_pixel_centres_in_optical(raw_celsius.shape, masks[toe].shape, pip)
                sampled_points.extend(zip(ox[thermal_mask], oy[thermal_mask]))
            row[f"D{digit}_Toe_Pixels"] = int(pixels.size)
            if pixels.size:
                row[f"D{digit}_Toe_Avg_C"] = round(float(np.mean(pixels)), 2)
            else:
                row[f"D{digit}_Toe_Avg_C"] = None
                row["Status"] = f"D{digit} OUTSIDE THERMAL VIEW - REVIEW IMAGE"
        for toe in ordered:
            labels[toe] = labels[toe] or "."

    if debug:
        save_debug_overlay(os.path.join(DEBUG_DIR, f"{image_name}.jpg"), optical_rgb, masks, labels, sampled_points)
    print(f"[{image_name}] {row['Status']}")
    return row


def save_failed_image(file_path: str):
    """Copy a scan that failed processing into FAILED_IMAGES_DIR for manual review."""
    shutil.copy2(file_path, os.path.join(FAILED_IMAGES_DIR, os.path.basename(file_path)))


def find_scan_paths():
    paths = []
    for subdir in FOOT_SUBDIRS:
        folder = os.path.join(THERMAL_INPUT_DIR, subdir)
        if os.path.isdir(folder):
            paths.extend(os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".jpg"))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="process only the first N scans")
    parser.add_argument("--debug", action="store_true", help=f"save labelled overlays to {DEBUG_DIR}")
    args = parser.parse_args()
    run_start = time.perf_counter()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    # Start each run with an empty failed folder so it only reflects this run
    shutil.rmtree(FAILED_IMAGES_DIR, ignore_errors=True)
    os.makedirs(FAILED_IMAGES_DIR)
    if args.debug:
        os.makedirs(DEBUG_DIR, exist_ok=True)

    extract_zip_files()
    scan_paths = find_scan_paths()[:args.limit]

    print(f"Loading {SAM3_MODEL_ID}...")
    model, processor = load_toe_segmenter()

    all_results = []
    foot_counts = {"Left": [0, 0], "Right": [0, 0]}  # [found, successful]
    images_start = time.perf_counter()
    for file_path in scan_paths:
        side = foot_side(file_path)
        row = process_scan(model, processor, file_path, debug=args.debug)
        all_results.append(row)
        ok = row["Status"] == STATUS_OK
        if side:
            foot_counts[side][0] += 1
            foot_counts[side][1] += ok
        if not ok:
            save_failed_image(file_path)
    images_seconds = time.perf_counter() - images_start

    successful = sum(ok for _, ok in foot_counts.values())
    print(f"\nTotal Scans Found:       {len(scan_paths)}")
    print(f"Successful Scans:        {successful}")
    print(f"Failed / Flagged Scans:  {len(scan_paths) - successful}")
    print(f"Failed scans copied to:  {FAILED_IMAGES_DIR}")

    print("\nLeft vs Right Foot:")
    print(f"{'Foot':<8}{'Found':>8}{'Success':>10}{'Failed':>9}{'Rate':>10}")
    for side, (found, ok) in foot_counts.items():
        rate = (ok / found) * 100 if found else 0.0
        print(f"{side:<8}{found:>8}{ok:>10}{found - ok:>9}{rate:>9.2f}%")

    if all_results:
        df = pd.DataFrame(all_results)
        columns = ["Image_Name", "Status", "Toes_Found", "Rotation"] + TEMP_COLUMNS
        columns += [c for c in df.columns if c not in columns]
        df.reindex(columns=columns).to_csv(SUMMARY_CSV, index=False)
        print(f"\nSaved detailed summary to: {SUMMARY_CSV}")

    print_run_times(images_seconds, len(scan_paths), time.perf_counter() - run_start,
                    "unzipping and loading SAM 3")


if __name__ == "__main__":
    main()
