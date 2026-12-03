"""
Average skin temperature of a 2 cm x 2 cm square superior to the iButton on each
sternum scan. The iButton is the round bump under a strip of white tape.

flyr unpacks the optical (RGB) image and the thermal grid from each FLIR file.
In the RGB image SAM 3 finds the tape strip and the circle (iButton) under it.
The circle is faint under the tape and is sometimes missed; the iButton is then
assumed to sit at the middle of the strip (iButton_Found_In = "tape centre").

The tape strip runs across the body, so "superior" is taken perpendicular to the
strip, on the side facing:
  1. the head, else
  2. the neck, else
  3. away from the respiration belt (strap and sensor), which crosses the chest
     just inferior to the tape, else
  4. the bottom of the image, but only when the strip runs across the image as in
     the usual camera position (camera above the head, head at the bottom).
Scans with none of these cues are flagged rather than guessed.

The square is centred on the iButton, starts just past the tape's superior edge
so no tape is measured, and is sized in RGB pixels (36 px = 1 cm). It is then
projected onto the thermal grid with the FLIR picture-in-picture metadata, since
the RGB and thermal images differ in size, field of view and offset. Cables,
clothing and tape inside the square are left out of the average.

Usage:
    python sternum_pipeline.py              # all sternum scans
    python sternum_pipeline.py --limit 50   # first 50 scans only (quick check)
    python sternum_pipeline.py --debug      # also save an overlay per scan
"""
import argparse
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import flyr
import numpy as np
import pandas as pd
import torch
from transformers import Sam3Model, Sam3Processor
from transformers.modeling_outputs import BaseModelOutputWithPooling

from foot_pipeline import thermal_pixel_centres_in_optical
from hand_pipeline import optical_to_thermal, print_run_times

SAM3_MODEL_ID = "facebook/sam3"
MASK_THRESHOLD = 0.5
# SAM 3 prompts. SAM 3 expects a short noun phrase naming one kind of object; each
# prompt below names exactly the thing it is meant to find, and IMAGE_PROMPTS lists
# them all. Longer or more descriptive phrases were tried for the iButton ("button
# under tape", "round bump", "coin", "disc", "sensor") and found nothing on a
# 54-scan sample, while "circle" found the most and agreed with the others
# within 2 px whenever both found it.
# The tape often looks pink under the lab lighting, so plain "tape" is asked for too
TAPE_PROMPTS = ("white tape", "tape")
TAPE_THRESHOLD = 0.5
# The iButton tape is a strip (length / width well above 1). This rules out the
# round white ECG electrodes, which SAM 3 also calls tape and circles.
MIN_STRIP_ELONGATION = 1.6  # ECG electrodes measured 1.1-1.4, iButton strips 2-6
MIN_STRIP_LENGTH_CM = 6.0  # rules out electrodes cut in half by the image edge
MAX_TAPE_FRACTION_ON_HEAD = 0.5
ESTIMATED_IBUTTON_DIAMETER_CM = 1.7
DUPLICATE_OVERLAP = 0.5
MAX_TAPES_TRIED = 3  # tape candidates searched for an iButton, best first
IBUTTON_PROMPT = "circle"
IBUTTON_THRESHOLD = 0.4
# The iButton is about 1.7 cm across; allow for tape bulge and segmentation slack
IBUTTON_DIAMETER_CM = (1.2, 3.5)
MIN_IBUTTON_FRACTION_ON_TAPE = 0.7
# The iButton is one round disc. A "circle" in several separate pieces (e.g. two
# slivers of light on clothing) is not it, and its centre can fall off the mask.
MIN_IBUTTON_LARGEST_PIECE = 0.9
# When the circle is not found in the whole image, search again in a close crop
# around each tape strip, where the iButton is much larger in the model's input.
TAPE_CROP_PAD_FRACTION = 0.5
HEAD_PROMPT, HEAD_THRESHOLD = "head", 0.5
NECK_PROMPT, NECK_THRESHOLD = "neck", 0.5
# The respiration belt strap crosses the chest just inferior to the iButton tape,
# so with no head or neck in view, superior is the side of the tape facing away from it.
STRAP_PROMPT, STRAP_THRESHOLD = "black strap", 0.6
BELT_SENSOR_PROMPT, BELT_SENSOR_THRESHOLD = "device", 0.5  # the belt's sensor unit
# With no other cue, the bottom of the image is taken as superior, but only when the
# tape runs across the image as in the usual camera position (head at the bottom).
MAX_TAPE_TILT_FOR_IMAGE_BOTTOM_DEG = 30
STRAP_SEARCH_CM = 6.0  # how far either side of the tape to look for the strap
MIN_STRAP_FRACTION = 0.1  # of that band covered by strap, to count as the strap's side

# Cables, clothing and tape crossing the square are not skin, so their pixels are
# left out of the average. Low threshold: wrongly excluding a little skin is harmless.
OCCLUDER_PROMPTS = ("cable", "clothing", "tape")
OCCLUDER_THRESHOLD = 0.35
OCCLUDER_DILATE_PX = 4  # RGB px (~1.5 thermal px) for the blurred thermal edge of a cable
MIN_SKIN_FRACTION = 0.5  # flag the scan if less than this much of the square is usable skin

# Every prompt SAM 3 is given on the whole image. They run together in one batched
# pass per scan, so each is computed even when the scan ends up not needing it
# (that is still faster than one pass per prompt). Only the circle search in a
# tape crop needs another pass.
IMAGE_PROMPTS = (HEAD_PROMPT, *TAPE_PROMPTS, IBUTTON_PROMPT, NECK_PROMPT, STRAP_PROMPT, BELT_SENSOR_PROMPT,
                 *OCCLUDER_PROMPTS)

# Scale of the optical (RGB) image
PX_PER_CM = 36
SQUARE_CM = 2.0
# Space left between the tape edge and the square, so tape-edge pixels and small
# RGB/thermal misalignment do not leak into the measurement.
SQUARE_GAP_CM = 0.2

STERNUM_ZIP = "Sternum.zip"
THERMAL_INPUT_DIR = "raw_thermal_scans"
STERNUM_SUBDIR = "Sternum"
OUTPUT_DIR = "sternum_results"
FAILED_IMAGES_DIR = os.path.join(OUTPUT_DIR, "failed_images")
DEBUG_DIR = os.path.join(OUTPUT_DIR, "debug_overlays")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "sternum_temperatures_summary.csv")

STATUS_OK = "OK"
STATUS_NO_IBUTTON = "NO iBUTTON FOUND - REVIEW IMAGE"
STATUS_NO_SUPERIOR = "SUPERIOR DIRECTION UNKNOWN - REVIEW IMAGE"
STATUS_OUTSIDE_THERMAL = "SQUARE OUTSIDE THERMAL VIEW - REVIEW IMAGE"
STATUS_COVERED = "SQUARE MOSTLY COVERED (CABLE/CLOTHING/TAPE) - REVIEW IMAGE"
# Failed scans are copied into one subfolder of FAILED_IMAGES_DIR per problem
FAILED_SUBDIRS = {
    STATUS_NO_IBUTTON: "ibutton_or_tape_not_found",
    STATUS_OUTSIDE_THERMAL: "square_outside_thermal_image",
    STATUS_COVERED: "square_mostly_cables_or_clothing",
    STATUS_NO_SUPERIOR: "superior_direction_unknown",
}
OTHER_FAILED_SUBDIR = "other_errors"  # unreadable files, missing optical data, crashes
IMAGE_DOWN = np.array([0.0, 1.0])


def extracted_files(subdir):
    """Return {zip-style relative path: size} for the files already extracted into subdir."""
    files = {}
    for root, _, names in os.walk(os.path.join(THERMAL_INPUT_DIR, subdir)):
        for name in names:
            path = os.path.join(root, name)
            files[os.path.relpath(path, THERMAL_INPUT_DIR).replace(os.sep, "/")] = os.path.getsize(path)
    return files


def extract_zip_files():
    """Make the sternum folder match its zip, replacing any scans left by a different zip."""
    if not os.path.exists(STERNUM_ZIP):
        return
    with zipfile.ZipFile(STERNUM_ZIP, 'r') as zip_ref:
        expected = {i.filename: i.file_size for i in zip_ref.infolist() if not i.is_dir()}
        if extracted_files(STERNUM_SUBDIR) != expected:
            print(f"Extracting {STERNUM_ZIP} into '{THERMAL_INPUT_DIR}'...")
            shutil.rmtree(os.path.join(THERMAL_INPUT_DIR, STERNUM_SUBDIR), ignore_errors=True)
            zip_ref.extractall(THERMAL_INPUT_DIR)


class Sam3:
    """
    SAM 3 loaded once, on the GPU in bfloat16 when available, otherwise on the CPU.
    Text prompts are encoded once per run and reused for every scan.
    """

    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = Sam3Model.from_pretrained(SAM3_MODEL_ID, torch_dtype=dtype).to(self.device).eval()
        self.processor = Sam3Processor.from_pretrained(SAM3_MODEL_ID)
        self._text = {}  # prompt -> (embedding, attention mask), each with a batch dim of 1

    @torch.no_grad()
    def _text_embeds(self, prompts):
        for prompt in prompts:
            if prompt not in self._text:
                tokens = self.processor(text=prompt, return_tensors="pt").to(self.device)
                embeds = self.model.get_text_features(**tokens).pooler_output
                self._text[prompt] = (embeds, tokens["attention_mask"])
        embeds, attention = zip(*(self._text[p] for p in prompts))
        return torch.cat(embeds), torch.cat(attention)

    @torch.no_grad()
    def segment(self, image_rgb, prompts):
        """Encode the image once and run every prompt on it in a single batched pass."""
        prompts = list(dict.fromkeys(prompts))
        inputs = self.processor(images=image_rgb, return_tensors="pt").to(self.device)
        vision = self.model.get_vision_features(pixel_values=inputs["pixel_values"].to(self.model.dtype))
        # One copy of the image features per prompt (expand makes views, not copies)
        n = len(prompts)
        for key, value in vision.items():
            if torch.is_tensor(value):
                vision[key] = value.expand(n, *value.shape[1:])
            elif isinstance(value, tuple) and value and torch.is_tensor(value[0]):
                vision[key] = tuple(v.expand(n, *v.shape[1:]) for v in value)
        text_embeds, attention_mask = self._text_embeds(prompts)
        outputs = self.model(vision_embeds=vision, text_embeds=BaseModelOutputWithPooling(pooler_output=text_embeds),
                             attention_mask=attention_mask)
        return ImageDetections(self.processor, outputs, prompts, inputs["original_sizes"][0].tolist())


class ImageDetections:
    """SAM 3's detections on one image for a fixed set of prompts, turned into masks on request."""

    def __init__(self, processor, outputs, prompts, image_size):
        self.processor, self.outputs, self.image_size = processor, outputs, image_size
        self.index = {p: i for i, p in enumerate(prompts)}
        self._cache = {}

    def masks(self, prompt, threshold):
        """Non-empty boolean masks (N, H, W) in image pixels and their scores, best first."""
        key = (prompt, threshold)
        if key not in self._cache:
            self._cache[key] = self._masks(prompt, threshold)
        return self._cache[key]

    def _masks(self, prompt, threshold):
        i = self.index[prompt]
        o = self.outputs
        row = SimpleNamespace(
            pred_logits=o.pred_logits[i:i + 1], pred_boxes=o.pred_boxes[i:i + 1], pred_masks=o.pred_masks[i:i + 1],
            presence_logits=None if o.presence_logits is None else o.presence_logits[i:i + 1])
        result = self.processor.post_process_instance_segmentation(
            row, threshold=threshold, mask_threshold=MASK_THRESHOLD, target_sizes=[self.image_size],
        )[0]
        masks = result["masks"].cpu().numpy().astype(bool)
        scores = result["scores"].float().cpu().numpy()
        keep = [i for i in np.argsort(-scores) if masks[i].any()]
        if not keep:  # SAM 3 returns empty results at its own resolution, not the image's
            return np.zeros((0, *self.image_size), dtype=bool), np.zeros(0, dtype=np.float32)
        return masks[keep], scores[keep]

    def union(self, prompts, threshold):
        """One mask covering every instance of every prompt."""
        combined = np.zeros(self.image_size, dtype=bool)
        for prompt in prompts:
            masks, _ = self.masks(prompt, threshold)
            if len(masks):
                combined |= masks.any(axis=0)
        return combined


def find_best(segmenter, prompt, threshold):
    """Highest-scoring mask for the prompt and its score, or (None, None)."""
    masks, scores = segmenter.masks(prompt, threshold)
    return (masks[0], float(scores[0])) if len(masks) else (None, None)


def elongation(mask):
    """Length / width of a mask from the spread of its pixels along and across its main axis."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    _, spread, axes = np.linalg.svd(pts - pts.mean(axis=0), full_matrices=False)
    return (spread[0] / spread[1] if spread[1] > 0 else np.inf), axes


def strip_length(mask):
    """Extent of the mask along its main axis, in pixels."""
    ys, xs = np.nonzero(mask)
    pts = np.column_stack([xs, ys]).astype(float)
    along = pts @ elongation(mask)[1][0]
    return along.max() - along.min()


def find_tape_strips(segmenter, head_mask):
    """
    Elongated tape masks from all TAPE_PROMPTS, best score first, duplicates removed.
    Strips lying mostly on the head (nasal cannula tape) are skipped.
    """
    # Tape on the face leaves a hole in the head mask, so test against its convex hull
    head_hull = None
    if head_mask is not None:
        points = cv2.findNonZero(head_mask.astype(np.uint8))
        head_hull = np.zeros(head_mask.shape, dtype=np.uint8)
        cv2.fillConvexPoly(head_hull, cv2.convexHull(points), 1)
        head_hull = head_hull.astype(bool)

    def is_strip(mask):
        on_head = head_hull is not None and (mask & head_hull).sum() > MAX_TAPE_FRACTION_ON_HEAD * mask.sum()
        return (not on_head and elongation(mask)[0] >= MIN_STRIP_ELONGATION
                and strip_length(mask) >= MIN_STRIP_LENGTH_CM * PX_PER_CM)

    candidates = []
    for prompt in TAPE_PROMPTS:
        masks, scores = segmenter.masks(prompt, TAPE_THRESHOLD)
        candidates += [(float(s), m) for m, s in zip(masks, scores) if is_strip(m)]
    strips = []
    for _, mask in sorted(candidates, key=lambda c: -c[0]):
        if all((mask & kept).sum() <= DUPLICATE_OVERLAP * min(mask.sum(), kept.sum()) for kept in strips):
            strips.append(mask)
    return strips[:MAX_TAPES_TRIED]


def is_one_blob(mask):
    """True when nearly all of the mask is one connected piece."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    return count > 1 and stats[1:, cv2.CC_STAT_AREA].max() >= MIN_IBUTTON_LARGEST_PIECE * mask.sum()


def is_ibutton_on_tape(circle, tape):
    """A single circle of iButton size lying on the tape strip."""
    area = circle.sum()
    diameter_cm = 2 * np.sqrt(area / np.pi) / PX_PER_CM
    lo, hi = IBUTTON_DIAMETER_CM
    return (lo <= diameter_cm <= hi and (circle & tape).sum() >= MIN_IBUTTON_FRACTION_ON_TAPE * area
            and is_one_blob(circle))


def circles_in_tape_crop(sam3, optical_rgb, tape):
    """Search for the iButton in a crop around the tape. Returns full-size masks and scores."""
    h, w = tape.shape
    ys, xs = np.nonzero(tape)
    pad_x = int((xs.max() - xs.min()) * TAPE_CROP_PAD_FRACTION)
    pad_y = int((ys.max() - ys.min()) * TAPE_CROP_PAD_FRACTION)
    x1, x2 = max(0, xs.min() - pad_x), min(w, xs.max() + pad_x + 1)
    y1, y2 = max(0, ys.min() - pad_y), min(h, ys.max() + pad_y + 1)

    crop_masks, scores = sam3.segment(optical_rgb[y1:y2, x1:x2], [IBUTTON_PROMPT]).masks(
        IBUTTON_PROMPT, IBUTTON_THRESHOLD)
    masks = np.zeros((len(crop_masks), h, w), dtype=bool)
    masks[:, y1:y2, x1:x2] = crop_masks
    return masks, scores


def strip_ends_in_image(tape):
    """True when neither end of the strip is cut off by the image border, so its middle is its real middle."""
    h, w = tape.shape
    ys, xs = np.nonzero(tape)
    pts = np.column_stack([xs, ys]).astype(float)
    along = (pts - pts.mean(axis=0)) @ elongation(tape)[1][0]
    for end in (pts[along <= along.min() + 2], pts[along >= along.max() - 2]):
        if ((end[:, 0] < 2) | (end[:, 0] > w - 3) | (end[:, 1] < 2) | (end[:, 1] > h - 3)).any():
            return False
    return True


def estimated_ibutton(tape):
    """An iButton-sized disc at the middle of the tape strip."""
    disc = np.zeros(tape.shape, dtype=np.uint8)
    cx, cy = mask_centroid(tape)
    cv2.circle(disc, (int(round(cx)), int(round(cy))), int(round(ESTIMATED_IBUTTON_DIAMETER_CM * PX_PER_CM / 2)), 1, -1)
    return disc.astype(bool)


def find_ibutton(sam3, segmenter, optical_rgb, head_mask):
    """
    The iButton circle and the tape strip over it, as (circle mask, tape mask, score, source),
    or Nones. Circles from the whole image are tried first, then from a crop around each
    tape. The iButton is faint under the tape and SAM 3 often misses it, so as a last
    resort it is assumed to sit at the middle of the best strip (source "tape centre").
    """
    tapes = find_tape_strips(segmenter, head_mask)
    if not tapes:
        return None, None, None, None

    circles, scores = segmenter.masks(IBUTTON_PROMPT, IBUTTON_THRESHOLD)
    for tape in tapes:
        for circle, score in zip(circles, scores):
            if is_ibutton_on_tape(circle, tape):
                return circle, tape, float(score), "image"

    for tape in tapes:
        circles, scores = circles_in_tape_crop(sam3, optical_rgb, tape)
        for circle, score in zip(circles, scores):
            if is_ibutton_on_tape(circle, tape):
                return circle, tape, float(score), "tape crop"

    if strip_ends_in_image(tapes[0]):
        return estimated_ibutton(tapes[0]), tapes[0], None, "tape centre"
    return None, None, None, None


def mask_centroid(mask):
    ys, xs = np.nonzero(mask)
    return np.array([xs.mean(), ys.mean()])


def superior_reference(segmenter, head_mask, tape, centre):
    """
    A vector from the iButton pointing roughly superior, the mask it came from (for
    the overlay) and its name: towards the head, else the neck, else away from the
    respiration belt, else towards the bottom of the image if the tape runs across
    the image. (None, None, None) when there is no usable cue.
    """
    if head_mask is not None:
        return mask_centroid(head_mask) - centre, head_mask, "head"
    neck, _ = find_best(segmenter, NECK_PROMPT, NECK_THRESHOLD)
    if neck is not None:
        return mask_centroid(neck) - centre, neck, "neck"
    straps, _ = segmenter.masks(STRAP_PROMPT, STRAP_THRESHOLD)
    sensors, _ = segmenter.masks(BELT_SENSOR_PROMPT, BELT_SENSOR_THRESHOLD)
    belt = np.concatenate([straps, sensors])
    if len(belt):
        belt = belt.any(axis=0)
        away = side_away_from_belt(tape, centre, belt)
        if away is not None:
            return away, belt, "away from belt"
    across = elongation(tape)[1][1]
    if abs(across @ IMAGE_DOWN) >= np.cos(np.radians(MAX_TAPE_TILT_FOR_IMAGE_BOTTOM_DEG)):
        return IMAGE_DOWN, None, "image bottom"
    return None, None, None


def side_band(tape, centre, sign):
    """Image pixels within STRAP_SEARCH_CM of the tape on one side, along the tape's length."""
    h, w = tape.shape
    major, minor = elongation(tape)[1]
    ys, xs = np.nonzero(tape)
    pts = np.column_stack([xs, ys]) + 0.5 - centre
    along, across = pts @ major, pts @ (sign * minor)
    start = across.max()
    depth = STRAP_SEARCH_CM * PX_PER_CM
    corners = np.array([centre + a * major + d * sign * minor
                        for a, d in ((along.min(), start), (along.max(), start),
                                     (along.max(), start + depth), (along.min(), start + depth))])
    lo = np.floor(corners.min(axis=0)).astype(int) - 1
    hi = np.ceil(corners.max(axis=0)).astype(int) + 1
    band = np.zeros((hi[1] - lo[1], hi[0] - lo[0]), dtype=np.uint8)
    cv2.fillConvexPoly(band, np.round(corners - lo - 0.5).astype(np.int32), 1)
    in_image = np.zeros((h, w), dtype=bool)
    y1, x1 = max(0, lo[1]), max(0, lo[0])
    y2, x2 = min(h, hi[1]), min(w, hi[0])
    if y2 > y1 and x2 > x1:
        in_image[y1:y2, x1:x2] = band[y1 - lo[1]:y2 - lo[1], x1 - lo[0]:x2 - lo[0]].astype(bool)
    return in_image


def side_away_from_belt(tape, centre, belt):
    """
    Direction across the tape pointing away from the side the belt is on, or None
    when that cannot be told: no belt right next to the tape, or belt on both
    sides (e.g. bra straps picked up as straps).
    """
    minor = elongation(tape)[1][1]
    sides = []
    for sign in (1, -1):
        band = side_band(tape, centre, sign)
        sides.append(((belt & band).sum() / max(band.sum(), 1), sign))
    (belt_a, sign_a), (belt_b, _) = sorted(sides, reverse=True)
    if belt_a < MIN_STRAP_FRACTION or belt_b > belt_a / 3:
        return None
    return -sign_a * minor


def superior_direction(tape, toward):
    """Unit superior direction in RGB pixels: across the tape strip, on the side `toward` points to."""
    across = elongation(tape)[1][1]
    return across if across @ toward >= 0 else -across


def superior_square(circle, tape, centre, superior):
    """
    Corners (4, 2) of the 2 cm square in RGB pixels. It is centred on the iButton
    and its near edge sits SQUARE_GAP_CM past the furthest tape or iButton pixel
    in the superior direction, within the square's width.
    """
    across = np.array([-superior[1], superior[0]])
    half = SQUARE_CM * PX_PER_CM / 2

    ys, xs = np.nonzero(tape | circle)
    offsets = np.column_stack([xs, ys]) + 0.5 - centre
    in_band = np.abs(offsets @ across) <= half
    near = (offsets[in_band] @ superior).max() + SQUARE_GAP_CM * PX_PER_CM
    far = near + SQUARE_CM * PX_PER_CM

    return np.array([
        centre + near * superior - half * across,
        centre + near * superior + half * across,
        centre + far * superior + half * across,
        centre + far * superior - half * across,
    ])


def square_in_thermal_view(corners, opt_shape, therm_shape, pip):
    """True when the whole square is inside both the RGB image and the thermal footprint."""
    opt_h, opt_w = opt_shape
    therm_h, therm_w = therm_shape
    for x, y in corners:
        if not (0 <= x <= opt_w and 0 <= y <= opt_h):
            return False
        tx, ty = optical_to_thermal(x / opt_w, y / opt_h, opt_w, opt_h, therm_w, pip)
        if not (0 <= tx <= therm_w and 0 <= ty <= therm_h):
            return False
    return True


def optical_mask_to_thermal(mask, therm_shape, pip):
    """Thermal pixels whose centres, projected into the RGB image, land on the RGB mask."""
    ox, oy, _ = thermal_pixel_centres_in_optical(therm_shape, mask.shape, pip)
    xi, yi = np.floor(ox).astype(int), np.floor(oy).astype(int)
    valid = (xi >= 0) & (xi < mask.shape[1]) & (yi >= 0) & (yi < mask.shape[0])
    thermal_mask = np.zeros(therm_shape, dtype=bool)
    thermal_mask[valid] = mask[yi[valid], xi[valid]]
    return thermal_mask, ox, oy


def square_optical_mask(corners, opt_shape):
    square = np.zeros(opt_shape, dtype=np.uint8)
    # Corners are in edges-at-integers coords; fillConvexPoly treats pixel i as centred on i
    cv2.fillConvexPoly(square, np.round(np.asarray(corners) - 0.5).astype(np.int32), 1)
    return square.astype(bool)


def occluder_mask(segmenter):
    """Cables, clothing and tape in RGB pixels, grown slightly to cover their thermal edges."""
    mask = segmenter.union(OCCLUDER_PROMPTS, OCCLUDER_THRESHOLD).astype(np.uint8)
    size = 2 * OCCLUDER_DILATE_PX + 1
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))).astype(bool)


def save_debug_overlay(path, optical_rgb, tape, circle, reference_mask, occluders=None, corners=None,
                       centre=None, superior=None, sampled_points=()):
    """
    Tape (white), iButton (green), head/neck (red), excluded cables/clothing/tape
    (darkened), superior direction (magenta), the square (cyan) and every sampled
    thermal pixel (yellow).
    """
    img = cv2.cvtColor(optical_rgb, cv2.COLOR_RGB2BGR)
    if occluders is not None:
        img[occluders] = (img[occluders] * 0.4).astype(np.uint8)
    for mask, colour in ((tape, (255, 255, 255)), (circle, (0, 255, 0)), (reference_mask, (0, 0, 255))):
        if mask is not None:
            contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, colour, 3)
    if centre is not None and superior is not None:
        tip = centre + superior * 3 * PX_PER_CM
        cv2.arrowedLine(img, tuple(int(v) for v in centre), tuple(int(v) for v in tip), (255, 0, 255), 3)
    for x, y in sampled_points:
        cv2.circle(img, (int(x), int(y)), 2, (0, 255, 255), -1)
    if corners is not None:
        cv2.polylines(img, [np.round(corners).astype(np.int32)], True, (255, 255, 0), 2)
    cv2.imwrite(path, img)


def read_scan(file_path: str):
    """(thermal grid in °C, optical RGB image, picture-in-picture info), or the error raised by flyr."""
    try:
        thermogram = flyr.unpack(file_path)
        return thermogram.celsius, thermogram.optical, thermogram.pip_info
    except Exception as e:
        return e


def process_scan(sam3, file_path: str, debug=False, scan=None):
    """
    Return a summary row; Status is STATUS_OK only when the square's temperature was measured.
    `scan` is read_scan(file_path) when it has already been read.
    """
    image_name = Path(file_path).stem
    row = {"Image_Name": image_name, "Status": None,
           "Square_Avg_C": None, "Square_Std_C": None, "Square_Pixels": None, "Excluded_Pixels": None,
           "iButton_Score": None, "iButton_Found_In": None, "Superior_Reference": None,
           "Superior_Angle_Deg": None}

    if scan is None:
        scan = read_scan(file_path)
    if isinstance(scan, Exception):
        print(f"[{image_name}] Could not unpack file ({scan}).")
        row["Status"] = "UNREADABLE FLIR FILE"
        return row
    raw_celsius, optical_rgb, pip = scan

    if optical_rgb is None or pip is None:
        row["Status"] = "NO OPTICAL/ALIGNMENT DATA"
        print(f"[{image_name}] {row['Status']}")
        return row

    opt_shape = optical_rgb.shape[:2]
    segmenter = sam3.segment(optical_rgb, IMAGE_PROMPTS)
    head_mask, _ = find_best(segmenter, HEAD_PROMPT, HEAD_THRESHOLD)
    circle, tape, row["iButton_Score"], row["iButton_Found_In"] = find_ibutton(
        sam3, segmenter, optical_rgb, head_mask)

    reference_mask = occluders = corners = centre = superior = toward = None
    sampled_points = []
    if circle is not None:
        centre = mask_centroid(circle) + 0.5
        toward, reference_mask, row["Superior_Reference"] = superior_reference(segmenter, head_mask, tape, centre)

    if circle is None:
        row["Status"] = STATUS_NO_IBUTTON
    elif toward is None:
        row["Status"] = STATUS_NO_SUPERIOR
    else:
        superior = superior_direction(tape, toward)
        corners = superior_square(circle, tape, centre, superior)
        # Image y points down, so negate it for a conventional counter-clockwise angle
        row["Superior_Angle_Deg"] = round(float(np.degrees(np.arctan2(-superior[1], superior[0]))), 1)

        if not square_in_thermal_view(corners, opt_shape, raw_celsius.shape, pip):
            row["Status"] = STATUS_OUTSIDE_THERMAL
        else:
            occluders = occluder_mask(segmenter)
            square = square_optical_mask(corners, opt_shape)
            in_square, ox, oy = optical_mask_to_thermal(square, raw_celsius.shape, pip)
            skin, _, _ = optical_mask_to_thermal(square & ~occluders, raw_celsius.shape, pip)
            pixels = raw_celsius[skin]
            row["Square_Pixels"] = int(pixels.size)
            row["Excluded_Pixels"] = int(in_square.sum() - pixels.size)
            sampled_points = list(zip(ox[skin], oy[skin]))
            if pixels.size and pixels.size >= MIN_SKIN_FRACTION * in_square.sum():
                row["Status"] = STATUS_OK
                row["Square_Avg_C"] = round(float(np.mean(pixels)), 2)
                row["Square_Std_C"] = round(float(np.std(pixels)), 2)
            else:
                row["Status"] = STATUS_COVERED

    if debug:
        save_debug_overlay(os.path.join(DEBUG_DIR, f"{image_name}.jpg"), optical_rgb, tape, circle,
                           reference_mask, occluders, corners, centre, superior, sampled_points)
    print(f"[{image_name}] {row['Status']}")
    return row


def save_failed_image(file_path: str, status: str):
    """Copy a scan that failed processing into the FAILED_IMAGES_DIR subfolder for its problem."""
    folder = os.path.join(FAILED_IMAGES_DIR, FAILED_SUBDIRS.get(status, OTHER_FAILED_SUBDIR))
    os.makedirs(folder, exist_ok=True)
    shutil.copy2(file_path, os.path.join(folder, os.path.basename(file_path)))


def find_scan_paths():
    folder = os.path.join(THERMAL_INPUT_DIR, STERNUM_SUBDIR)
    if not os.path.isdir(folder):
        return []
    return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(".jpg")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="process only the first N scans")
    parser.add_argument("--debug", action="store_true", help=f"save overlays to {DEBUG_DIR}")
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
    sam3 = Sam3()

    all_results = []
    scans_start = time.perf_counter()
    # Read the next FLIR file on a background thread while the GPU works on this one
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = [reader.submit(read_scan, p) for p in scan_paths[:1]]
        for i, file_path in enumerate(scan_paths):
            scan = pending.pop().result()
            if i + 1 < len(scan_paths):
                pending.append(reader.submit(read_scan, scan_paths[i + 1]))
            print(f"({i + 1}/{len(scan_paths)}) ", end="")
            try:
                row = process_scan(sam3, file_path, debug=args.debug, scan=scan)
            except Exception as e:
                # One unexpected scan should not stop an hour-long run: flag it and carry on
                row = {"Image_Name": Path(file_path).stem, "Status": f"ERROR ({type(e).__name__}: {e}) - REVIEW IMAGE"}
                print(f"[{row['Image_Name']}] {row['Status']}")
            all_results.append(row)
            if row["Status"] != STATUS_OK:
                save_failed_image(file_path, row["Status"])
    scans_seconds = time.perf_counter() - scans_start

    successful = sum(r["Status"] == STATUS_OK for r in all_results)
    print(f"\nTotal Scans Found:       {len(scan_paths)}")
    print(f"Successful Scans:        {successful}")
    print(f"Failed / Flagged Scans:  {len(scan_paths) - successful}")
    print(f"Failed scans copied to:  {FAILED_IMAGES_DIR}")
    if scan_paths:
        print(f"Success Rate:            {successful / len(scan_paths) * 100:.2f}%")

    if all_results:
        print("\nStatus breakdown:")
        print(pd.Series([r["Status"] for r in all_results]).value_counts().to_string())
        pd.DataFrame(all_results).to_csv(SUMMARY_CSV, index=False)
        print(f"\nSaved detailed summary to: {SUMMARY_CSV}")

    print_run_times(scans_seconds, len(scan_paths), time.perf_counter() - run_start,
                    "unzipping and loading SAM 3")


if __name__ == "__main__":
    main()
