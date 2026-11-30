# flyr_thermal_scan
Batch-processing Python script to detect hand landmarks across a 3,000+ thermal images. 

# FLYR Thermal Phalanx Extraction Pipeline

A production-ready Python pipeline for extracting mean temperatures (°C) from specific finger phalanx segments (Digits 3 & 5) using FLIR radiometric images.

## Features
- Radiometric unpacking via `flyr`
- Landmark detection with `MediaPipe Tasks Vision API`
- Oriented line-masking (capsule mask) for diagonal finger sampling
- 4-angle rotation fallback loop (0°, 90°, 180°, 270°) for rotated scans

## Requirements
- Python 3.10+
- `hand_landmarker.task` model file placed in the root directory

## Sternum pipeline (`sternum_pipeline.py`)
Average temperature of a 2 cm x 2 cm square superior to the taped iButton on each
`Sternum.zip` scan (36 optical px = 1 cm). SAM 3 finds the tape strip and the iButton
circle in the flyr optical image; superior is across the strip towards the head (or
neck, or away from the respiration belt). Cables, clothing and tape in the square are
excluded, and it is projected onto the thermal grid with the FLIR picture-in-picture
metadata. Run with `--debug` to save an overlay per scan.
