# Activity Context Monitor

Real-time human activity classification using TinyML on the Arduino Nano 33 BLE.

The device fuses onboard IMU and external PPG (heart rate) data to classify a person's physical state as **REST**, **WALK**, or **EXERCISE**, running fully on-device with no cloud connectivity. Results display in real time on a small OLED screen alongside the current heart rate.

*EECE-4715 / COEN 4790: IoT and Tiny Machine Learning — Marquette University, Spring 2026*

## How It Works

- **IMU (LSM9DS1, onboard):** 3-axis acceleration sampled at ~100 Hz, reduced to a rotation-invariant magnitude.
- **PPG (MAX30102):** infrared-based heart rate and a signal-quality proxy over I2C.
- **Feature extraction:** every 2 s, an 8-element feature vector (accel mean/std/max/min, jerk, BPM, BPM delta, signal quality) is computed from a sliding window.
- **Inference:** the 10 most recent feature vectors are flattened into an 80-element input and fed to a quantized Dense MLP under TensorFlow Lite Micro.
- **Output:** activity label + heart rate shown on a 0.91" SSD1306 OLED, updated every 2 s. A confidence threshold (0.55) and 5-window majority vote smooth the displayed result.

## Model

A fully connected MLP chosen specifically for compatibility with the Harvard TinyMLx TFLite Micro library, which supports only a limited operator set (CNN/LSTM architectures failed conversion due to unsupported ops).

| Layer | Output | Notes |
|-------|--------|-------|
| Input (flattened) | (80,) | 10 steps × 8 features |
| Dense + ReLU | (64,) | + Dropout 0.30 |
| Dense + ReLU | (32,) | + Dropout 0.20 |
| Dense + Softmax | (3,) | REST / WALK / EXERCISE |

- ~7,363 parameters, trained with TensorFlow 2.15 (Adam, class weighting for imbalance).
- Full INT8 post-training quantization: ~30 KB → ~8 KB (73% reduction), ~32 KB tensor arena.
- Inference runs in under 15 ms, well within the 2-second budget.

## Dataset

Trained on **PPG-DaLiA** (PPG_FieldStudy), a public wrist-sensor dataset from 15 subjects across 8 daily activities, remapped to three classes. Sequences are built per-subject before concatenation to avoid cross-subject boundary contamination. REST dominates (~76% of windows), handled with inverse-frequency class weights.

## Results

| Metric | REST | WALK | EXERCISE |
|--------|------|------|----------|
| F1 (offline test) | 0.98 | 0.95 | 0.98 |

- ~98% test accuracy, macro-average AUC 0.998.
- Deployed and confirmed running live on hardware; predictions update every 2 s with ~6–10 s smoothing lag at activity transitions.
- Main limitation: MAX30102 needs firm skin contact for reliable signal quality.

## Hardware

| Component | Part | Interface |
|-----------|------|-----------|
| Microcontroller | Arduino Nano 33 BLE (nRF52840) | — |
| IMU | LSM9DS1 (onboard) | I2C |
| Heart rate | MAX30102 PPG module | I2C (fast mode) |
| Display | 0.91" SSD1306 OLED (128×32) | I2C (0x3C) |

Total hardware cost: **~$45**.

## Usage

The firmware supports two compile-time modes, selected via a preprocessor define at the top of `COEN4790Final.ino`:

- `MODE_DATA_COLLECTION` — streams labeled feature vectors as CSV over USB Serial (115200 baud) for training.
- `MODE_INFERENCE` — loads the quantized model from `model_data.h`, runs on-device inference, and displays results on the OLED.

## Team

Peter Giannetos · Giancarlo Passanante · Danny Ruffolo

## Links

- [Demo video](https://www.youtube.com/watch?v=_dkvNVdummk)
- [Project repository](https://github.com/PgDaGoat/COEN4790Final)
