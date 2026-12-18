# CSI Breathing

I built an experimental respiration-sensing pipeline using two ESP32-S3 boards and Wi-Fi channel state information (CSI). The system parses the receiver’s signal, estimates breathing rate from subcarrier amplitudes, and classifies breathing patterns in two stages.

## What I worked on

- Collected CSI recordings for paced and natural breathing, irregular patterns, motion, and an empty room.
- Built a Python pipeline for per-window signal processing, rate estimation, classification, and live replay.
- Tested how overlapping windows and feature selection influenced the apparent quality of the classifier. Re-evaluated with an entire recording held out and repeated feature selection inside each training fold.

## Results

The project used 23 recordings from one participant and one room. For 30-second windows, the rate estimator’s mean absolute error was **0.72 breaths/min** relative to the instructed pace across 126 windows from seven paced recordings. No reference respiration sensor was used. The full three-way classifier reached **0.49 macro-F1** in the held-out-recording evaluation.

![Macro-F1 under random window splits and held-out-recording evaluation](figures/leakage.png)

*The random split put overlapping windows on both sides of the evaluation. Holding out whole recordings lowered the reported scores and better represented performance on an unseen recording.*

![Breathing rate estimation error at paced rates for 15, 30, and 60 second windows](figures/bpm_error.png)

*Absolute error by paced rate and window duration. Shorter windows generally produced less stable estimates in this experiment.*
