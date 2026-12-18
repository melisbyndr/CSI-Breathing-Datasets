# Contactless Respiration Sensing with Wi-Fi CSI

An experimental respiration-sensing system built with two ESP32-S3 boards. It estimates breathing rate from Wi-Fi channel state information (CSI) and uses two logistic classifiers to detect respiration and distinguish regular from irregular patterns. The project began as a senior course project at Istanbul Technical University.

[Read the three-page research brief](docs/csi-research-brief.pdf)

## Run the replay demo

The included sample simulates a 12 breaths/min signal over 44 seconds. It contains 1,760 packets at 40 Hz and 64 subcarriers per packet. The recorded experiments used 192 subcarriers. Replay uses a compact gzip-compressed sample and the original fitted model exported as numerical parameters. No ESP32, network connection, or raw participant recording is required once the dependencies are installed.

Use Python 3.12. On Windows PowerShell:

```powershell
git clone https://github.com/melisbyndr/CSI-Breathing-Datasets.git
cd CSI-Breathing-Datasets
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m csi_resp replay
.\.venv\Scripts\python.exe -m pytest -q
```

On macOS or Linux:

```bash
git clone https://github.com/melisbyndr/CSI-Breathing-Datasets.git
cd CSI-Breathing-Datasets
python3.12 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m csi_resp replay
.venv/bin/python -m pytest -q
```

### Reading the output

![Verified replay output showing the final three windows at 12.0 BPM and classified as irregular](figures/replay-output.png)

- **BPM** estimates the dominant frequency in the breathing band. The final three windows reach the simulated target of 12.0 BPM.
- **Irregular** is a separate classifier output. The classifier assigns this label to the later windows although the synthetic signal's rate is constant. The replay exercises the classifier on a different kind of input from its training recordings.

See the [sample format and provenance](data/README.md) for details.

## My contribution

- Configured the ESP32-S3 transmitter and receiver, collected labelled CSI recordings, and implemented parsing, window-level feature extraction, rate estimation, and a live monitor.
- Trained the two-stage classifier and compared evaluation protocols. Randomly splitting overlapping windows inflated macro-F1. Holding out whole recordings and selecting features inside each training fold produced a more realistic estimate on this dataset.
- Documented where the system struggled, including body motion and variation across empty-room recordings.

## Recorded results

The evaluation contains 23 recordings from one participant and one room. The rate reference is the instructed breathing pace. No synchronized respiratory sensor was used.

| Task | Result | Evaluation |
| --- | ---: | --- |
| Rate estimation | 0.72 breaths/min mean absolute error | 126 overlapping 30-second windows from seven paced recordings |
| Respiration detection | 0.633 macro-F1 | Leave-one-recording-out with feature selection inside each fold |
| Regular vs. irregular breathing | 0.635 macro-F1 | Leave-one-recording-out with feature selection inside each fold |
| Full three-way decision | 0.49 macro-F1 | Leave-one-recording-out |

![Macro-F1 under random splits and held-out-recording evaluation](figures/leakage.png)

*Random splits placed overlapping windows on both sides of the evaluation. Held-out-recording estimates include recording-level confidence intervals.*

![Rate estimation error by paced rate for 15, 30 and 60 second windows](figures/bpm_error.png)

*The 30-second windows reduced average rate error compared with the 15-second windows, at the cost of a longer observation period.*

## Report and result files

- [Revised course report](docs/CSI_Paper_v22.docx) covers the hardware, feature extraction, classifiers, and experiments.
- [Evaluation notes](docs/evaluation-notes.md) describe the revisions and how to read the results.
- [Recorded metrics](results/metrics.json) and [accuracy by held-out recording](results/per_recording_accuracy.csv) provide the measured values behind the case study.

The scope is a single-participant engineering study. Full reevaluation and training require the original recordings. The included model and synthetic sample support local replay.
