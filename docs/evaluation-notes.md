# Evaluation notes

The revised course report documents the hardware and reflects the second evaluation of the recorded experiment. It replaced an earlier grouped cross-validation setup with leave-one-recording-out evaluation. The revised protocol repeats feature selection inside each training fold and computes confidence intervals by resampling recordings.

| Evidence | How to use it |
| --- | --- |
| [Protocol comparison](../figures/leakage.png) | Shows the effect of overlapping windows and feature selection on reported classifier scores. |
| [Rate estimation error](../figures/bpm_error.png) | Shows how error changed with the instructed rate and window length. |
| [Recorded metrics](../results/metrics.json) | Gives full precision, confidence intervals, class counts, and protocol settings. |
| [Per-recording accuracy](../results/per_recording_accuracy.csv) | Shows variation hidden by an overall average, including errors on some empty-room and motion recordings. |

The revised report lists stage-two nested macro-F1 as 0.64. The stored metric is approximately 0.63454. Use the stored value for comparisons that require precision. The course presentation predates the revised analysis. The figures and result files here follow the revised experiment.

The replay sample is synthetic, so replay output is a demonstration of the pipeline. The recorded results were computed separately on the original experiment.
