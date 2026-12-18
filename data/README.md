# Replay sample

[`sample/synthetic_12bpm.txt.gz`](sample/synthetic_12bpm.txt.gz) is generated data. It models a 0.2 Hz amplitude modulation, equivalent to 12 cycles per minute, on 64 synthetic subcarriers for 44 seconds at 40 packets per second.

The sample was generated with NumPy's `default_rng(12)`. Each subcarrier has a random baseline amplitude, signed sinusoidal modulation, Gaussian noise, and a fixed random phase. Quantizing the resulting complex values produces interleaved integer I/Q pairs. The sample has relative timestamps starting at zero and contains no hardware identifiers.

Each decompressed line has this form:

```text
<seconds_since_start>,CSI_DATA,[I0,Q0,I1,Q1,...]
```

Replay accepts plain text as well as gzip-compressed text. Start with the default sample:

```bash
python -m csi_resp replay
```

The classifier operates on features from these synthetic packets. Only the simulated frequency is defined by construction. Its labels and rate estimates do not establish accuracy on a new person or room.
