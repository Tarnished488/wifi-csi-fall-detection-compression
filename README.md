# FallDar: Selective CSI Refinement Feasibility Study

A preliminary experiment for *Selective CSI Refinement for Bandwidth-Efficient Wi-Fi Fall Detection*. It checks whether additional CSI can correct fall misses caused by strong compression.

## Why FallDar

| Requirement | FallDar | CSI-Bench (Kaggle fall subset) |
| --- | --- | --- |
| Complex CSI (phase), needed to simulate what an edge device transmits | Yes, 30 subcarriers x 3 antennas | No, amplitude only |
| Continuous recordings / timestamps, needed for online refinement | Yes, raw `.dat` files | No, fixed segments |
| Fall labels | 606 fall / 1,049 non-fall, 6 fall categories (24 sub-categories) | Binary only; 6,700 sessions (2,770 fall) |
| Recording IDs for leakage-free splits | Yes, from file names | Not available |

FallDar is the primary dataset. It covers three indoor scenarios (living room, dining room and balcony), but only three volunteers and one medical dummy, so its test set is small. CSI-Bench is kept as a secondary benchmark for generalisation.

## What the code does to the data

1. **Load**: reads the 1,655 labelled windows in `denoisemat/` directly from `FallDar.zip`. Each window is complex CSI of shape (2000 packets, 30 subcarriers, 3 antennas).
2. **Downsample**: averages every 4 packets, giving 500 time steps.
3. **Compress**: applies a 2-D DCT (time x subcarrier) to the real and imaginary parts and keeps only a low-frequency block. Eight rates are tested, from 1x to 114x. The blocks are nested, so refinement only sends the missing coefficients.
4. **Features**: takes the amplitude of the reconstructed CSI, removes each stream's static mean, and normalises each window.
5. **Split**: groups windows by recording, so windows cut from the same recording never appear in both training and test sets. Results are averaged over 3 random splits.
6. **Evaluate** with a small 1-D CNN:
   - **Fixed-rate**: one model per compression rate.
   - **Oracle refinement**: misclassified windows are refined to a higher rate (upper bound; needs the true label, so not deployable).
   - **Confidence-triggered refinement** (deployable): a window is refined to full CSI when the edge model's fall probability is within δ of 0.5. δ is chosen on the validation set as the smallest band whose recall matches the full-rate model, then reported once on the test set.
   - **Same-rate control**: a second model at the same rate, to separate the information gain from the ensemble effect.

## Key results

![Rate vs recall](falldar_results/rate_vs_recall.png)

**Oracle upper bound.** At 114x compression, fall recall drops from 0.956 to 0.860. Refining only the misclassified 11% of windows to full CSI restores it to 0.992, at about 12% of the full transmission. The same-rate control reaches 0.931, so +0.061 recall comes from the extra CSI itself.

**Deployable trigger.** Without labels, uncertainty catches only some of the misses, because many missed falls are predicted confidently as non-fall.

| Base CR | δ (validation) | Windows refined | Avg. rate | Recall: fixed → trigger | Same-rate control | False alarms: fixed → trigger |
|---|---|---|---|---|---|---|
| 114x | 0.49 | 45% | 0.46 | 0.860 → 0.964 | 0.906 | 19.3 → 10.0 |
| 60x | 0.30 | 20% | 0.22 | 0.898 → 0.956 | 0.893 | 21.0 → 17.7 |
| 15x | 0.13 | 4.5% | 0.11 | 0.928 → 0.948 | 0.939 | 16.7 → 13.3 |
| 34x | 0.10 | 1.2% | 0.04 | 0.942 → 0.945 | 0.942 | 14.3 → 13.0 |

- The trigger matches full-CSI recall (0.956) at **22% of the full transmission** (60x base), and reaches 0.948 at 11% (15x base). The oracle needs about 12%, so the deployable trigger costs roughly twice as much bandwidth. It also cuts false alarms.
- At 114x, the validation step picks the widest band, which refines almost half the windows. Strong compression leaves the edge model too unsure to be selective, so a moderate base rate (15x–60x) is the better operating point.
- The gain over the same-rate control (+0.058 recall at 114x) matches the oracle's +0.061, so the improvement comes from the extra CSI and not just from adding a second model.
- **Caveat:** the test split has about 120 falls, so 0.01 recall is about one fall, and the seed-to-seed standard deviation is 0.01–0.03. The validation set is also small, which makes the choice of δ noisy (e.g. 34x picks a band that is too narrow).

Full sweeps are in `falldar_results/confidence.csv`. The validation-selected results are in `confidence_summary.csv`.

## Run

```bash
pip install numpy scipy scikit-learn torch pandas matplotlib
python falldar_feasibility.py            # first run builds falldar_cache.npz from FallDar.zip
python -m pytest -q test_trigger.py     # unit tests for the trigger and δ selection
```

