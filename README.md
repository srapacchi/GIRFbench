# GIRFbench

Tools to measure the Gradient Impulse Response Function (GIRF) of an MRI scanner with Pulseq, estimate it from the raw data, and use it to correct non-Cartesian (e.g. spiral) k-space trajectories.

## Origin and credits

This repository is a fork of **[GIRFbench](https://github.com/mloecher/GIRFbench)** by **Michael Loecher**. The Pulseq sequence building blocks in `acquire/helpers/` (base sequence, excitation, chirp/blip/bipolar test waveforms, moment refocusing, field-camera trigger) and the original thin-slice and field-camera GIRF designs come from that project. Please credit the original repository when you use them.

**Charles Bétemps** (CRMBM, Marseille, France) fixed the GIRF calibration part of this fork.

## Purpose

The gradients a scanner actually plays out differ from the nominal ones: eddy currents, amplifier bandwidth and mechanical resonances act as a filter. For readouts such as spirals, this shifts and distorts the k-space trajectory and causes blurring and artefacts. To a good approximation the gradient chain is linear and time-invariant, so it is fully described by its impulse response (the GIRF). The GIRF has two parts:

- the **self-term** *h₁*, which gives the gradient actually produced on the same axis, and
- the **B0 cross-term** *h₀*, which gives the spatially uniform field shift each gradient axis induces.

This fork adds:

1. **Acquisition**: a set of 15 Pulseq chirp waveforms, played on each axis with polarities −/0/+ in 3 thin slices at ±40 mm. They fit within the amplitude and slew-rate limits of each scanner tested (Siemens MAGNETOM Free.Max 0.55 T, Vida Fit 3 T).
2. **Estimation**: an iterative estimator (`solve/iterative_girf.py`) that fits *h₁* and *h₀* directly to the measured phase. It models the noise, uses the exact nominal waveforms from the `.seq` file, chooses the regularisation by cross-validation and gives error bars. The direct (spectral-division) method is kept, with its bugs fixed, for comparison.
3. **Application**: `apply/GIRF.py` computes GIRF-corrected k-space trajectories for any Pulseq sequence, for use in a reconstruction pipeline.

On the Vida Fit, the iterative GIRF predicts the measured chirps 2–3× better than the direct one (in-sample). On both scanners, it has no badly predicted chirps and its spectra are 2–5× less noisy:

![Prediction error per chirp, ideal vs direct vs iterative GIRF](solve/compare_GIRF_prediction.png)

## Installation

Python ≥ 3.11. With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/srapacchi/GIRFbench.git
cd GIRFbench
uv venv --python 3.11
source .venv/bin/activate
uv pip install numpy scipy matplotlib tqdm pypulseq jupyterlab ipykernel \
    "twixtools @ git+https://github.com/pehses/twixtools@ff16a9c085a1f8f844d802fe4553466bf3052623"
```

`pip install ...` in a plain `python -m venv` works the same way. twixtools is installed from GitHub at a pinned commit of `main`; switch back to a PyPI version once a release newer than 0.24 is out. `requirements.txt` / `myrequirements.txt` are environment exports for reference; they are not meant to be installed directly.

## How to use

```
acquire/  build the Pulseq calibration sequence  ──►  scanner (.dat)
solve/    .dat + .seq  ──►  GIRF (.mat)
apply/    GIRF (.mat) + your .seq  ──►  corrected k-space trajectory
```

### 1. Acquire

Open `acquire/make_simple_phantom_girf.ipynb`. Set the limits your scanner can actually play out, then run it to write `girfCalibChirps_maxG<G>_maxS<S>_<N>av_3sl_<Nadc>pts.seq`:

```python
maxGrad = 40      # mT/m
maxSlew = 160     # mT/m/ms
Nadc, dwt_adc = 12000, 5e-6   # 60 ms readout; chirps last at most 40 ms
B0_T = 3.0
N_av = 4
```

Ready-made files are in `acquire/seqs/`. Run the sequence with the Pulseq interpreter on a phantom, with the `.seq` file name in the interpreter's free-text field. Copy the `.dat` file and its `.seq` file into `data/`.

### 2. Estimate the GIRF

Open `solve/get_GIRF_iterative.ipynb`, list the `.dat` files (one scanner per run) and run all cells. In a script it looks like this:

```python
import iterative_girf as ig   # from solve/

datasets = [ig.load_dataset('../data/meas_MID00024_FID26567_pulseq_girf40.dat', '../data/')]
res = ig.solve_girf(datasets)          # λ by 5-fold CV, then final fit + jackknife error bars
ig.save_girf(res, 'iterGIRF_VidaFit.mat', datasets)
```

`load_dataset` finds the matching `.seq` file in `data/` from the name stored in the twix header. The notebook plots the data quality, the cross-validation curve, the self-term and B0 term with ±2σ bands, and the impulse responses:

![Iterative GIRF, MAGNETOM Vida Fit](solve/girf_Vidafit40.png)

The saved `.mat` contains `girf` (3 × N), `freqs_Hz`, `ADC_dwt`, `girf_std`, `girf_b0`, the impulse responses `h_self` / `h_b0` and the fit diagnostics. `solve/get_GIRF_from_datNseq_corrected.ipynb` computes the direct (spectral-division) GIRF from the same data.

Don't combine datasets from different scanners. Above about 17 kHz the chirps carry little energy, and the GIRF is not reliable there.

### 3. Apply it to a trajectory

```python
import numpy as np
import pypulseq as pp
from apply import GIRF

seq = pp.Sequence(); seq.read('my_spiral.seq')

# Pulseq logical axes (gx=RO, gy=PE, gz=SL) -> physical gradient axes of the GIRF
R = GIRF.rotation_logical_to_device(mrd_header, patient_position)   # e.g. 'HFS'

k_girf, k_nominal = GIRF.calculate_kspace_girf(
    seq, 'solve/iterGIRF_VidaFit.mat', R,
    tRR=0.0,                    # extra timing correction [s], specific to the GIRF file
    spectrum_limits_khz=None,   # use the full iterative GIRF (a hard band edge causes ringing)
    kernel_ms=2.0,
    return_nominal=True,
)   # (3, n_adc) in cycles/m
```

The gradient waveforms of the whole sequence are convolved with the GIRF, so gradients from earlier TRs are included. The result is then integrated exactly from each excitation. To use a direct-method GIRF, which is noisy at high frequency, keep a band limit such as `spectrum_limits_khz=(0, 15)`.

## Acknowledgement

If you use this work, please acknowledge **GIRFbench** by Michael Loecher (https://github.com/mloecher/GIRFbench) and this fork by Stanislas Rapacchi (https://github.com/srapacchi/GIRFbench), including the GIRF calibration work of Charles Bétemps (CRMBM, Marseille).
