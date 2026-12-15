"""Iterative, noise-weighted GIRF estimation from thin-slice chirp acquisitions.

Measurement (per gradient axis ``a``, chirp ``w``, slice position ``z_s``)
--------------------------------------------------------------------------
The Pulseq calibration sequence plays every chirp with polarity -, 0 (off) and +
on 3 thin slices along the tested axis.  With ``S+`` / ``S-`` the complex coil
signals of the + / - acquisitions, the coil-combined product

    Z(t) = sum_c S+_c(t) conj(S-_c(t))

has a phase in which every polarity-independent term (B0 offset, receiver phase,
slice-select eddy currents...) cancels, and in which the odd terms double:

    psi(t) = angle Z(t) = 2 [ (h0 * k_w)(t) + z_s (h1 * k_w)(t) ] + c0 + c1 t

* ``k_w(t) = int_0^t g_w``: nominal k-space of chirp ``w`` [rad/m], computed
  exactly from the Pulseq waveform (``g_w = 2 pi G_w``, G in Hz/m)
* ``h1``: self-term impulse response (dimensionless taps, ideal = delta)
* ``h0``: B0 cross-term impulse response [m], i.e. rad/s of B0 per rad/s/m of
  gradient (x1e3 -> uT per mT/m)
* ``c0, c1``: per-series nuisance phase offset and drift (B0 drift between the
  + and - acquisitions)

Working on the phase directly (instead of its time derivative) avoids
amplifying noise in proportion to frequency.

Estimator
---------
Gauss-Newton on the wrapped phase residual, weighted by the per-sample phase
noise variance predicted from the measured signal and coil noise levels:

    min_h  sum_{w,s,t} W(t) |wrap(psi - model(h))|^2
           + lam * || D (h1 - delta) ||^2 + lam * || D h0 / z_ref ||^2

with ``D = diag(1 + |t_n| / tau)`` (keeps the impulse response short, i.e. the
spectrum smooth, and pulls frequencies the chirps do not excite towards the
ideal response).

* Each Gauss-Newton step unwraps only the *residual* with respect to the current
  model, which varies slowly and unwraps robustly; no raw phase is unwrapped.
* The weighted linear problem is solved by LSQR with FFT-based operators and a
  frequency-domain preconditioner (k = int g falls off ~1/f^2, which otherwise
  makes LSQR crawl).  Two Gauss-Newton steps are usually enough.
* Samples where the test gradient itself attenuates the signal (|S+||S-| < 0.5
  |S0|^2, intra-slice dephasing, typically at large k combined with background
  gradients) get zero weight: the slice-integrated phase is no longer z_s * k.
* ``lam`` is chosen by K-fold cross-validation over chirps (held-out chirps are
  predicted, never fitted).  The fold estimates give jackknife error bars, which,
  unlike the formal noise model, include the smooth shot-to-shot B0 fluctuations
  between the + and - acquisitions (reduced chi2 is therefore >> 1).

Optional: ``profile_orders`` adds per-slice odd powers of k to absorb a slice-profile
phase.  On the 2026 Vida Fit / Free.Max data it did not help, so it is off by default.

Typical use::

    import iterative_girf as ig
    d = ig.load_dataset('../data/meas_....dat', '../data/', name='vida')
    res = ig.solve_girf([d])                      # all 3 axes, lambda by CV
    ig.save_girf(res, 'iterGIRF_vida.mat', [d])   # readable by apply/GIRF.py

Only combine datasets acquired on the same scanner (same gradient chain).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
from scipy import fft as sfft
from scipy.io import savemat
from scipy.ndimage import uniform_filter1d
from scipy.sparse.linalg import LinearOperator, lsqr

GRAD_CHANNELS = ('gx', 'gy', 'gz')
# Sequence block layout of girfCalibChirps_*: loop order (avg, axis, wave, polarity, slice),
# 5 blocks per (polarity, slice): rf+slice-select, rephaser, test wave + ADC, spoiler, delay
BLOCKS_PER_ACQ = 5
TESTWAVE_BLOCK = 3  # 1-based block index of the first test-wave block
RF_BLOCK = 1
POL_NEG, POL_OFF, POL_POS = 0, 1, 2


# --------------------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------------------
@dataclass
class GirfData:
    """Coil-combined thin-slice data of one acquisition, ready for fitting.

    Arrays are indexed (axis, wave, slice, time).
    """

    name: str
    Z: np.ndarray            # complex, sum_c S+ conj(S-)
    var: np.ndarray          # predicted variance of angle(Z) [rad^2]
    k_nom: np.ndarray        # (wave, N + n_ext) nominal k-space [rad/m] on the ADC grid
    z: np.ndarray            # (axis, slice) slice positions [m]
    dt: float                # ADC dwell [s]
    t: np.ndarray            # (N,) ADC sample times from the test-wave block start [s]
    n_ext: int               # samples of k_nom beyond the readout (for acausal taps)
    atten: np.ndarray = field(repr=False, default=None)
    # (axis, wave, slice, time) sum_c|S+||S-| / sum_c|S0|^2: signal loss caused by the
    # test gradient itself (intra-slice dephasing); 1 = none
    sigma_coil: np.ndarray = field(repr=False, default=None)

    @property
    def N(self):
        return self.Z.shape[-1]


def _seq_path_from_twix(twix, seq_dir):
    full = twix[-1]['hdr']['MeasYaps']['sWipMemBlock'].get('tFree')
    return os.path.join(seq_dir, os.path.basename(full))


def _nominal_kspace(grad, t_eval, raster):
    """Exact integral of a Pulseq arbitrary gradient (piecewise linear between its
    knots, zero at both ends) evaluated at ``t_eval`` (times from block start).

    Returns k [rad/m] for a waveform in Hz/m.
    """
    tt = np.asarray(grad.tt, float)
    wf = np.asarray(grad.waveform, float)
    knots_t = np.concatenate([[0.0], tt, [grad.shape_dur]]) + grad.delay
    knots_g = np.concatenate([[grad.first], wf, [grad.last]])
    # cumulative trapezoid on the knots is exact for a piecewise-linear waveform
    k_knots = np.concatenate([[0.0], np.cumsum(np.diff(knots_t) * (knots_g[1:] + knots_g[:-1]) / 2)])
    k = np.interp(t_eval, knots_t, k_knots, left=0.0, right=k_knots[-1])
    # add the exact partial-segment contribution (np.interp of k is only linear)
    idx = np.clip(np.searchsorted(knots_t, t_eval, side='right') - 1, 0, len(knots_t) - 2)
    inside = (t_eval > knots_t[0]) & (t_eval < knots_t[-1])
    t0, t1 = knots_t[idx], knots_t[idx + 1]
    g0, g1 = knots_g[idx], knots_g[idx + 1]
    s = (t_eval - t0)
    slope = (g1 - g0) / np.maximum(t1 - t0, 1e-30)
    k_exact = k_knots[idx] + g0 * s + 0.5 * slope * s**2
    k = np.where(inside, k_exact, k)
    return 2 * np.pi * k


def load_dataset(dat_file, seq_dir, name=None, n_ext=200, adc_sample_offset=0.5,
                 noise_tail=4000, verbose=True):
    """Read a twix file and its Pulseq file, return a :class:`GirfData`.

    Parameters
    ----------
    dat_file : str
        Siemens raw data.
    seq_dir : str
        Folder containing the .seq file named in the twix header.
    n_ext : int
        Nominal k-space is extended by this many samples past the readout so that
        acausal taps (up to ``n_ext``) can be modelled.
    adc_sample_offset : float
        ADC sample k is taken at ``adc.delay + (k + adc_sample_offset) * dwell``.
        0.5 is the Pulseq convention.
    noise_tail : int
        Number of final samples of the gradient-off acquisitions used to estimate
        the per-coil noise level (signal has decayed there).
    """
    import pypulseq as pp
    import twixtools

    twix = twixtools.read_twix(dat_file, verbose=False)
    seq_file = _seq_path_from_twix(twix, seq_dir)
    seq = pp.Sequence()
    seq.read(seq_file)
    if verbose:
        print(f'{os.path.basename(dat_file)}  <-  {os.path.basename(seq_file)}')

    n_avg = int(seq.get_definition('Naverage'))
    n_waves = int(seq.get_definition('N_waves'))
    n_sl = int(seq.get_definition('Nslices'))
    n_adc = int(seq.get_definition('N_adc'))
    n_axes, n_pol = 3, 3

    mdbs = [m for m in twix[-1]['mdb'] if m.is_image_scan()]
    n_coil = mdbs[0].data.shape[0]
    raw = np.empty((len(mdbs), n_coil, n_adc), np.complex64)
    for i, m in enumerate(mdbs):
        raw[i] = m.data
    del mdbs, twix
    raw = raw.reshape(n_avg, n_axes, n_waves, n_pol, n_sl, n_coil, n_adc)

    # Per-coil noise: gradient-off acquisitions, late samples, first difference
    tail = raw[:, :, :, POL_OFF, :, :, -noise_tail:]
    sigma2 = (np.abs(np.diff(tail, axis=-1)) ** 2).mean(axis=(0, 1, 2, 3, 5)) / 2  # (coil,)

    sp = raw[:, :, :, POL_POS]
    sn = raw[:, :, :, POL_NEG]
    Z = (sp * np.conj(sn)).sum(axis=(0, -2)).astype(np.complex128)  # (axis, wave, slice, t)
    # linearised phase noise of angle(Z), smoothed magnitudes to limit noise bias
    pw = ((np.abs(sp) ** 2 + np.abs(sn) ** 2) * sigma2[:, None]).sum(axis=(0, -2))
    s0 = uniform_filter1d((np.abs(raw[:, :, :, POL_OFF]) ** 2).sum(axis=(0, -2)), 64, axis=-1)
    spn = uniform_filter1d((np.abs(sp) * np.abs(sn)).sum(axis=(0, -2)), 64, axis=-1)
    noise_floor = 2 * sigma2.sum() * n_avg  # E sum_c |n|^2 of the off reference
    atten = spn / np.maximum(s0 - noise_floor / 2, noise_floor)
    del raw, sp, sn
    pw = uniform_filter1d(pw, 64, axis=-1)
    zmag2 = uniform_filter1d(np.abs(Z), 64, axis=-1) ** 2
    var = 0.5 * pw / np.maximum(zmag2, 1e-30)

    # Geometry and nominal waveforms from the sequence
    adc = seq.get_block(TESTWAVE_BLOCK).adc
    dt = float(adc.dwell)
    t_ext = adc.delay + (np.arange(n_adc + n_ext) + adc_sample_offset) * dt
    per_axis = n_waves * n_pol * n_sl * BLOCKS_PER_ACQ
    per_wave = n_pol * n_sl * BLOCKS_PER_ACQ
    z = np.zeros((n_axes, n_sl))
    k_nom = np.zeros((n_axes, n_waves, n_adc + n_ext))
    for a, ch in enumerate(GRAD_CHANNELS):
        for s in range(n_sl):
            b = seq.get_block(RF_BLOCK + a * per_axis + s * BLOCKS_PER_ACQ)
            z[a, s] = b.rf.freq_offset / getattr(b, ch).amplitude
        for w in range(n_waves):
            b = seq.get_block(TESTWAVE_BLOCK + a * per_axis + w * per_wave + POL_POS * n_sl * BLOCKS_PER_ACQ)
            k_nom[a, w] = _nominal_kspace(getattr(b, ch), t_ext, seq.grad_raster_time)
    if not np.allclose(k_nom, k_nom[:1]):
        raise ValueError('Test waveforms differ between axes; per-axis k_nom not supported yet')

    return GirfData(
        name=name or os.path.splitext(os.path.basename(dat_file))[0],
        Z=Z, var=var, k_nom=k_nom[0], z=z, dt=dt, t=t_ext[:n_adc], n_ext=n_ext, atten=atten,
        sigma_coil=np.sqrt(sigma2),
    )


def valid_mask(var, max_phase_std=0.5):
    """Contiguous-prefix mask: keep samples until the (smoothed) phase noise std
    first exceeds ``max_phase_std`` [rad].  Signal decays monotonically, so later
    samples are mostly noise and their wrapped phase is non-Gaussian.
    """
    bad = var > max_phase_std ** 2
    first_bad = np.where(bad.any(-1), bad.argmax(-1), var.shape[-1])
    return np.arange(var.shape[-1]) < first_bad[..., None]


def masks_and_weights(model, max_phase_std=0.5, min_atten=0.5):
    """Per dataset: contiguous unwrap mask and sqrt of the sample weights.

    Weights are the inverse predicted phase variance, set to zero where the test
    gradient itself attenuates the signal below ``min_atten`` (intra-slice
    dephasing: the slice-integrated phase is then no longer z_s * k).
    """
    masks, sqrt_w = [], []
    for b in model.blocks:
        d = b['d']
        v = d.var[model.axis][b['w']]
        m = valid_mask(v, max_phase_std)
        keep = m
        if min_atten and d.atten is not None:
            keep = m & (d.atten[model.axis][b['w']] >= min_atten)
        masks.append(m)
        sqrt_w.append(np.where(keep, 1.0 / np.sqrt(np.maximum(v, 1e-12)), 0.0))
    return masks, sqrt_w


# --------------------------------------------------------------------------------------
# Forward model for one axis, all datasets
# --------------------------------------------------------------------------------------
class AxisModel:
    """Linear model psi = A x for one gradient axis, stacked over datasets.

    Unknown vector, shared part first, per-series part last::

        x = [ h0 / z_ref (L) | h1 (L) | profile (n_prof) | nuisance (2 per series) ]

    * kernel taps at lags n = -n_neg .. n_pos-1 (samples of dt); the B0 term is
      scaled by ``z_ref`` so that both kernels have comparable column norms
    * profile: per (dataset, slice) coefficients of odd powers of the nominal
      k-space, ``2 sum_j q_j (k / k_scale)^j``.  This models the phase of the
      slice-integrated signal for an asymmetric slice profile, an odd function of
      k that survives the +/- difference and grows when k reaches a sizeable
      fraction of 1/thickness.  ``k_scale = 2 pi / thickness``.
    * nuisance: per (dataset, wave, slice) phase offset and linear drift.
    """

    def __init__(self, datasets, axis, n_neg=20, n_pos=2000, z_ref=0.04, waves=None,
                 profile_orders=(), thickness=1e-3):
        self.axis = axis
        self.dt = datasets[0].dt
        if any(abs(d.dt - self.dt) > 1e-12 for d in datasets):
            raise ValueError('All datasets must share the same ADC dwell time')
        if n_neg > min(d.n_ext for d in datasets):
            raise ValueError('n_neg larger than the k-space extension of a dataset')
        self.n_neg, self.n_pos, self.L = n_neg, n_pos, n_neg + n_pos
        self.lags = np.arange(-n_neg, n_pos)
        self.z_ref = z_ref
        self.orders = tuple(profile_orders)
        self.thickness = thickness
        k_scale = 2 * np.pi / thickness

        self.blocks = []  # one per dataset
        n_series = 0
        n_prof = 0
        for d in datasets:
            w_idx = np.arange(d.k_nom.shape[0]) if waves is None else np.asarray(waves[d.name])
            N = d.N
            kx = d.k_nom[w_idx, :N + n_neg]
            nfft = sfft.next_fast_len(N + n_neg + self.L)
            ns = len(d.z[axis])
            kn = d.k_nom[w_idx, :N] / k_scale
            self.blocks.append(dict(
                d=d, w=w_idx, N=N, nfft=nfft, z=d.z[axis],
                K=sfft.rfft(kx, nfft, axis=-1),
                t=(d.t - d.t[0]) / (d.t[-1] - d.t[0]),  # normalised time for drift term
                off=n_series,
                poff=n_prof,
                B=np.stack([kn ** j for j in self.orders], 1) if self.orders else np.zeros((len(w_idx), 0, N)),
            ))
            n_series += len(w_idx) * ns
            n_prof += ns * len(self.orders)
        self.n_series = n_series
        self.n_prof = n_prof
        self.n_shared = 2 * self.L + n_prof
        self.n_x = self.n_shared + 2 * n_series

    # x layout helpers
    def split(self, x):
        L, S = self.L, self.n_shared
        return x[:L], x[L:2 * L], x[2 * L:S], x[S:].reshape(self.n_series, 2)

    def kernels(self, x):
        g0, h1, _, _ = self.split(x)
        return g0 * self.z_ref, h1

    def delta(self):
        x = np.zeros(self.n_x)
        x[self.L + self.n_neg] = 1.0
        return x

    def with_series(self, shared):
        """Full x from a shared-parameter vector (nuisance set to zero)."""
        return np.concatenate([shared[:self.n_shared], np.zeros(2 * self.n_series)])

    def forward(self, x):
        """Model phase psi, list of (wave, slice, N) arrays, one per dataset."""
        g0, h1, q, nu = self.split(x)
        no = len(self.orders)
        out = []
        for b in self.blocks:
            G0 = sfft.rfft(g0, b['nfft'])
            H1 = sfft.rfft(h1, b['nfft'])
            c0 = sfft.irfft(b['K'] * G0, b['nfft'], axis=-1)[:, self.n_neg:self.n_neg + b['N']]
            c1 = sfft.irfft(b['K'] * H1, b['nfft'], axis=-1)[:, self.n_neg:self.n_neg + b['N']]
            psi = 2 * (self.z_ref * c0[:, None] + b['z'][None, :, None] * c1[:, None])
            nw, ns = psi.shape[:2]
            if no:
                qb = q[b['poff']:b['poff'] + ns * no].reshape(ns, no)
                psi += 2 * np.einsum('sj,wjt->wst', qb, b['B'])
            nb = nu[b['off']:b['off'] + nw * ns].reshape(nw, ns, 2)
            psi += nb[..., :1] + nb[..., 1:] * b['t']
            out.append(psi)
        return out

    def adjoint(self, r_list):
        """A^T applied to residuals (same layout as :meth:`forward`)."""
        L = self.L
        no = len(self.orders)
        g0 = np.zeros(L)
        h1 = np.zeros(L)
        q = np.zeros(self.n_prof)
        nu = np.zeros((self.n_series, 2))
        for b, r in zip(self.blocks, r_list):
            nw, ns, N = r.shape
            r0 = 2 * self.z_ref * r.sum(1)                        # (wave, N)
            r1 = 2 * (b['z'][None, :, None] * r).sum(1)
            pad = np.zeros((2, nw, b['nfft']))
            pad[0, :, self.n_neg:self.n_neg + N] = r0
            pad[1, :, self.n_neg:self.n_neg + N] = r1
            R = sfft.rfft(pad, axis=-1)
            corr = sfft.irfft(R * np.conj(b['K'])[None], b['nfft'], axis=-1)[..., :L].sum(1)
            g0 += corr[0]
            h1 += corr[1]
            if no:
                q[b['poff']:b['poff'] + ns * no] = 2 * np.einsum('wst,wjt->sj', r, b['B']).ravel()
            nb = np.stack([r.sum(-1), (r * b['t']).sum(-1)], -1).reshape(-1, 2)
            nu[b['off']:b['off'] + nw * ns] = nb
        return np.concatenate([g0, h1, q, nu.ravel()])


# --------------------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------------------
@dataclass
class FitResult:
    axis: int
    x: np.ndarray
    model: AxisModel
    lam: float
    chi2_red: float
    n_iter: int
    history: list


def _residual(model, x, masks):
    """Unwrapped phase residual psi_meas - psi_model inside the masks."""
    res = []
    for b, psi, m in zip(model.blocks, model.forward(x), masks):
        Z = b['d'].Z[model.axis][b['w']]
        r = np.angle(Z * np.exp(-1j * psi))
        r = np.unwrap(np.where(m, r, 0.0), axis=-1)
        res.append(np.where(m, r, 0.0))
    return res


def _reg_diag(model, tau):
    return 1.0 + np.abs(model.lags) * model.dt / tau


def _preconditioner(model, sqrt_w, lam, D):
    """Right preconditioner for LSQR.

    Kernels: circulant filter with gain 1/sqrt(S(f) + lam <D^2>), where S(f) is the
    weighted power spectrum of the nominal k-space (k = int g falls off ~ 1/f^2, which
    makes the raw problem badly conditioned).  Nuisance columns: Jacobi scaling.
    """
    L = model.L
    fL = sfft.rfftfreq(L, model.dt)
    S0 = np.zeros(fL.size)
    S1 = np.zeros(fL.size)
    nu_scale = np.zeros((model.n_series, 2))
    q_scale = np.zeros(model.n_prof)
    for b, sw in zip(model.blocks, sqrt_w):
        fN = sfft.rfftfreq(b['nfft'], model.dt)
        P = np.array([np.interp(fL, fN, np.abs(K) ** 2) for K in b['K']])  # (wave, fL)
        w2 = (sw ** 2).mean(-1)                                            # (wave, slice)
        S0 += (w2.sum(1) @ P) * (2 * model.z_ref) ** 2
        S1 += ((w2 * (2 * b['z'][None]) ** 2).sum(1)) @ P
        nb = np.stack([(sw ** 2).sum(-1), (sw ** 2 * b['t'] ** 2).sum(-1)], -1).reshape(-1, 2)
        nu_scale[b['off']:b['off'] + nb.shape[0]] = nb
        if model.n_prof:
            q_scale[b['poff']:b['poff'] + sw.shape[1] * len(model.orders)] = \
                4 * np.einsum('wst,wjt->sj', sw ** 2, b['B'] ** 2).ravel()
    reg = lam * np.mean(D ** 2)
    p0 = 1 / np.sqrt(S0 + reg)
    p1 = 1 / np.sqrt(S1 + reg)
    nu_scale = 1 / np.sqrt(np.maximum(nu_scale.ravel(), 1e-30))
    q_scale = 1 / np.sqrt(np.maximum(q_scale, 1e-30))
    S = model.n_shared

    def apply(u):  # symmetric: P^T = P
        out = np.empty_like(u)
        out[:L] = sfft.irfft(p0 * sfft.rfft(u[:L]), L)
        out[L:2 * L] = sfft.irfft(p1 * sfft.rfft(u[L:2 * L]), L)
        out[2 * L:S] = q_scale * u[2 * L:S]
        out[S:] = nu_scale * u[S:]
        return out

    return apply


def _solve_step(model, x, res, sqrt_w, lam, D, x_ref, maxiter, tol):
    """One Gauss-Newton step: min ||sqrtW (A dx - r)||^2 + lam ||D (x + dx - x_ref)||^2,
    solved with preconditioned LSQR (dx = P du)."""
    L = model.L
    sizes = [r.size for r in res]
    shapes = [r.shape for r in res]
    n_data = sum(sizes)
    sl = np.sqrt(lam)
    P = _preconditioner(model, sqrt_w, lam, D)

    def mv(du):
        dx = P(du)
        y = model.forward(dx)
        data = np.concatenate([(sw * yy).ravel() for sw, yy in zip(sqrt_w, y)])
        reg = sl * np.concatenate([D * dx[:L], D * dx[L:2 * L]])
        return np.concatenate([data, reg])

    def rmv(v):
        parts, o = [], 0
        for sz, sh, sw in zip(sizes, shapes, sqrt_w):
            parts.append(sw * v[o:o + sz].reshape(sh))
            o += sz
        g = model.adjoint(parts)
        g[:L] += sl * D * v[n_data:n_data + L]
        g[L:2 * L] += sl * D * v[n_data + L:]
        return P(g)

    A = LinearOperator((n_data + 2 * L, model.n_x), matvec=mv, rmatvec=rmv, dtype=float)
    dev = x - x_ref
    rhs = np.concatenate(
        [np.concatenate([(sw * r).ravel() for sw, r in zip(sqrt_w, res)]),
         -sl * np.concatenate([D * dev[:L], D * dev[L:2 * L]])])
    out = lsqr(A, rhs, atol=tol, btol=tol, iter_lim=maxiter)
    return P(out[0]), out[2]


MODEL_KEYS = ('n_neg', 'n_pos', 'profile_orders', 'thickness')


def _model_kw(kw):
    return {k: kw[k] for k in MODEL_KEYS if k in kw}


def fit_axis(datasets, axis, lam=1e-3, tau=1e-3, n_neg=20, n_pos=2000, profile_orders=(),
             thickness=1e-3, max_phase_std=0.5, min_atten=0.5, n_gn=4, lsqr_iter=400, tol=1e-6, waves=None,
             x0=None, verbose=True):
    """Fit the self and B0 impulse responses of one gradient axis.

    ``lam`` is relative: it is multiplied by the mean diagonal of A^T W A (estimated)
    so that the same value behaves similarly across datasets and noise levels.
    ``waves``: optional {dataset name: wave indices} to fit a subset (cross-validation).
    """
    model = AxisModel(datasets, axis, n_neg=n_neg, n_pos=n_pos, waves=waves,
                      profile_orders=profile_orders, thickness=thickness)
    masks, sqrt_w = masks_and_weights(model, max_phase_std, min_atten)

    D = _reg_diag(model, tau)
    x_ref = model.delta()
    lam_abs = lam * _mean_normal_diag(model, sqrt_w)
    x = model.delta() if x0 is None else x0.copy()
    history = []
    for it in range(n_gn):
        res = _residual(model, x, masks)
        dx, n_lsqr = _solve_step(model, x, res, sqrt_w, lam_abs, D, x_ref, lsqr_iter, tol)
        x = x + dx
        step = np.linalg.norm(dx[:2 * model.L]) / max(np.linalg.norm(x[:2 * model.L]), 1e-30)  # kernels
        chi2 = _chi2(model, x, masks, sqrt_w)
        history.append(dict(step=step, chi2_red=chi2, lsqr_iter=n_lsqr))
        if verbose:
            print(f'  axis {"xyz"[axis]} GN {it}: rel. step {step:.2e}, reduced chi2 {chi2:.3f}, lsqr {n_lsqr}')
        if step < 1e-4:
            break
    return FitResult(axis, x, model, lam, history[-1]['chi2_red'], it + 1, history)


def _mean_normal_diag(model, sqrt_w, n_probe=4, seed=0):
    """Hutchinson estimate of mean(diag(A^T W A)) over the kernel unknowns."""
    rng = np.random.default_rng(seed)
    L = model.L
    acc = 0.0
    for _ in range(n_probe):
        v = np.zeros(model.n_x)
        v[:2 * L] = rng.choice([-1.0, 1.0], 2 * L)
        y = model.forward(v)
        acc += sum(np.sum((sw * yy) ** 2) for sw, yy in zip(sqrt_w, y))
    return acc / n_probe / (2 * L)


def _chi2(model, x, masks, sqrt_w):
    res = _residual(model, x, masks)
    n = sum((sw > 0).sum() for sw in sqrt_w)
    return sum(np.sum((sw * r) ** 2) for sw, r in zip(sqrt_w, res)) / max(n - model.n_x, 1)


def _nuisance_fit(model, x, masks, sqrt_w):
    """Refit only the per-series offsets/drifts for fixed kernels (held-out data)."""
    x = x.copy()
    x[model.n_shared:] = 0
    res = _residual(model, x, masks)
    nu = np.zeros((model.n_series, 2))
    for b, r, sw in zip(model.blocks, res, sqrt_w):
        nw, ns, _ = r.shape
        Bt = np.stack([np.ones_like(b['t']), b['t']], -1)
        for i in range(nw):
            for j in range(ns):
                w2 = sw[i, j] ** 2
                M = Bt.T @ (w2[:, None] * Bt)
                if np.linalg.cond(M) < 1e12:
                    nu[b['off'] + i * ns + j] = np.linalg.solve(M, Bt.T @ (w2 * r[i, j]))
    x[model.n_shared:] = nu.ravel()
    return x


def heldout_error(datasets, axis, fit, waves, max_phase_std=0.5, min_atten=0.5):
    """Weighted mean-square phase error of held-out chirps, predicted with ``fit``
    (only the per-series nuisance offset/drift is re-estimated)."""
    m = AxisModel(datasets, axis, n_neg=fit.model.n_neg, n_pos=fit.model.n_pos, waves=waves,
                  profile_orders=fit.model.orders, thickness=fit.model.thickness)
    masks, sqrt_w = masks_and_weights(m, max_phase_std, min_atten)
    x = m.with_series(fit.x)
    x = _nuisance_fit(m, x, masks, sqrt_w)
    res = _residual(m, x, masks)
    n = sum((sw > 0).sum() for sw in sqrt_w)
    return sum(np.sum((sw * r) ** 2) for sw, r in zip(sqrt_w, res)) / n


def _folds(datasets, k):
    """K folds over chirp index (the same chirp index is held out in every dataset)."""
    n_w = min(d.k_nom.shape[0] for d in datasets)
    idx = np.arange(n_w)
    out = []
    for f in range(k):
        test = idx[f::k]
        train = np.setdiff1d(idx, test)
        out.append(({d.name: train for d in datasets}, {d.name: test for d in datasets}))
    return out


def cross_validate(datasets, axis, lams, k=5, x0=None, n_gn_cv=2, verbose=True, **fit_kw):
    """K-fold (over chirps) CV error for each ``lam``; also returns the fold fits.

    Fold fits are warm-started from ``x0`` (e.g. a full-data fit) and use
    ``n_gn_cv`` Gauss-Newton steps, enough since the problem is nearly linear there.
    """
    folds = _folds(datasets, k)
    cv = np.zeros(len(lams))
    fold_fits = {}
    fit_kw = {**fit_kw, 'n_gn': n_gn_cv}
    for i, lam in enumerate(lams):
        errs = []
        for j, (train, test) in enumerate(folds):
            x_init = None
            if x0 is not None:
                m = AxisModel(datasets, axis, waves=train, **_model_kw(fit_kw))
                x_init = m.with_series(x0)
            f = fit_axis(datasets, axis, lam=lam, waves=train, x0=x_init, verbose=False, **fit_kw)
            errs.append(heldout_error(datasets, axis, f, test, fit_kw.get('max_phase_std', 0.5),
                                      fit_kw.get('min_atten', 0.5)))
            fold_fits[(i, j)] = f
        cv[i] = np.mean(errs)
        if verbose:
            print(f'  axis {"xyz"[axis]} lam {lam:.1e}: CV weighted MSE {cv[i]:.4f}')
    return cv, fold_fits


# --------------------------------------------------------------------------------------
# Frequency-domain outputs
# --------------------------------------------------------------------------------------
def kernels_to_spectrum(lags, h0, h1, dt, nfft, dwell_correction=True):
    """GIRF spectra on the fftshifted grid used by the notebook / apply/GIRF.py."""
    freqs = sfft.fftshift(sfft.fftfreq(nfft, dt))
    ph = np.exp(-2j * np.pi * np.outer(freqs, lags * dt))  # exact DTFT at the grid freqs
    H0 = ph @ h0
    H1 = ph @ h1
    if dwell_correction:
        # The ADC integrates over one dwell (Stich et al. 2020), as in the notebook
        s = np.sinc(freqs * dt)
        H0, H1 = H0 / s, H1 / s
    return freqs, H0, H1


def solve_girf(datasets, lams=(1e-8, 1e-7, 1e-6, 1e-5, 1e-4), k=5, nfft=None,
               dwell_correction=True, n_gn_cv=2, verbose=True, **fit_kw):
    """Full pipeline for the 3 axes: initial fit, lambda by CV, final fit, jackknife.

    Returns a dict with spectra (fftshifted), impulse responses and diagnostics.
    """
    nfft = nfft or datasets[0].N
    dt = datasets[0].dt
    out = dict(freqs_Hz=None, girf=[], girf_b0=[], girf_std=[], girf_b0_std=[],
               h1=[], h0=[], lags_s=None, lam=[], cv=[], chi2_red=[], lams=np.array(lams))
    for axis in range(3):
        if verbose:
            print(f'Axis {"xyz"[axis]}: initial fit')
        lam_init = lams[len(lams) // 2]
        f0 = fit_axis(datasets, axis, lam=lam_init, verbose=verbose, **fit_kw)
        cv, fold_fits = cross_validate(datasets, axis, lams, k=k, x0=f0.x, n_gn_cv=n_gn_cv,
                                       verbose=verbose, **fit_kw)
        i_best = int(np.argmin(cv))
        lam = lams[i_best]
        if verbose:
            print(f'Axis {"xyz"[axis]}: final fit, lam = {lam:.1e}')
        f = fit_axis(datasets, axis, lam=lam, x0=f0.x, verbose=verbose, **fit_kw)
        h0, h1 = f.model.kernels(f.x)
        freqs, H0, H1 = kernels_to_spectrum(f.model.lags, h0, h1, dt, nfft, dwell_correction)
        # jackknife (delete-a-fold) standard error of the spectra
        H0k, H1k = [], []
        for j in range(k):
            ff = fold_fits[(i_best, j)]
            a0, a1 = ff.model.kernels(ff.x)
            _, b0, b1 = kernels_to_spectrum(ff.model.lags, a0, a1, dt, nfft, dwell_correction)
            H0k.append(b0)
            H1k.append(b1)
        H0k, H1k = np.array(H0k), np.array(H1k)
        jk = lambda Hk: np.sqrt((k - 1) / k * np.sum(np.abs(Hk - Hk.mean(0)) ** 2, axis=0))
        out['freqs_Hz'] = freqs
        out['lags_s'] = f.model.lags * dt
        out['girf'].append(H1)
        out['girf_b0'].append(H0)
        out['girf_std'].append(jk(H1k))
        out['girf_b0_std'].append(jk(H0k))
        out['h1'].append(h1)
        out['h0'].append(h0)
        out['lam'].append(lam)
        out['cv'].append(cv)
        out['chi2_red'].append(f.chi2_red)
        out.setdefault('fits', []).append(f)
    for key in ('girf', 'girf_b0', 'girf_std', 'girf_b0_std', 'h1', 'h0', 'lam', 'cv', 'chi2_red'):
        out[key] = np.array(out[key])
    out['ADC_dwt'] = dt
    return out


def save_girf(result, filename, datasets=()):
    """Save in the format read by apply/GIRF.py (``girf`` 3 x N, ``freqs_Hz``,
    ``ADC_dwt``), plus the B0 cross-term (``girf_b0`` [m] = 1e-3 uT/(mT/m)),
    jackknife errors and the impulse responses."""
    savemat(filename, {
        'freqs_Hz': result['freqs_Hz'],
        'girf': result['girf'],
        'girf_std': result['girf_std'],
        'girf_b0': result['girf_b0'],
        'girf_b0_std': result['girf_b0_std'],
        'h_self': result['h1'],
        'h_b0': result['h0'],
        'h_lags_s': result['lags_s'],
        'ADC_dwt': result['ADC_dwt'],
        'lambda': result['lam'],
        'chi2_red': result['chi2_red'],
        'datasets': np.array([d.name for d in datasets], dtype=object),
        'method': 'iterative_girf: weighted Gauss-Newton phase fit, CV-selected Tikhonov',
    }, do_compression=True)
