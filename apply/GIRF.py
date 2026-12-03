import numpy as np
from scipy.io import loadmat
import time
from scipy.signal.windows import hann
from scipy.fft import fft, fftshift, ifft, ifftshift
import pathlib

def _load_girf_calibration(girf_file):
    """Load a GIRF response and its sampling interval from a MATLAB file."""
    girf_data = loadmat(girf_file)

    if all(axis in girf_data for axis in ('GIRFx', 'GIRFy', 'GIRFz')):
        responses = [np.asarray(girf_data[axis]).squeeze() for axis in ('GIRFx', 'GIRFy', 'GIRFz')]
        if any(response.ndim != 1 for response in responses):
            raise ValueError("Siemens GIRF responses must be one-dimensional arrays")
        if len({response.size for response in responses}) != 1:
            raise ValueError("Siemens GIRF responses must have the same length")
        if 'dDW_us' not in girf_data:
            raise ValueError("The Siemens GIRF file must contain 'dDW_us'")

        girf = np.column_stack(responses)
        dt_girf = float(np.asarray(girf_data['dDW_us']).squeeze()) * 1e-6
    elif 'GIRF' in girf_data:
        girf = np.asarray(girf_data['GIRF'])
        dt_girf = 10e-6
    elif 'girf' in girf_data:
        girf = np.asarray(girf_data['girf'])
        if girf.ndim != 2:
            raise ValueError("The 'girf' variable must be a two-dimensional array")
        if girf.shape[0] == 3:
            girf = girf.T

        if 'ADC_dwt' in girf_data:
            dt_girf = float(np.asarray(girf_data['ADC_dwt']).squeeze())
        elif 'freqs_Hz' in girf_data:
            freqs = np.asarray(girf_data['freqs_Hz']).squeeze()
            dt_girf = 1.0 / (girf.shape[0] * abs(float(np.mean(np.diff(freqs)))))
        else:
            raise ValueError("The new GIRF file must contain 'ADC_dwt' or 'freqs_Hz'")
    else:
        raise KeyError("GIRF file must contain either 'GIRF' or 'girf'")

    if girf.shape[1] != 3:
        raise ValueError(f'GIRF response must have three axes, got shape {girf.shape}')
    if not np.isfinite(dt_girf) or dt_girf <= 0:
        raise ValueError(f'Invalid GIRF sampling interval: {dt_girf}')

    return girf.astype(np.complex128, copy=False), dt_girf

def apply_GIRF(
    gradients_nominal: np.ndarray,
    dt: float,
    R: np.ndarray,
    girf_file: str | None = None,
    tRR: float | np.ndarray = 0,
    use_hanning: bool = True,
    spectrum_limits_khz: tuple[float, float] | None = None,
):
    """
    GIRF correction. 
    
    Parameters:
    -----------
        gradients_nominal: Nominal gradient waveforms (samples, interleaves, axes)
        dt: Sampling time interval [s]
        R: Rotation matrix (3x3) or dict containing 'R' key
        girf_file: Path to GIRF calibration file (optional)
        tRR: Receiver-related delay [s], scalar or one value per axis
            (default: 0)
        use_hanning: Apply Hanning windows during GIRF processing (default: True)
        spectrum_limits_khz: Optional inclusive frequency band [kHz] where the
            GIRF correction is applied. Frequencies outside the band pass
            through unchanged (default: None, apply over the full spectrum).
    
    Returns:
    -----------
        kPred: Predicted k-space trajectory
        GPred: Predicted gradient waveforms
    """
    # Handle "nasty" co-opting of R-variable to include field info.
    if isinstance(R, dict):
        R = R['R']

    if spectrum_limits_khz is not None:
        spectrum_limits_khz = np.asarray(spectrum_limits_khz, dtype=float)
        if (
            spectrum_limits_khz.shape != (2,)
            or not np.all(np.isfinite(spectrum_limits_khz))
            or spectrum_limits_khz[0] > spectrum_limits_khz[1]
        ):
            raise ValueError(
                'spectrum_limits_khz must be a finite (lower, upper) pair'
            )

    # If no path is given assume our scanner for backwards compatibility.
    if girf_file is None:
        girf_file = str(pathlib.Path(__file__).parent / 'GIRF_20200221_Duyn_method_coil2.mat')

    try:
        GIRF, dtGIRF = _load_girf_calibration(girf_file)
        print(f'Using {girf_file}')
    except FileNotFoundError:
        print("Couldn't find the GIRF file, using ones..")
        GIRF = np.ones((3800, 3), dtype=np.complex128)
        dtGIRF = 10e-6
    dtSim = dt 
    l_GIRF = GIRF.shape[0]
    samples, interleaves, gs = gradients_nominal.shape

    # If readout is real long, need to pad the GIRF measurement
    if samples * dt > dtGIRF * l_GIRF:
        print('readout length > 38ms, zero-padding GIRF')
        pad_factor = 1.5 * (samples * dt) / (dtGIRF * l_GIRF)
        new_GIRF = np.zeros((round(l_GIRF * pad_factor), 3))

        # Vectorized: Process all 3 axes at once
        fft_GIRF = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(GIRF, axes=0), axis=0), axes=0)
        zeropad = round(abs((l_GIRF - len(new_GIRF)) / 2))
        temp = np.zeros((len(new_GIRF), 3))
        
        if use_hanning:
            # Smoothing of padding
            H_size = 200
            H = hann(H_size)
            fft_GIRF[:H_size//2, :] *= H[:H_size//2, np.newaxis]
            fft_GIRF[-(H_size//2 - 1):, :] *= H[H_size//2 + 1:, np.newaxis]
        
        temp[zeropad:zeropad + l_GIRF, :] = fft_GIRF
        new_GIRF = np.fft.fftshift(np.fft.fft(np.fft.ifftshift(temp, axes=0), axis=0), axes=0)

        GIRF = new_GIRF

    if tRR is None:
        tRR = 0
    tRR = np.asarray(tRR, dtype=float).squeeze()
    if tRR.ndim == 0:
        tRR = np.full(3, float(tRR))
    elif tRR.shape != (3,):
        raise ValueError('tRR must be a scalar or a 3-element delay vector')
    if not np.all(np.isfinite(tRR)):
        raise ValueError('tRR must contain only finite values')

    ADCshift =  tRR  #  0.5 * dt + 0.85e-6 + NCO Clock shift, one per axis

    GPred = np.zeros((samples, 3, interleaves), dtype=float)

    start = time.perf_counter()

    N = gradients_nominal.shape[0]
    BW = 1 / dt
    L1 = round(dtGIRF * l_GIRF / dtSim)
    dw = 1 / (L1 * dtSim)
    L2 = round(BW / dw)

    hanning400 = hann(400) if use_hanning else np.ones(400)

    index_range1 = np.arange(-np.floor(N/2), np.ceil(N/2), dtype=int) + int(np.floor(L1/2)) + 1
    index_range2 = np.arange(-np.floor(l_GIRF/2), np.ceil(l_GIRF/2), dtype=int) + int(np.floor(L1/2)) + 1
    index_range3 = np.arange(-np.floor(samples/2), np.ceil(samples/2), dtype=int) + int(np.floor(L2/2)) + 1

    w = np.arange(-np.floor(L1/2), np.ceil(L1/2)) * dw
    
    # Vectorized approach: Prepare all gradients
    G0_all = gradients_nominal.copy()  # (samples, interleaves, gs)
    
    if G0_all.shape[-1] == 2:
        # Pad to 3 axes for all interleaves at once
        G0_all = np.concatenate((G0_all, np.zeros((gradients_nominal.shape[0], interleaves, 1))), axis=2)
    
    # Apply rotation to all interleaves at once using einsum for efficiency
    # G0_all is (samples, interleaves, 3), R is (3, 3)
    # Result should be (samples, interleaves, 3)
    G0_rotated = np.einsum('ij,klj->kli', R, G0_all)
    
    # Pre-compute GIRF1 for all axes (same for all interleaves)
    GIRF1_all = np.zeros((L1, 3), dtype=np.complex64)
    
    if dt > dtGIRF:
        girf_start = round((l_GIRF - L1) / 2)
        GIRF1_all = GIRF[girf_start:girf_start + L1, :]
        if use_hanning:
            temp = hann(10)
            GIRF1_all[0, :] = 0
            GIRF1_all[-1, :] = 0
            GIRF1_all[1:round(len(temp)/2) + 1, :] *= temp[:round(len(temp)/2), np.newaxis]
            GIRF1_all[-round(len(temp)/2):-1, :] *= temp[round(len(temp)/2) + 1:, np.newaxis]
    else:
        girf_start = (L1 - l_GIRF) // 2
        GIRF1_all[girf_start : girf_start + l_GIRF, :] = GIRF
    
    # Precompute phase shift term
    phase_shift = np.exp(1j * 2 * np.pi * w[:, np.newaxis] * ADCshift[np.newaxis, :])
    
    # ========================================================================
    # OPTIMIZED VECTORIZED: Process all 3 axes at once per interleave
    # ========================================================================
    # This approach vectorizes over the 3 axes (the tight inner loop)
    # but keeps the interleave loop to avoid large memory allocations
    # and 3D FFT overhead which can be slower than multiple 2D FFTs
    
    # Pre-allocate output to avoid repeated allocation
    GPred = np.zeros((samples, 3, interleaves), dtype=float)
    
    # Process each interleave with all 3 axes vectorized
    for interleave_idx in range(interleaves):
        # Get rotated gradients for this interleave: (samples, 3)
        G0 = G0_rotated[:, interleave_idx, :]
        
        # Prepare gradient array for all 3 axes: (L1, 3)
        G_all = np.zeros((L1, 3))
        G_all[index_range1, :] = G0
        
        # Make waveforms periodic for all axes simultaneously
        # Broadcasting: (3,) * (200,) -> (200, 3)
        H = G_all[index_range1[-1], :] * hanning400[:, np.newaxis]
        end_indices = index_range1[-1] + np.arange(1, len(hanning400)//2 + 1)
        G_all[end_indices, :] = H[len(hanning400)//2:, :]
        
        # FFT for all 3 axes at once: (L1, 3)
        I_all = fftshift(fft(ifftshift(G_all, axes=0), axis=0), axes=0)
        
        # Apply GIRF and phase shift to all axes. Outside an optional band,
        # use an identity transfer function so the nominal spectrum passes through.
        correction_transfer = GIRF1_all * phase_shift
        if spectrum_limits_khz is not None:
            correction_band = (
                (np.abs(w) >= spectrum_limits_khz[0] * 1e3)
                & (np.abs(w) <= spectrum_limits_khz[1] * 1e3)
            )
            correction_transfer = np.where(
                correction_band[:, np.newaxis],
                correction_transfer,
                1.0,
            )
        P_all = I_all * correction_transfer
        
        # Prepare for inverse FFT: (L2, 3)
        PredGrad_all = np.zeros((L2, 3), dtype=np.complex64)
        zeropad = round(abs((L1 - L2) / 2))
        PredGrad_all[zeropad:zeropad + L1, :] = P_all
        
        # Inverse FFT for all axes: (L2, 3)
        PredGrad_all = fftshift(ifft(ifftshift(PredGrad_all, axes=0), axis=0), axes=0)
        PredGrad_all = np.real(PredGrad_all)
        
        # Extract and rotate: (samples, 3)
        Predicted = PredGrad_all[index_range3, :]
        
        # Apply inverse rotation and store
        GPred[:, :, interleave_idx] = np.dot(Predicted, R)

    # Pulseq gradients are expressed in Hz/m, so their time integral is
    # the k-space position in cycles/m. Integrate with the trapezoid rule and
    # k = 0 at the first sample: a plain cumsum (right Riemann sum) evaluates
    # k half a sample late, i.e. it advances the trajectory by dt/2.
    kPred = np.zeros_like(GPred)
    kPred[1:] = np.cumsum(0.5 * (GPred[1:] + GPred[:-1]), axis=0) * dt

    kPred = np.transpose(kPred, (0, 2, 1))
    GPred = np.transpose(GPred, (0, 2, 1))

    end = time.perf_counter()
    print(f"Elapsed time during GIRF apply: {end-start} secs.")
    
    return kPred, GPred


def apply_GIRF_bandlimited(
    gradients_nominal: np.ndarray,
    dt: float,
    R: np.ndarray,
    spectrum_limits_khz: tuple[float, float],
    girf_file: str | None = None,
    tRR: float | np.ndarray = 0,
    use_hanning: bool = True,
):
    """Apply GIRF correction only within an inclusive frequency band.

    Parameters are the same as :func:`apply_GIRF`, with
    ``spectrum_limits_khz`` specified as ``(lower_kHz, upper_kHz)``.
    Frequencies outside this band retain the nominal gradient spectrum.
    """
    return apply_GIRF(
        gradients_nominal,
        dt,
        R,
        girf_file=girf_file,
        tRR=tRR,
        use_hanning=use_hanning,
        spectrum_limits_khz=spectrum_limits_khz,
    )

def girf_transfer(
    girf: np.ndarray,
    dt_girf: float,
    freqs: np.ndarray,
    spectrum_limits_khz: tuple[float, float] | None = None,
    tRR: float | np.ndarray = 0,
) -> np.ndarray:
    """Evaluate a GIRF (fftshifted, ``(n, 3)``) on arbitrary frequencies.

    The real and imaginary parts are interpolated linearly on ``|f|`` and the
    negative frequencies are conjugated, so the result is Hermitian and the
    filtered gradient stays real. Above the GIRF bandwidth, and outside the
    optional ``spectrum_limits_khz`` band, the transfer function is 1.

    ``tRR`` [s] (scalar or one value per physical axis) multiplies the
    transfer function by ``exp(+i 2 pi f tRR)``: the predicted gradient is
    advanced by ``tRR``, i.e. a positive ``tRR`` compensates an ADC that samples
    ``tRR`` late with respect to the gradients (same sign convention as the
    ``trajectory_delay`` of ``seq.calculate_kspace``).
    """
    freqs = np.asarray(freqs, dtype=float)
    f_girf = np.fft.fftshift(np.fft.fftfreq(girf.shape[0], dt_girf))
    f_abs = np.abs(freqs)
    inside = f_abs <= f_girf.max()
    if spectrum_limits_khz is not None:
        lo, hi = np.asarray(spectrum_limits_khz, dtype=float) * 1e3
        inside &= (f_abs >= lo) & (f_abs <= hi)

    transfer = np.ones((freqs.size, 3), dtype=np.complex128)
    for axis in range(3):
        value = (np.interp(f_abs, f_girf, girf[:, axis].real)
                 + 1j * np.interp(f_abs, f_girf, girf[:, axis].imag))
        value = np.where(freqs < 0, np.conj(value), value)
        transfer[inside, axis] = value[inside]

    tRR = _axis_delays(tRR)
    return transfer * np.exp(2j * np.pi * freqs[:, None] * tRR[None, :])


def _axis_delays(tRR) -> np.ndarray:
    tRR = np.asarray(0 if tRR is None else tRR, dtype=float).squeeze()
    if tRR.ndim == 0:
        tRR = np.full(3, float(tRR))
    if tRR.shape != (3,) or not np.all(np.isfinite(tRR)):
        raise ValueError('tRR must be a finite scalar or a 3-element delay vector [s]')
    return tRR


def girf_kernel(
    girf: np.ndarray,
    dt_girf: float,
    dt: float,
    spectrum_limits_khz: tuple[float, float] | None = None,
    tRR: float | np.ndarray = 0,
    kernel_ms: float | None = 2.0,
) -> tuple[np.ndarray, int]:
    """Real FIR impulse response ``(n_taps, 3)`` of the GIRF sampled at ``dt``.

    The impulse response is computed over the GIRF measurement window
    (``1 / df``). A measured GIRF carries a noise floor that, in the time
    domain, spreads over that whole window (about 1e-4 per tap for the
    Free.Max calibrations); convolved with the long gradient history of a
    steady-state sequence it adds trajectory errors of several pixels that
    have nothing to do with the hardware. With ``kernel_ms`` the response is
    multiplied by a Tukey window that is flat over ``|t| < kernel_ms / 2``
    and reaches zero at ``|t| = kernel_ms`` (i.e. the GIRF is smoothed over
    ~1/kernel_ms in frequency), and the static gain is restored to the
    measured GIRF value at 0 Hz. ``None`` keeps the full window.

    Returns the kernel and the index of its zero lag.
    """
    df = 1.0 / (girf.shape[0] * dt_girf)
    n_taps = int(round(1.0 / (df * dt)))
    n_taps += n_taps % 2
    freqs = np.fft.fftfreq(n_taps, dt)
    transfer = girf_transfer(girf, dt_girf, freqs, spectrum_limits_khz, tRR)
    kernel = np.fft.fftshift(np.real(np.fft.ifft(transfer, axis=0)), axes=0)
    zero_lag = n_taps // 2
    if kernel_ms is not None:
        half = 1e-3 * float(kernel_ms)
        lag = np.abs(np.arange(n_taps) - zero_lag) * dt
        window = np.where(lag <= half / 2, 1.0,
                          0.5 * (1 + np.cos(np.pi * np.clip((lag - half / 2) / (half / 2), 0, 1))))
        static_gain = kernel.sum(axis=0)
        kernel = kernel * window[:, None]
        kernel *= static_gain / kernel.sum(axis=0)
        keep = lag <= half
        kernel = kernel[keep]
        zero_lag = int(np.flatnonzero(keep)[0])
        zero_lag = n_taps // 2 - zero_lag
    return kernel, zero_lag


def _sequence_gradients(seq, dt: float):
    """Logical gradient waveforms of the whole sequence on a uniform grid."""
    duration = float(seq.duration()[0])
    t = np.arange(int(np.ceil(duration / dt)) + 2) * dt
    waveforms = seq.waveforms()
    G = np.zeros((t.size, 3))
    for axis, waveform in enumerate(waveforms[:3]):
        if waveform.shape[1]:
            G[:, axis] = np.interp(t, waveform[0], waveform[1], left=0.0, right=0.0)
    return t, G


def calculate_kspace_girf(
    seq,
    girf_file: str | None,
    rotMatrixGCSToPCS: np.ndarray,
    tRR: float | np.ndarray = 0,
    spectrum_limits_khz: tuple[float, float] | None = (0.0, 15.0),
    dt: float | None = None,
    return_nominal: bool = False,
    kernel_ms: float | None = 2.0,
):
    """Calculate GIRF-corrected k-space coordinates for a Pulseq sequence.

    The logical gradient waveforms of the *whole* sequence are sampled on a
    uniform grid (half the gradient raster by default, which contains every
    breakpoint of the piecewise-linear Pulseq waveforms), rotated to the
    physical gradient axes, convolved with the GIRF impulse response
    (linear convolution, so the gradient history of previous TRs is included
    and nothing is windowed or made periodic), rotated back, integrated
    exactly (trapezoid rule) from each excitation and finally sampled at the
    ADC times.

    Parameters
    ----------
    seq : pypulseq.Sequence
        Pulseq sequence containing gradient, RF and ADC events.
    girf_file : str or None
        GIRF calibration MATLAB file. ``None`` skips the GIRF (identity).
    rotMatrixGCSToPCS : numpy.ndarray
        3x3 matrix mapping the Pulseq logical axes (gx, gy, gz) to the
        physical (device) axes of the GIRF, see
        :func:`rotation_logical_to_device`.
    tRR : float or numpy.ndarray
        Timing correction [s], scalar or one value per physical axis. A positive
        value advances the gradients (compensates an ADC sampling late).
    spectrum_limits_khz : (float, float) or None
        Band [kHz] where the GIRF is applied; identity elsewhere. The
        Free.Max calibrations are noise above ~15-20 kHz, and the spiral
        gradients have no energy there. ``None`` uses the full GIRF band.
    dt : float or None
        Simulation raster [s]; default ``seq.grad_raster_time / 2``.
    return_nominal : bool
        Also return the exactly integrated nominal trajectory (no GIRF, no tRR).
    kernel_ms : float or None
        Support of the GIRF impulse response [ms], see :func:`girf_kernel`.

    Returns
    -------
    numpy.ndarray
        Trajectory with shape ``(3, n_adc)`` in cycles/m, ordered like
        ``seq.calculate_kspace()[0]``. With ``return_nominal`` a tuple
        ``(k_girf, k_nominal)``.
    """
    from scipy.signal import oaconvolve

    start = time.perf_counter()
    rotation = np.asarray(rotMatrixGCSToPCS, dtype=float)
    if rotation.shape != (3, 3):
        raise ValueError('rotMatrixGCSToPCS must have shape (3, 3)')

    t_adc = np.asarray(seq.adc_times()[0], dtype=float)
    if t_adc.size == 0:
        empty = np.empty((3, 0), dtype=float)
        return (empty, empty) if return_nominal else empty
    t_excitation = np.asarray(seq.rf_times()[0], dtype=float)
    if t_excitation.size == 0 or np.any(np.diff(t_excitation) <= 0):
        raise ValueError('The sequence must contain strictly increasing excitation times')

    if dt is None:
        dt = 0.5 * float(seq.grad_raster_time)
    t, G_logical = _sequence_gradients(seq, dt)

    def integrate(G):
        K = np.zeros_like(G)
        K[1:] = np.cumsum(0.5 * (G[1:] + G[:-1]), axis=0) * dt
        # k is reset to zero at the excitation preceding every ADC sample
        previous = np.searchsorted(t_excitation, t_adc, side='right') - 1
        t_ref = np.where(previous >= 0, t_excitation[np.maximum(previous, 0)], 0.0)
        return np.stack([np.interp(t_adc, t, K[:, a]) - np.interp(t_ref, t, K[:, a])
                         for a in range(3)])

    if girf_file is None:
        girf, dt_girf = np.ones((2, 3), dtype=np.complex128), dt
    else:
        girf, dt_girf = _load_girf_calibration(girf_file)
        print(f'Using {girf_file}')

    kernel, zero_lag = girf_kernel(girf, dt_girf, dt, spectrum_limits_khz, tRR, kernel_ms)
    G_physical = G_logical @ rotation.T
    G_filtered = oaconvolve(G_physical, kernel, mode='full', axes=0)
    G_filtered = G_filtered[zero_lag:zero_lag + t.size] @ rotation
    k_girf = integrate(G_filtered)

    print(f"Elapsed time during GIRF k-space calculation: {time.perf_counter() - start:.1f} secs.")
    if return_nominal:
        return k_girf, integrate(G_logical)
    return k_girf


def hanningt(windowLength):
    try:
        from scipy.signal.windows import hann
        return hann(windowLength)
    except ImportError:
        N = windowLength - 1
        num = np.linspace(0, N, windowLength)
        return 0.5 * (1 - np.cos(2 * np.pi * num / N))

# Example usage:
# kPred, GPred = apply_GIRF(gradients_nominal, dt, R)

def calculate_matrix_pcs_to_dcs(patient_position):
    """
    Calculate transformation matrix from Patient Coordinate System (PCS) to Device Coordinate System (DCS).

    Parameters:
    - patient_position (str): Patient position code (e.g., 'HFP', 'HFS', 'HFDR', 'HFDL', 'FFP', 'FFS', 'FFDR', 'FFDL').

    Returns:
    - R_pcs2dcs (numpy.ndarray): 3x3 transformation matrix.
    """
    # Initialize the transformation matrix
    R_pcs2dcs = np.eye(3)

    # Define transformation matrices for different patient positions
    switch_dict = {
        'HFP': np.array([[-1, 0, 0],
                         [0, 1, 0],
                         [0, 0, -1]]),
        'HFS': np.array([[1, 0, 0],
                         [0, -1, 0],
                         [0, 0, -1]]),
        'HFDR': np.array([[0, 1, 0],
                          [1, 0, 0],
                          [0, 0, -1]]),
        'HFDL': np.array([[0, -1, 0],
                          [-1, 0, 0],
                          [0, 0, -1]]),
        'FFP': np.array([[1, 0, 0],
                         [0, 1, 0],
                         [0, 0, 1]]),
        'FFS': np.array([[-1, 0, 0],
                         [0, -1, 0],
                         [0, 0, 1]]),
        'FFDR': np.array([[0, -1, 0],
                          [1, 0, 0],
                          [0, 0, 1]]),
        'FFDL': np.array([[0, 1, 0],
                          [-1, 0, 0],
                          [0, 0, 1]])
    }

    # Retrieve the transformation matrix based on the patient position
    R_pcs2dcs = switch_dict.get(patient_position, R_pcs2dcs)

    return R_pcs2dcs



def rotation_logical_to_device(acq_head, patient_position: str) -> np.ndarray:
    """Matrix mapping Pulseq logical gradients (gx, gy, gz) to device axes.

    On Siemens the Pulseq axes are gx = readout, gy = phase, gz = slice. The
    MRD ``read_dir``, ``phase_dir`` and ``slice_dir`` are unit vectors in the
    patient coordinate system, so the logical->PCS matrix has them as
    *columns* (``G_pcs = gx * (-read_dir) + gy * phase_dir + gz * slice_dir``).
    The previous code stacked them as rows, i.e. used the inverse rotation,
    which applies the GIRF of the wrong physical axis to oblique slices.

    Signs of the *physical* axes are irrelevant (each axis is a separate
    linear filter), but the relative sign of the logical axes is not: it sets
    the sign of the GIRF cross-terms between logical axes (``D M D``). The
    read/phase polarity (gx antiparallel to ``read_dir`` relative to gy and
    ``phase_dir``, i.e. the usual Pulseq-on-Siemens phase-encoding flip) was
    selected on real data (rt70, rt78), where it gives the most consistent
    out/in spiral segments.
    """
    r_logical_to_pcs = np.column_stack([
        -np.asarray(acq_head.read_dir, dtype=float),
        np.asarray(acq_head.phase_dir, dtype=float),
        np.asarray(acq_head.slice_dir, dtype=float),
    ])
    return calculate_matrix_pcs_to_dcs(patient_position) @ r_logical_to_pcs


if __name__ == '__main__':
    # Example code to construct rot matrix
    # RO_sign = -1
    # phase_dir = raw_data.head.phase_dir[:,1])
    # read_dir  = raw_data.head.read_dir[:,1])*RO_sign # Because we flip PE(ky) of the trajectory.
    # slice_dir = raw_data.head.slice_dir[:,1])
    # rotMatrixGCSToPCS = [phase_dir read_dir slice_dir]
    # patient_position = 'HFS'
    # rotMatrixPCSToDCS = calculate_matrix_pcs_to_dcs(patient_position)
    # rotMatrixGCSToDCS = rotMatrixPCSToDCS.dot(rotMatrixGCSToPCS)
    # load example gradients_nominal, rotMatrixGCSToDCS, dt, and resulting GPred from Matlab to compare.
    COMPARE_MATLAB = False
    if COMPARE_MATLAB:
        girf_matlab = loadmat('girf_matlab')

        gpred_matlab = girf_matlab['g_predicted']
        kpred_matlab = girf_matlab['k_predicted']

        gradients_nominal = girf_matlab['g_tot']
        sR = {}
        sR['R'] = girf_matlab['sR']['R'][0,0]
        sR['T'] = 0.55
        tRR = -1.5
        dt = girf_matlab['dt'][0][0]
        kPred, GPred = apply_GIRF(gradients_nominal, dt, sR, tRR)
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(GPred[:,:,0] - gpred_matlab[:,:,0])
        plt.figure()
        plt.plot(GPred[:,0,0])
        plt.plot(gpred_matlab[:,0,0])
        plt.show()

    PROFILE_GIRF = True
    if PROFILE_GIRF:
        prf_ex = np.load('girf_prof.npz')
        sR = {'R':prf_ex['R'], 'T': 0.55}
        kPred, GPred = apply_GIRF(prf_ex['g_nom'], prf_ex['dt'], sR, prf_ex['tRR'])

    TEST_ROT_MTX = False
    if TEST_ROT_MTX:
        import ismrmrd
        f = ismrmrd.Dataset('/server/home/btasdelen/MRI_DATA/bodycomp/vol0712_20230926/raw/h5/meas_MID00219_FID07835_fl3d_spiral_vibe_bh_TE0_39_TR5_2_20deg_Qfatsat.h5', '/dataset', False)
        head = f.read_acquisition(0).getHead()
        meta = ismrmrd.xsd.CreateFromDocument(f.read_xml_header())
        f.close()

        rotMatrixGCSToPCS = np.array([head.phase_dir, -np.array(head.read_dir), head.slice_dir])

        patient_position = meta.measurementInformation.patientPosition.value
        rotMatrixPCSToDCS = calculate_matrix_pcs_to_dcs(patient_position)
        rotMatrixGCSToDCS = rotMatrixPCSToDCS.dot(rotMatrixGCSToPCS)
        pass