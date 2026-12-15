"""Spectral analysis module."""

import numpy as np
import matplotlib.pyplot as plt
from . import calc


def _window_name(window):
    name = {"rect": "rectangular", "hanning": "hann"}.get(window.lower(), window.lower())
    if name not in ("rectangular", "hann", "blackman"):
        raise ValueError(f"Unsupported window: {window}")
    return name


def window_data(data, window="rectangular", remove_dc=True):
    """Remove each row's mean and apply a periodic, unit-RMS FFT window.

    The last axis is one FFT segment. Set remove_dc=False to retain DC.
    Both 'hann' and the legacy spelling 'hanning' are accepted.
    """
    data = np.asarray(data, dtype=float)
    n = data.shape[-1]
    name = _window_name(window)
    if name == "rectangular":
        w = np.ones(n)
    elif name == "hann":
        w = np.hanning(n + 1)[:-1]
    else:
        w = np.blackman(n + 1)[:-1]
    if remove_dc:
        data = data - data.mean(axis=-1, keepdims=True)
    return data * w / np.sqrt(np.mean(w**2))


def calc_psd(data, fs=1, nfft=2**12, window="rectangular", remove_dc=True):
    """Bartlett PSD in power/Hz, without an artificial numerical noise floor.

    Each complete nfft-sample segment is independently centered and windowed.
    An incomplete trailing segment is discarded. The one-sided result includes
    DC and Nyquist (for even nfft); neither endpoint is doubled.
    """
    data = np.asarray(data, dtype=float)
    if int(nfft) != nfft or nfft < 2:
        raise ValueError("nfft must be an integer >= 2")
    nfft = int(nfft)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("fs must be finite and positive")
    if data.ndim != 1 or len(data) < nfft or not np.all(np.isfinite(data)):
        raise ValueError("data must be a finite 1-D array with at least nfft samples")
    count = len(data) // nfft
    segments = data[:count * nfft].reshape(count, nfft)
    segments = window_data(segments, window, remove_dc=remove_dc)
    psd = np.mean(abs(np.fft.fft(segments, axis=-1))**2, axis=0) / (fs * nfft)
    psd_ss = psd[:nfft // 2 + 1].copy()
    psd_ss[1:-1 if nfft % 2 == 0 else None] *= 2
    return [np.fft.rfftfreq(nfft, 1 / fs), psd_ss,
            np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs)), np.fft.fftshift(psd)]


def get_spectrum(data, fs=1, nfft=2**12, single_sided=True,
                 window="rectangular", remove_dc=True):
    """Return frequency and bin power; remove DC before windowing by default."""
    freq_ss, psd_ss, freq_ds, psd_ds = calc_psd(
        data, fs=fs, nfft=nfft, window=window, remove_dc=remove_dc)
    if single_sided:
        return freq_ss, psd_ss * fs / nfft
    return freq_ds, psd_ds * fs / nfft


def plot_spectrum(
    data,
    fs=1,
    nfft=2**12,
    dr=1,
    harmonics=7,
    leak=None,
    window="rectangular",
    no_plot=False,
    yaxis="power",
    single_sided=True,
    fscale=("MHz", 1e6),
    remove_dc=True,
):
    """
    Plot Power Spectrum for input signal.

    Parameters
    ----------
    data : ndarray
        Time-series input data.
    fs : float, optional
        Sample frequency of the input time series data in Hz. Default is 1Hz.
    nfft : int, optional
        Number of FFT samples to use for PSD calculation. Default is 2^12.
    dr : float, optional
        Dynamic range for input data to be referenced to. Default is 1.
    harmonics : int, optional
        Number of harmonics to calculate and annotate on plot. Default is 7.
    leak : int, optional
        Bins on each side of the fundamental. None selects rectangular=0,
        hann/hanning=1, blackman=2, suitable for isolated coherent tones.
    remove_dc : bool, optional
        Subtract each FFT segment mean before windowing. Default is True.
        DC is always excluded from SNDR, even when retained in the spectrum.
    window : str, optional
        Type of input window to use for input data. Default is rectangular.
    no_plot : bool, optional
        Selects whether to plot (`False`) or not (`True`). Default is `False`.
    yaxis : str, optional
        Selects y-axis reference units. Example: `power`, `fullscale`, etc. Default is `power`.
    single_sided : bool, optional
        Set to `True` for single-sided spectrum or `False` for double-sided.
        Default is `True`.
    fscale : tuple, optional
        Selects x-axis scaling and units. Default is ('MHz', 1e6).

    Returns
    -------
    tuple
        (freq, psd, stats)
        Tuple containing frequency array, PSD of input data, and calculated statstics dictionary.
    """
    window = _window_name(window)
    if leak is None:
        leak = {"rectangular": 0, "hann": 1, "blackman": 2}[window]
    if not isinstance(leak, (int, np.integer)) or leak < 0 or leak >= nfft // 2:
        raise ValueError("leak must be a nonnegative integer smaller than nfft/2")
    (freq, pwr) = get_spectrum(data, fs=fs, nfft=nfft, single_sided=single_sided,
                               window=window, remove_dc=remove_dc)
    # Limit only the displayed logarithm; measured powers retain exact zeros.
    display_db = calc.dBW(np.maximum(pwr, np.finfo(float).tiny), places=3)

    # Calculate the fullscale range of the spectrum in Watts
    full_scale = calc.dBW(dr**2 / 8)

    # Determine what y-axis scaling to use
    yaxis_lut = {
        "power": [0, "dB"],
        "fullscale": [full_scale, "dBFS"],
        "normalize": [max(display_db), "dB Normalized"],
        "magnitude": [0, "W"],
    }

    lut_key = yaxis.lower()
    scalar = yaxis_lut[lut_key][0]
    yunits = yaxis_lut[lut_key][1]
    xscale = fscale[1]

    # Convert to dBW and perform scalar based on y-axis scaling input
    psd_out = display_db - scalar

    # Use Watts if magnitude y-axis scaling is desired
    if lut_key in ["magnitude"]:
        psd_out = pwr

    # Get single-sided spectrum for consistent SNDR and harmonic calculation behavior
    f_ss = freq
    psd_ss = pwr
    if not single_sided:
        # Get single-sided spectrum for SNDR and Harmonic stats
        (f_ss, psd_ss) = get_spectrum(
            data, fs=fs, nfft=nfft, single_sided=True,
            window=window, remove_dc=remove_dc)

    sndr_stats = calc.sndr_sfdr(
        psd_ss, f_ss, fs, nfft, leak=leak, full_scale=full_scale
    )
    harm_stats = calc.find_harmonics(
        psd_ss,
        f_ss,
        nfft,
        sndr_stats["sig"]["bin"],
        sndr_stats["sig"]["power"],
        harms=harmonics,
        leak=leak,
        fscale=xscale,
    )

    # Merge the two stat dictionaries into one for convenient access
    stats = {**sndr_stats, **harm_stats}
    stats["analysis"] = {"window": window, "leak": leak, "remove_dc": remove_dc}

    # Change the x-axis minimum value based on single or dual-sided selection
    xmin = 0 if single_sided else -fs / (2 * xscale)

    # If plotting, prep plot and generate all required axis strings
    if not no_plot:
        plt_str = calc.get_plot_string(
            stats, full_scale, fs, nfft, window, xscale, fscale[0]
        )
        fig, ax = plt.subplots(figsize=(15, 8), layout='constrained')
        ax.plot(freq / xscale, psd_out)
        ax.set_ylabel(f"Power Spectrum ({yunits})", fontsize=18)
        ax.set_xlabel(f"Frequency ({fscale[0]})", fontsize=16)
        ax.set_title("Output Power Spectrum", fontsize=16)
        ax.set_xlim([xmin, fs / (2 * xscale)])
        ax.set_ylim([1.1 * min(psd_out), 1])

        ax.annotate(
            plt_str,
            xy=(1, 1),
            xytext=(10, -80),
            xycoords=("axes fraction", "figure fraction"),
            textcoords="offset points",
            size=11,
            ha="left",
            va="top",
        )

        # Get noise floor in dB/Hz (not dBFS/Hz)
        noise_dB = stats["noise"]["dBHz"] + full_scale

        # Add points for harmonics and largest spur
        if not single_sided:
            scalar += 3
        for hindex in range(2, harmonics + 1):
            if stats["harm"][hindex]["dB"] > (noise_dB + 3):
                fharm = stats["harm"][hindex]["freq"]
                aharm = stats["harm"][hindex]["dB"] - scalar
                ax.plot(
                    fharm,
                    aharm,
                    marker="s",
                    mec="r",
                    ms=8,
                    fillstyle="none",
                    mew=3,
                )
                ax.text(
                    fharm,
                    aharm + 3,
                    f"HD{hindex}",
                    ha="center",
                    weight="bold",
                )
                if not single_sided:
                    ax.plot(
                        -fharm,
                        aharm,
                        marker="s",
                        mec="r",
                        ms=8,
                        fillstyle="none",
                        mew=3,
                    )
                    ax.text(
                        -fharm,
                        aharm + 3,
                        f"HD{hindex}",
                        ha="center",
                        weight="bold",
                    )
        ax.tick_params(axis="both", which="major", labelsize=14)
        ax.grid()

    return (freq, psd_out, stats)


def analyze(
    data,
    nfft,
    fs=1,
    dr=1,
    harmonics=11,
    leak=None,
    window="rectangular",
    no_plot=False,
    yaxis="fullscale",
    single_sided=True,
    fscale="MHz",
    remove_dc=True,
):
    """
    Perform spectral analysis on input waveform.

    Parameters
    ----------
    data : ndarray
        Time-series input data.
    nfft : int
        Number of FFT samples to use for PSD calculation.
    fs : float, optional
        Sample frequency of the input time series data in Hz. Default is 1Hz.
    dr : float, optional
        Dynamic range for input data to be referenced to. Default is 1.
    harmonics : int, optional
        Number of harmonics to calculate and annotate on plot. Default is 7.
    leak : int, optional
        Bins on each side of the fundamental. None selects rectangular=0,
        hann/hanning=1, blackman=2, suitable for isolated coherent tones.
    remove_dc : bool, optional
        Subtract each FFT segment mean before windowing. Default is True.
        DC is always excluded from SNDR, even when retained in the spectrum.
    window : str, optional
        Type of input window to use for input data. Default is rectangular.
    no_plot : bool, optional
        Selects whether to plot (`False`) or not (`True`). Default is `False`.
    yaxis : str, optional
        Selects y-axis reference units. Example: `power`, `fullscale`, etc. Default is `power`.
    single_sided : bool, optional
        Set to `True` for single-sided spectrum or `False` for double-sided.
        Default is `True`.
    fscale : str, optional
        Selects x-axis units. Default is 'MHz'.

    Returns
    -------
    tuple
        (freq, psd, stats)
        Tuple containing frequency array, PSD of input data, and calculated statstics dictionary.
    """
    fscalar = {
        "uHz": 1e-6,
        "mHz": 1e-3,
        "Hz": 1,
        "kHz": 1e3,
        "MHz": 1e6,
        "GHz": 1e9,
        "THz": 1e12,
    }
    if fscale not in fscalar:
        print(f"WARNING: {fscale} not implemented. Defaulting to 'MHz'.")
        fscale = "MHz"

    (freq, spectrum, stats) = plot_spectrum(
        data,
        fs=fs,
        nfft=nfft,
        dr=dr,
        harmonics=harmonics,
        leak=leak,
        window=window,
        no_plot=no_plot,
        yaxis=yaxis,
        single_sided=single_sided,
        fscale=(fscale, fscalar[fscale]),
        remove_dc=remove_dc,
    )

    return (freq, spectrum, stats)
