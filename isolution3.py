"""
Seismic Noise Propagation to Optical Cavity Frequency Instability
=================================================================
Physical chain:
  Seismic noise PSD  [m²/Hz]
    -> AEI-SAS transfer function (DOF-separated, CoP model)
    -> Residual mechanical vibration PSD  [m²/Hz]
    -> Optical cavity length fluctuation  δL -> δν = ν₀/L · δL
    -> Laser frequency noise PSD  [Hz²/Hz]
    -> Allan deviation  σ_y(τ)

Fixes applied vs uploaded isolution.py
---------------------------------------
BUG 1  IP/GAS/spring-box series multiplication → Physically, IP is responsible for horizontal,
       GAS for vertical; they are parallel for different DOFs, not series.
       Modified to model by DOF separately, finally superpose in power domain (incoherent addition).
BUG 2  IP Q=30 (extremely underdamped) → Changed to structural damping model per Bergmann et al.,
       loss angle phi_h=1/5, equivalent Q≈2.5, consistent with AEI-SAS measurements.
BUG 3  Simple second-order model infinite attenuation at high frequency → Introduce CoP bypass factor β,
       high-frequency transmissivity converges to β instead of 0. Horizontal β_h=1e-4, vertical β_v=7e-4.
BUG 4  spring_box as independent low-pass stage in series → Changed to parasitic resonance peak superposition,
       add Lorentzian bump at 17 Hz (horizontal) and 35 Hz (vertical).
BUG 5  sweep_f0 passes f0 to Sx_in parameter of residual_psd → Fix interface.
       (This version of sweep_f0 is modified to scan CoP parameters, keep interface consistency.)
BUG 6  L loop variable in sweep_L does not affect residual_psd → Fix.
BUG 7  plot_sweep_Q calls undefined sweep_Q → Complete sweep_Q definition.
BUG 8  np.trapz deprecated in numpy 2.x → Changed to np.trapezoid.
BUG 9  __main__ prints parameters inconsistent with actual running parameters → Unify printing from AEI_SAS_PARAMS.
BUG 10 magicwand naming has no physical meaning → Renamed to tuned_damper.
BUG 11 plot_aei_sas_tf uses plt.show() → Changed to savefig.
BUG 12 plot_aei_sas_tf misses STYLE context → Complete.
BUG 13 Q_list defined but never used, sweep_Q undefined → Complete and call.

References:
  Bergmann et al. (2018), CQG 35, 145002  [arXiv:1707.02903]
  Peterson (1993), USGS Open-File Report 93-322
  IEEE Std 1139-2008
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── numpy version compatibility (trapz in 1.x, trapezoid in 2.x) ────────────────
try:
    _trapz = np.trapezoid   # numpy >= 2.0
except AttributeError:
    _trapz = np.trapz       # numpy < 2.0

# ── Font adaptation: Use Chinese font for Windows, English fallback for Linux/Mac ─────
import matplotlib
import platform, warnings

def _setup_font():
    """
    Select font that can render Chinese characters by OS, and override monospace family.
    STYLE dictionary uses font.family=monospace, so Chinese fonts must be injected into
    font.monospace list, otherwise sans-serif settings will not take effect.
    """
    sys = platform.system()
    if sys == "Windows":
        cjk = ["Microsoft YaHei", "SimHei", "FangSong"]
    elif sys == "Darwin":
        cjk = ["PingFang SC", "Heiti TC", "STHeiti"]
    else:
        cjk = []          # Linux container: no Chinese font, suppress warning below
        warnings.filterwarnings("ignore", category=UserWarning,
                                message=".*Glyph.*missing.*")
        warnings.filterwarnings("ignore", category=UserWarning,
                                message=".*does not have a glyph.*")

    fallback = ["Courier New", "DejaVu Sans Mono", "DejaVu Sans"]
    font_list = cjk + fallback

    # Write to three font families simultaneously to ensure hit regardless of font.family setting
    matplotlib.rcParams["font.monospace"] = font_list
    matplotlib.rcParams["font.sans-serif"] = font_list
    matplotlib.rcParams["font.family"]     = "monospace"
    matplotlib.rcParams["axes.unicode_minus"] = False

_setup_font()

# ── Output directory ──────────────────────────────────────────────────────────
OUT = Path(__file__).parent.parent / "figures"
OUT.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Part 1 — Seismic Noise Model
# ═══════════════════════════════════════════════════════════════════════════════

def seismic_psd(freqs, model="peterson_nlnm"):
    """
    One-sided seismic displacement PSD  S_x(f)  [m²/Hz].

    'peterson_nlnm' : piecewise Peterson (1993) New Low Noise Model.
                      Standard reference for quiet-site seismic noise.
                      Original data is acceleration PSD (dB re 1 m²/s⁴/Hz),
                      converted to displacement PSD by S_x = S_a / (2πf)⁴.
    'simple_1f2'    : Pure 1/f² spectrum, used for quick verification.
    """
    f = np.asarray(freqs, dtype=float)

    if model == "simple_1f2":
        A = 1e-14                          # Dimension adjustment to match NLNM magnitude
        return A / (f**2 + 1e-30)

    elif model == "peterson_nlnm":
        log10_Pa = np.zeros_like(f)

        mask_lf  = f < 0.01
        mask_ms1 = (f >= 0.01) & (f < 0.07)
        mask_ms2 = (f >= 0.07) & (f < 0.13)   # Primary microseismic peak
        mask_ms3 = (f >= 0.13) & (f < 0.30)   # Secondary microseismic peak
        mask_hf  = (f >= 0.30) & (f < 5.00)
        mask_vhf = f >= 5.00

        log10_Pa[mask_lf]  = -166.7 + 16.73 * np.log10(1.0 / f[mask_lf])
        log10_Pa[mask_ms1] = -168.6 + 18.5  * np.log10(1.0 / f[mask_ms1])
        log10_Pa[mask_ms2] = -155.5 + 10.5  * np.log10(1.0 / f[mask_ms2])
        log10_Pa[mask_ms3] = -168.0 + 22.0  * np.log10(1.0 / f[mask_ms3])
        log10_Pa[mask_hf]  = -194.0 + 30.0  * np.log10(1.0 / f[mask_hf])
        log10_Pa[mask_vhf] = -175.0 + 10.0  * np.log10(1.0 / f[mask_vhf])

        Sa = 10.0 ** (log10_Pa / 10.0)     # Linear acceleration PSD [m²/s⁴/Hz]
        Sx = Sa / (2 * np.pi * f) ** 4     # Convert to displacement PSD [m²/Hz]
        return Sx

    else:
        raise ValueError(f"Unknown seismic model: {model!r}")


# ═══════════════════════════════════════════════════════════════════════════════
# Part 2 — AEI-SAS Transfer Function
# ═══════════════════════════════════════════════════════════════════════════════
#
# Physical structure (FIX BUG 1)
# ─────────────────────
# AEI-SAS is a 6-DOF passive vibration isolation system, with core division of labor for two mechanical subsystems:
#
#   Horizontal (X, Y, Yaw): Inverted Pendulum (IP) legs
#     - Inverted pendulum uses gravity to generate negative stiffness, partially offsetting elastic positive stiffness
#     - Resonance frequency tuned to f0h ≈ 0.16 Hz (measured value from Bergmann et al.)
#     - Provides horizontal vibration isolation for f >> f0h
#
#   Vertical (Z, Pitch, Roll): Geometric Anti-Spring (GAS) filter
#     - GAS blades generate adjustable negative stiffness under geometric compression, offsetting positive stiffness of blades
#     - Resonance frequency tuned to f0v ≈ 0.27 Hz
#     - Provides vertical vibration isolation for f >> f0v
#
#   Spring-box: Intermediate rigid stage of ~330 kg
#     - Connects output of IP legs and GAS filter
#     - Its own elastic modes introduce parasitic resonance peaks at 17 Hz (horizontal) and 35 Hz (vertical)
#     - These peaks locally "break" isolation effect at high frequency (transmissivity locally increases)
#
# IP and GAS handle different degrees of freedom, seismic noise path:
#   Horizontal seismic noise --[IP]--> Horizontal residual vibration (including 17 Hz spring-box peak)
#   Vertical seismic noise --[GAS]--> Vertical residual vibration (including 35 Hz spring-box peak)
#
# Two paths leak a small part to each other through cross-coupling coefficient eta, and finally power superposition.
# This is completely different from series multiplication (H_ip * H_gas * H_sb * H_table).
#
# Center of Pendulum (CoP) effect (FIX BUG 3)
# ────────────────────────────────
# Transfer function from Bergmann et al. eq.(2):
#
#   T(ω) = [ωn² + β·ω²] / [ωn² − ω²]
#
# where ωn² = ω0²·(1 + i·φ)  (structural damping, FIX BUG 2)
#
# β is CoP bypass factor: IP legs/GAS blades have mass themselves, driving the load directly through inertial force at high frequency,
# making transmissivity converge to β instead of infinite decline at high frequency.
# Horizontal β_h=1e-4 (about -80 dB floor), vertical β_v=7e-4 (about -63 dB floor).
#
# Structural damping vs Viscous damping (FIX BUG 2)
# ────────────────────────────────────
# Energy loss of metal elastic elements (IP reeds, GAS blades) is proportional to displacement,
# loss angle φ is independent of frequency (structural damping). Equivalent Q ≈ 1/(2φ).
# Q=const model of viscous damping is not suitable for such structures.
#
# ── Default parameters (Bergmann et al. 2018, Table 1 and main text) ───────────

AEI_SAS_PARAMS = dict(
    # Horizontal: Inverted Pendulum
    f0h     = 0.16,    # [Hz]  IP fundamental frequency, tuned by counterweight
    phi_h   = 1/5,     # Structural loss angle; equivalent Q ≈ 2.5
    beta_h  = 1e-4,    # CoP bypass → High-frequency transmissivity floor 1e-4 (i.e., -80 dB)

    # Vertical: Geometric Anti-Spring
    f0v     = 0.27,    # [Hz]  GAS fundamental frequency, tuned by blade pre-compression
    phi_v   = 1/30,    # Structural loss angle (Maraging steel blades have smaller loss); equivalent Q ≈ 15
    beta_v  = 7e-4,    # CoP bypass → High-frequency transmissivity floor 7e-4 (about -63 dB)

    # Spring-box parasitic mode: Horizontal (FIX BUG 4)
    # Physical source: Rigid body resonance formed between spring-box (331 kg) through GAS horizontal compliance κ_hGAS~3e6 N/m
    # and load (900 kg), frequency about 17 Hz.
    # Q≈20 without tuned damper (take 5 here for "damped" state described by Bergmann,
    # use Q=20 for undamped version, see tuned_damper parameter)
    f_sb_h  = 17.0,    # [Hz]
    Q_sb_h_undamped = 20.0,   # Without tuned damper
    Q_sb_h_damped   =  5.0,   # With tuned damper installed (FIX BUG 10: original magicwand)

    # Spring-box parasitic mode: Vertical
    # Source: GAS vertical compliance + spring-box mass, about 35 Hz
    f_sb_v  = 35.0,    # [Hz]
    Q_sb_v  =  8.0,

    # DOF cross-coupling coefficient (dimensionless)
    # Horizontal->Vertical: Horizontal torque converted to vertical displacement due to finite installation stiffness
    # Vertical->Horizontal: Tilt-horizontal coupling (Bergmann eq.3, gravitational acceleration projection)
    eta_vh  = 0.05,    # Vertical → Horizontal leakage fraction
    eta_hv  = 0.02,    # Horizontal → Vertical leakage fraction
)


def _cop_tf(freqs, f0, phi, beta):
    """
    Center of Pendulum (CoP) transfer function, Bergmann et al. eq.(2).

        T(ω) = [ωn² + β·ω²] / [ωn² − ω²]

    where  ωn² = ω0²·(1 + i·φ)   (structural/hysteretic damping)

    Parameters
    ----
    f0   : Fundamental frequency [Hz]
    phi  : Structural loss angle (dimensionless), equivalent Q ≈ 1/(2φ)
    beta : CoP bypass factor, determines high-frequency transmissivity floor

    Returns
    ----
    Complex transfer function T(f), |T(f)|² is power transfer function
    """
    w   = 2 * np.pi * np.asarray(freqs, dtype=float)
    w0  = 2 * np.pi * f0
    wn2 = w0**2 * (1 + 1j * phi)       # Complex natural frequency squared (structural damping)
    return (wn2 + beta * w**2) / (wn2 - w**2)


def _parasitic_peak(freqs, f_par, Q_par, amplitude):
    """
    Transmissivity bump caused by spring-box parasitic resonance mode (FIX BUG 4).

    Physical picture: Spring-box resonates at f_par, transmitting ground vibration to load directly through spring-box inertia
    bypassing the main isolation stage. Manifested as a Lorentzian peak on transmissivity curve,
    superposed on the background of CoP transfer function (power superposition, i.e., incoherent addition).

    This is completely different from "series a low-pass stage" — spring-box does not provide additional isolation,
    it only locally damages the existing isolation effect at specific frequencies.

    Parameters
    ----
    f_par     : Parasitic resonance frequency [Hz]
    Q_par     : Quality factor of this mode
    amplitude : Transmissivity peak at resonance (dimensionless),
                tuned to 0.25 (horizontal) and 0.15 (vertical) according to Bergmann fig.5 data
    """
    f = np.asarray(freqs, dtype=float)
    denom = np.sqrt((1 - (f / f_par)**2)**2 + (f / (f_par * Q_par))**2)
    return amplitude / denom


def aei_sas_tf_horizontal(freqs, params=None, tuned_damper=True):
    """
    Horizontal transmissivity amplitude |T_h(f)| (FIX BUG 1, 2, 3, 4, 10).

    Signal path:
      Horizontal seismic --[IP leg, f0h=0.16 Hz]--> Spring-box
               --[Spring-box 17 Hz parasitic peak]--> Load
               + eta_vh times cross-coupling from vertical direction

    Parameters
    ----
    tuned_damper : True = Tuned damper installed (Q_sb reduced),
                   False = Not installed (Q_sb=20, sharper resonance peak)
                   (FIX BUG 10: original name magicwand)
    """
    p = params or AEI_SAS_PARAMS
    f = np.asarray(freqs, dtype=float)

    # Main path: IP CoP transfer function
    T_ip  = _cop_tf(f, p["f0h"], p["phi_h"], p["beta_h"])

    # Spring-box 17 Hz parasitic peak (power superposition)
    Q_sb  = p["Q_sb_h_damped"] if tuned_damper else p["Q_sb_h_undamped"]
    peak_sb = _parasitic_peak(f, p["f_sb_h"], Q_sb, amplitude=0.25)

    # Vertical->Horizontal cross-coupling (power superposition)
    T_v   = _cop_tf(f, p["f0v"], p["phi_v"], p["beta_v"])

    # Power summation (incoherent addition, phase-independent for each path)
    T_h_power = (np.abs(T_ip)**2
                 + peak_sb**2
                 + p["eta_vh"]**2 * np.abs(T_v)**2)

    return np.sqrt(T_h_power)     # Return amplitude, caller squares it to get power transfer function


def aei_sas_tf_vertical(freqs, params=None, tuned_damper=True):
    """
    Vertical transmissivity amplitude |T_v(f)| (FIX BUG 1, 2, 3, 4).

    Signal path:
      Vertical seismic --[GAS filter, f0v=0.27 Hz]--> Spring-box
               --[Spring-box 35 Hz parasitic peak]--> Load
               + eta_hv times cross-coupling from horizontal direction

    GAS (Geometric Anti-Spring) principle:
      Maraging steel cantilever blades generate negative stiffness under axial compression, superposed with positive elastic stiffness of blades,
      net stiffness can be tuned to near zero, thus achieving extremely low vertical resonance frequency (0.1-0.3 Hz)
      without physically overly soft springs.
    """
    p = params or AEI_SAS_PARAMS
    f = np.asarray(freqs, dtype=float)

    # Main path: GAS CoP transfer function
    T_gas = _cop_tf(f, p["f0v"], p["phi_v"], p["beta_v"])

    # Spring-box 35 Hz parasitic peak (vertical)
    peak_sb_v = _parasitic_peak(f, p["f_sb_v"], p["Q_sb_v"], amplitude=0.15)

    # Horizontal->Vertical cross-coupling
    T_h = _cop_tf(f, p["f0h"], p["phi_h"], p["beta_h"])

    T_v_power = (np.abs(T_gas)**2
                 + peak_sb_v**2
                 + p["eta_hv"]**2 * np.abs(T_h)**2)

    return np.sqrt(T_v_power)


def aei_sas_tf(freqs, dof="horizontal", params=None, tuned_damper=True):
    """
    Return transmissivity amplitude |T(f)| for specified degree of freedom.

    Parameters
    ----
    dof          : 'horizontal' (horizontal, IP-dominated) or 'vertical' (vertical, GAS-dominated)
    tuned_damper : Whether to install spring-box tuned damper
    """
    if dof == "horizontal":
        return aei_sas_tf_horizontal(freqs, params, tuned_damper)
    elif dof == "vertical":
        return aei_sas_tf_vertical(freqs, params, tuned_damper)
    else:
        raise ValueError(f"dof must be 'horizontal' or 'vertical', got {dof!r}")


def residual_psd(freqs, dof="horizontal", params=None,
                 tuned_damper=True, seismic_model="peterson_nlnm"):
    """
    Residual vibration PSD after AEI-SAS isolation  [m²/Hz] (FIX BUG 5, 6).

        S_res(f) = |T_AEI-SAS(f)|² · S_seismic(f)

    Parameters
    ----
    dof          : 'horizontal' or 'vertical'
    tuned_damper : Whether to install spring-box tuned damper
    """
    Sx_in = seismic_psd(freqs, model=seismic_model)
    T     = aei_sas_tf(freqs, dof=dof, params=params, tuned_damper=tuned_damper)
    return T**2 * Sx_in


# ═══════════════════════════════════════════════════════════════════════════════
# Part 3 — Cavity Length → Frequency Noise
# ═══════════════════════════════════════════════════════════════════════════════

def freq_noise_psd(freqs, Sx_res, nu0, L, alpha=1.0):
    """
    Residual displacement PSD → Laser frequency noise PSD  [Hz²/Hz].

    From Fabry-Perot cavity resonance condition ν = nc/2L, differentiate with respect to L:
        δν/ν₀ = −δL/L

    S_ν(f) = (ν₀ · α / L)² · S_x_res(f)

    Parameters
    ----
    Sx_res : Residual vibration PSD [m²/Hz]
    nu0    : Laser carrier frequency [Hz] (1064 nm → 2.82e14 Hz)
    L      : Cavity length [m]
    alpha  : Axial coupling coefficient [0, 1].
             α=1: All vibrations are completely along cavity axis (worst case).
             α<1: Vibration direction is not perfectly aligned with cavity axis, or support point design suppresses coupling
                  (e.g., Zerodur cavity with zero-point support/mid-point support).
    """
    return (nu0 * alpha / L)**2 * Sx_res


# ═══════════════════════════════════════════════════════════════════════════════
# Part 4 — Allan Deviation from Frequency Noise PSD
# ═══════════════════════════════════════════════════════════════════════════════

def adev_from_psd(freqs, Snu, taus, nu0):
    """
    Calculate fractional frequency Allan deviation σ_y(τ) from one-sided frequency noise PSD.

    Exact formula (IEEE Std 1139):
        σ_y²(τ) = (2/ν₀²) ∫₀^∞ S_ν(f) · sin⁴(πfτ)/(πfτ)² df

    The sin⁴(πfτ)/(πfτ)² term in integrand is ADEV transfer function (kernel):
    It has the strongest response to frequency components around f·τ ≈ 0.44,
    high-frequency components (f >> 1/τ) are averaged out due to rapid oscillation of sin,
    low-frequency components (f << 1/τ) tend to zero because (πfτ)² is in denominator.

    Numerical integration uses trapezoidal method on logarithmically uniform frequency grid (FIX BUG 8).

    Parameters
    ----
    freqs : Frequency array [Hz], must be logarithmically uniform to ensure integration accuracy
    Snu   : One-sided frequency noise PSD [Hz²/Hz]
    taus  : Sampling time array [s]
    nu0   : Laser frequency [Hz]

    Returns
    ----
    sigma_y : Fractional frequency Allan deviation (dimensionless)
    """
    sigma_y = np.zeros(len(taus))

    for i, tau in enumerate(taus):
        pft = np.pi * freqs * tau
        with np.errstate(invalid="ignore", divide="ignore"):
            kernel = np.where(
                pft < 1e-10,
                0.0,
                np.sin(pft)**4 / pft**2
            )
        integrand = Snu * kernel
        integral  = _trapz(integrand, freqs)
        sigma_y[i] = np.sqrt(2.0 * integral) / nu0

    return sigma_y


# ═══════════════════════════════════════════════════════════════════════════════
# Part 5 — Parameter Sweep Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def sweep_damper(freqs, taus, nu0=2.82e14, L=0.1, alpha=0.3,
                 dof="horizontal"):
    """
    Compare ADEV curves with/without spring-box tuned damper.
    Alternative to original sweep_f0 (FIX BUG 5: original sweep_f0 interface mismatches residual_psd).

    For AEI-SAS, the most physically meaningful "switch" parameter is the installation state of tuned damper,
    which directly corresponds to the core experimental conclusion of Bergmann et al.
    """
    results = {}
    for td, label in [(False, "No damper (Q_sb=20)"),
                      (True,  "Tuned damper (Q_sb=5)")]:
        Sres = residual_psd(freqs, dof=dof, tuned_damper=td)
        Snu  = freq_noise_psd(freqs, Sres, nu0, L, alpha)
        adev = adev_from_psd(freqs, Snu, taus, nu0)
        results[label] = adev
    return results


def sweep_Q_sb(freqs, taus, Q_sb_list, nu0=2.82e14, L=0.1, alpha=0.3,
               dof="horizontal"):
    """
    Scan Q value of spring-box parasitic mode to observe its effect on ADEV (FIX BUG 7, 13).

    This is an alternative to original sweep_Q: for AEI-SAS, the scanning object of "Q value" should be
    spring-box parasitic mode (physically adjustable through damping design), not overall system Q.
    """
    results = {}
    for Q_val in Q_sb_list:
        custom_params = dict(AEI_SAS_PARAMS)
        custom_params["Q_sb_h_damped"] = Q_val     # Modify spring-box horizontal Q
        Sres = residual_psd(freqs, dof=dof, params=custom_params,
                            tuned_damper=True)
        Snu  = freq_noise_psd(freqs, Sres, nu0, L, alpha)
        adev = adev_from_psd(freqs, Snu, taus, nu0)
        results[Q_val] = adev
    return results


def sweep_L(freqs, taus, L_list, nu0=2.82e14, alpha=0.3,
            dof="horizontal", seismic_model="peterson_nlnm"):
    """
    Scan cavity length L to observe its effect on ADEV (FIX BUG 6).

    Fix: Sres is the same for all L (AEI-SAS transfer function does not depend on L),
    only the (ν₀/L)² coefficient in freq_noise_psd changes with L.
    This is logically correct — cavity length affects the conversion of "displacement→frequency",
    not the mechanical performance of vibration isolation table.
    """
    # residual_psd is independent of L, calculate once
    Sres = residual_psd(freqs, dof=dof, seismic_model=seismic_model)
    results = {}
    for L in L_list:
        Snu  = freq_noise_psd(freqs, Sres, nu0, L, alpha)   # FIX BUG 6
        adev = adev_from_psd(freqs, Snu, taus, nu0)
        results[L] = adev
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Part 6 — Plotting
# ═══════════════════════════════════════════════════════════════════════════════

STYLE = {
    "figure.facecolor":  "#0d1117",
    "axes.facecolor":    "#0d1117",
    "axes.edgecolor":    "#30363d",
    "axes.labelcolor":   "#e6edf3",
    "xtick.color":       "#8b949e",
    "ytick.color":       "#8b949e",
    "grid.color":        "#21262d",
    "grid.linewidth":    0.6,
    "text.color":        "#e6edf3",
    "legend.facecolor":  "#161b22",
    "legend.edgecolor":  "#30363d",
    "font.family":       "monospace",
}

PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff",
           "#ffa657", "#79c0ff", "#56d364", "#ff7b72"]


def plot_aei_sas_tf(freqs):
    """
    Decomposition plot: IP, GAS, spring-box parasitic peaks and total horizontal/vertical transmissivity.
    (FIX BUG 11: plt.show() → savefig; FIX BUG 12: complete STYLE context)

    Essential difference from original version:
    - No longer display "spring-box low-pass stage" and "optical table low-pass stage"
    - Changed to display superposition mode of CoP main curve + parasitic peaks
    - Horizontal and vertical displayed separately (physically independent DOFs)
    """
    p = AEI_SAS_PARAMS

    T_ip  = np.abs(_cop_tf(freqs, p["f0h"], p["phi_h"], p["beta_h"]))
    T_gas = np.abs(_cop_tf(freqs, p["f0v"], p["phi_v"], p["beta_v"]))
    peak_h_damp   = _parasitic_peak(freqs, p["f_sb_h"], p["Q_sb_h_damped"],   0.25)
    peak_h_undamp = _parasitic_peak(freqs, p["f_sb_h"], p["Q_sb_h_undamped"], 0.25)
    peak_v        = _parasitic_peak(freqs, p["f_sb_v"], p["Q_sb_v"],          0.15)

    T_h_damp   = aei_sas_tf(freqs, dof="horizontal", tuned_damper=True)
    T_h_undamp = aei_sas_tf(freqs, dof="horizontal", tuned_damper=False)
    T_v        = aei_sas_tf(freqs, dof="vertical")

    with plt.rc_context(STYLE):    # FIX BUG 12
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # ── Left: Horizontal ──────────────────────────────────────────────────
        ax = axes[0]
        ax.loglog(freqs, T_ip,          color=PALETTE[0], lw=1.5, ls="--",
                  label="IP CoP (Main path)")
        ax.loglog(freqs, peak_h_undamp, color=PALETTE[2], lw=1.0, ls=":",
                  label="Spring-box 17 Hz peak (No damper, Q=20)")
        ax.loglog(freqs, peak_h_damp,   color=PALETTE[4], lw=1.0, ls=":",
                  label="Spring-box 17 Hz peak (With damper, Q=5)")
        ax.loglog(freqs, T_h_undamp,    color=PALETTE[2], lw=2.0,
                  label="Total horizontal transmissivity (No damper)")
        ax.loglog(freqs, T_h_damp,      color=PALETTE[1], lw=2.0,
                  label="Total horizontal transmissivity (With damper)")
        ax.axhline(p["beta_h"], color="#444c56", ls=":", lw=0.8)
        ax.text(2e-3, p["beta_h"]*1.5, f"CoP floor beta_h={p['beta_h']:.0e}",
                fontsize=6, color="#8b949e")
        ax.set_xlabel("Frequency  [Hz]")
        ax.set_ylabel("|T(f)|  (Displacement transmissivity amplitude)")
        ax.set_title("Horizontal isolation - IP + Spring-box", loc="left", fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, which="both")
        ax.set_xlim(1e-3, 1e3)

        # ── Right: Vertical ──────────────────────────────────────────────────
        ax = axes[1]
        ax.loglog(freqs, T_gas,  color=PALETTE[0], lw=1.5, ls="--",
                  label="GAS CoP (Main path)")
        ax.loglog(freqs, peak_v, color=PALETTE[4], lw=1.0, ls=":",
                  label="Spring-box 35 Hz peak (Q=8)")
        ax.loglog(freqs, T_v,    color=PALETTE[1], lw=2.0,
                  label="Total vertical transmissivity")
        ax.axhline(p["beta_v"], color="#444c56", ls=":", lw=0.8)
        ax.text(2e-3, p["beta_v"]*1.5, f"CoP floor beta_v={p['beta_v']:.0e}",
                fontsize=6, color="#8b949e")
        ax.set_xlabel("Frequency  [Hz]")
        ax.set_ylabel("|T(f)|  (Displacement transmissivity amplitude)")
        ax.set_title("Vertical isolation - GAS + Spring-box", loc="left", fontsize=9)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, which="both")
        ax.set_xlim(1e-3, 1e3)

        fig.suptitle("AEI-SAS transmissivity decomposition (Bergmann et al. 2018 model)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / "aei_sas_tf.png", dpi=150, bbox_inches="tight")  # FIX BUG 11
        plt.close(fig)
        print("Saved: figures/aei_sas_tf.png")


def plot_main_chain(freqs, nu0=2.82e14, L=0.1, alpha=0.3):
    """
    Four-panel plot: Each step of noise propagation chain.
    """
    taus = np.logspace(-2, 4, 300)

    Sx_in    = seismic_psd(freqs, "peterson_nlnm")
    Sx_si    = seismic_psd(freqs, "simple_1f2")
    T_h      = aei_sas_tf(freqs, dof="horizontal", tuned_damper=True)
    T_v      = aei_sas_tf(freqs, dof="vertical")
    Sres     = residual_psd(freqs, dof="horizontal", tuned_damper=True)
    Snu      = freq_noise_psd(freqs, Sres, nu0, L, alpha)
    adev     = adev_from_psd(freqs, Snu, taus, nu0)
    Snu_noiso = freq_noise_psd(freqs, Sx_in, nu0, L, alpha)
    adev_noiso = adev_from_psd(freqs, Snu_noiso, taus, nu0)

    p = AEI_SAS_PARAMS

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(14, 10))
        gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.38)

        # ── A: Seismic noise ─────────────────────────────────────────────────
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.loglog(freqs, np.sqrt(Sx_in), color=PALETTE[0], lw=1.8,
                   label="Peterson NLNM")
        ax0.loglog(freqs, np.sqrt(Sx_si), color=PALETTE[2], lw=1.2,
                   ls="--", label=r"Simple $1/f^2$")
        ax0.set_xlabel("Frequency  [Hz]")
        ax0.set_ylabel(r"$\sqrt{S_x}$  [m/√Hz]")
        ax0.set_title("A - Seismic ground noise", loc="left", fontsize=9)
        ax0.legend(fontsize=7)
        ax0.grid(True, which="both")

        # ── B: Transfer function ──────────────────────────────────────────────────
        ax1 = fig.add_subplot(gs[0, 1])
        ax1.loglog(freqs, T_h**2, color=PALETTE[1], lw=1.8,
                   label="Horizontal |T_h|2 (IP-dominated)")
        ax1.loglog(freqs, T_v**2, color=PALETTE[3], lw=1.5, ls="--",
                   label="Vertical |T_v|2 (GAS-dominated)")
        ax1.axhline(1.0, color="#444c56", ls="-", lw=0.7)
        ax1.axhline(p["beta_h"]**2, color=PALETTE[1], ls=":", lw=0.8, alpha=0.5)
        ax1.axhline(p["beta_v"]**2, color=PALETTE[3], ls=":", lw=0.8, alpha=0.5)
        ax1.set_xlabel("Frequency  [Hz]")
        ax1.set_ylabel(r"$|T(f)|^2$")
        ax1.set_title("B - AEI-SAS power transfer function", loc="left", fontsize=9)
        ax1.legend(fontsize=7)
        ax1.grid(True, which="both")

        # ── C: Frequency noise ─────────────────────────────────────────────────
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.loglog(freqs, np.sqrt(Snu), color=PALETTE[4], lw=1.8,
                   label="After isolation (Horizontal DOF)")
        ax2.loglog(freqs, np.sqrt(Snu_noiso), color=PALETTE[2], lw=1.0,
                   ls="--", alpha=0.7, label="No isolation")
        ax2.set_xlabel("Frequency  [Hz]")
        ax2.set_ylabel(r"$\sqrt{S_\nu}$  [Hz/√Hz]")
        ax2.set_title("C - Laser frequency noise ASD", loc="left", fontsize=9)
        ax2.legend(fontsize=7)
        ax2.grid(True, which="both")

        # ── D: Allan deviation ─────────────────────────────────────────────────
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.loglog(taus, adev,       color=PALETTE[0], lw=2.0,
                   label="AEI-SAS (With damper)")
        ax3.loglog(taus, adev_noiso, color=PALETTE[2], lw=1.2,
                   ls="--", alpha=0.8, label="No isolation")
        ax3.axhline(1e-15, color="#444c56", ls=":", lw=0.9)
        ax3.text(1.5e-2, 1.4e-15, r"$10^{-15}$ (Typical optical clock)",
                 fontsize=6, color="#8b949e")
        ax3.axhline(1e-16, color="#444c56", ls=":", lw=0.7)
        ax3.text(1.5e-2, 1.4e-16, r"$10^{-16}$ (State-of-the-art clock)",
                 fontsize=6, color="#8b949e")
        ax3.set_xlabel(r"Sampling time  $\tau$  [s]")
        ax3.set_ylabel(r"$\sigma_y(\tau)$")
        ax3.set_title("D - Allan deviation", loc="left", fontsize=9)
        ax3.legend(fontsize=7)
        ax3.grid(True, which="both")

        p_str = (f"AEI-SAS  |  "
                 f"$f_{{0h}}$={p['f0h']} Hz, $\\phi_h$=1/{int(1/p['phi_h'])}, $\\beta_h$={p['beta_h']:.0e}  |  "
                 f"$f_{{0v}}$={p['f0v']} Hz, $\\phi_v$=1/{int(1/p['phi_v'])}, $\\beta_v$={p['beta_v']:.0e}  |  "
                 f"L={L*100:.0f} cm, α={alpha}")
        fig.suptitle(p_str, fontsize=8, y=1.01)   # FIX BUG 9
        fig.savefig(OUT / "main_chain.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved: figures/main_chain.png")


def plot_sweep_damper(freqs, taus, nu0=2.82e14, L=0.1, alpha=0.3):
    """
    Compare effect of tuned damper on ADEV (with/without).
    """
    results = sweep_damper(freqs, taus, nu0=nu0, L=L, alpha=alpha)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        # Left: Residual vibration ASD
        ax0 = axes[0]
        for k, (label, _) in enumerate(results.items()):
            td = (k == 1)
            Sres = residual_psd(freqs, tuned_damper=td)
            ax0.loglog(freqs, np.sqrt(Sres), color=PALETTE[k], lw=1.8,
                       label=label)
        ax0.set_xlabel("Frequency  [Hz]")
        ax0.set_ylabel(r"$\sqrt{S_x^{\rm res}}$  [m/√Hz]")
        ax0.set_title("Residual vibration ASD (Horizontal)")
        ax0.legend(fontsize=8)
        ax0.grid(True, which="both")

        # Right: ADEV
        ax1 = axes[1]
        for k, (label, adev) in enumerate(results.items()):
            ax1.loglog(taus, adev, color=PALETTE[k], lw=1.8, label=label)
        ax1.axhline(1e-15, color="#444c56", ls=":", lw=0.9)
        ax1.set_xlabel(r"Sampling time  $\tau$  [s]")
        ax1.set_ylabel(r"$\sigma_y(\tau)$")
        ax1.set_title("Allan deviation vs Tuned damper")
        ax1.legend(fontsize=8)
        ax1.grid(True, which="both")

        fig.suptitle("Effect comparison: Spring-box tuned damper (FIX BUG 10)", fontsize=10)
        fig.tight_layout()
        fig.savefig(OUT / "sweep_damper.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved: figures/sweep_damper.png")


def plot_sweep_Q_sb(freqs, taus, Q_sb_list, nu0=2.82e14, L=0.1, alpha=0.3):
    """
    Scan Q value of spring-box parasitic mode to observe effect on ADEV (FIX BUG 7, 13).
    """
    results = sweep_Q_sb(freqs, taus, Q_sb_list, nu0=nu0, L=L, alpha=alpha)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 5))
        for k, (Q_val, adev) in enumerate(results.items()):
            ax.loglog(taus, adev, color=PALETTE[k % len(PALETTE)], lw=1.8,
                      label=f"$Q_{{\\rm sb}}$ = {Q_val}")
        ax.axhline(1e-15, color="#444c56", ls=":", lw=0.9)
        ax.set_xlabel(r"Sampling time  $\tau$  [s]")
        ax.set_ylabel(r"$\sigma_y(\tau)$")
        ax.set_title("ADEV vs Spring-box parasitic mode Q value (Horizontal, L=10 cm)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both")
        fig.tight_layout()
        fig.savefig(OUT / "sweep_Q_sb.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved: figures/sweep_Q_sb.png")


def plot_sweep_L(freqs, taus, L_list, nu0=2.82e14, alpha=0.3):
    """
    Scan cavity length L to observe effect on ADEV (FIX BUG 6).
    """
    results = sweep_L(freqs, taus, L_list, nu0=nu0, alpha=alpha)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 5))
        for k, (L, adev) in enumerate(results.items()):
            ax.loglog(taus, adev, color=PALETTE[k % len(PALETTE)], lw=1.8,
                      label=f"$L$ = {L*100:.0f} cm")
        ax.axhline(1e-15, color="#444c56", ls=":", lw=0.9)
        ax.set_xlabel(r"Sampling time  $\tau$  [s]")
        ax.set_ylabel(r"$\sigma_y(\tau)$")
        ax.set_title("ADEV vs Cavity length (AEI-SAS, Horizontal, With damper)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both")
        fig.tight_layout()
        fig.savefig(OUT / "sweep_L.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved: figures/sweep_L.png")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    freqs = np.logspace(-3, 3, 4000)   # [Hz], logarithmically uniform, critical for integration accuracy
    taus  = np.logspace(-2, 4,  300)   # [s]

    # ── Physical parameters ───────────────────────────────────────────────────
    lam0  = 1064e-9          # [m]  Nd:YAG laser wavelength
    c     = 2.998e8          # [m/s] speed of light
    nu0   = c / lam0         # ≈ 2.82e14 Hz
    L     = 0.10             # [m]  10 cm ULE spacer cavity
    alpha = 0.3              # Axial coupling coefficient

    # ── Print AEI-SAS parameters (FIX BUG 9) ─────────────────────────────────────
    p = AEI_SAS_PARAMS
    print("=" * 65)
    print("Seismic -> Optical Cavity Frequency Instability  (AEI-SAS)")
    print("=" * 65)
    print(f"  Laser frequency  nu0 = {nu0:.3e} Hz  (lam = {lam0*1e9:.0f} nm)")
    print(f"  Cavity length       L    = {L*100:.0f} cm")
    print(f"  Coupling coefficient alpha    = {alpha}")
    print()
    print("  AEI-SAS parameters (Bergmann et al. 2018):")
    print(f"  Horizontal IP: f0h={p['f0h']} Hz, phi_h=1/{int(1/p['phi_h'])}, beta_h={p['beta_h']:.0e}")
    print(f"  Vertical GAS:  f0v={p['f0v']} Hz, phi_v=1/{int(1/p['phi_v'])}, beta_v={p['beta_v']:.0e}")
    print(f"  Spring-box: Horizontal {p['f_sb_h']} Hz (Q_damp={p['Q_sb_h_damped']}, "
          f"Q_undamp={p['Q_sb_h_undamped']}), Vertical {p['f_sb_v']} Hz (Q={p['Q_sb_v']})")
    print()

    # ── Numeric summary ──────────────────────────────────────────────────────────
    Sx_in = seismic_psd(freqs, "peterson_nlnm")
    Sres  = residual_psd(freqs, dof="horizontal", tuned_damper=True)
    Snu   = freq_noise_psd(freqs, Sres, nu0, L, alpha)
    adev  = adev_from_psd(freqs, Snu, taus, nu0)

    mask    = (freqs >= 0.1) & (freqs <= 100)
    rms_in  = np.sqrt(_trapz(Sx_in[mask], freqs[mask]))
    rms_res = np.sqrt(_trapz(Sres[mask],  freqs[mask]))
    print(f"  Seismic RMS    (0.1-100 Hz) = {rms_in*1e9:.2f} nm")
    print(f"  Residual RMS   (0.1-100 Hz) = {rms_res*1e12:.3f} pm")
    print(f"  Isolation improvement ratio = {rms_in/rms_res:.0f}x")
    print()

    for tau_key in [0.1, 1.0, 10.0, 100.0]:
        idx = np.argmin(np.abs(taus - tau_key))
        print(f"  sigma_y(tau={tau_key:6.1f} s) = {adev[idx]:.2e}")
    print()

    # ── Generate figures ──────────────────────────────────────────────────────────
    print("Generating figures...")
    plot_aei_sas_tf(freqs)
    plot_main_chain(freqs, nu0=nu0, L=L, alpha=alpha)
    plot_sweep_damper(freqs, taus, nu0=nu0, L=L, alpha=alpha)

    Q_sb_list = [2, 5, 10, 20, 50]       # FIX BUG 13: Original Q_list defined but unused
    plot_sweep_Q_sb(freqs, taus, Q_sb_list, nu0=nu0, L=L, alpha=alpha)

    L_list = [0.05, 0.10, 0.20, 0.50]
    plot_sweep_L(freqs, taus, L_list, nu0=nu0, alpha=alpha)

    print(f"\nAll done. Figures saved to: {OUT.resolve()}")