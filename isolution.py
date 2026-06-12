"""
Seismic Noise Propagation to Optical Cavity Frequency Instability
=================================================================
Physical chain:
  Seismic noise PSD
    -> Isolation platform transfer function (2nd-order low-pass)
    -> Residual mechanical vibration PSD
    -> Optical cavity length fluctuation (δL)
    -> Laser frequency noise PSD (δν = ν₀/L · δL)
    -> Allan deviation σ_y(τ)

"""

import numpy as np
from scipy import integrate
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# ── Output directory ─────────────────────────────────────────────────────────
OUT = Path(__file__).parent.parent / "figures"
OUT.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════
# Part 1 — Seismic Noise Model
# ═══════════════════════════════════════════════════════════════════════════

def seismic_psd(freqs: np.ndarray, model: str = "peterson_nlnm") -> np.ndarray:
    """
    Return one-sided seismic displacement PSD [m²/Hz] vs frequency [Hz].

    Two models:
      'peterson_nlnm' — piecewise approximation of Peterson (1993) New Low
                        Noise Model, the standard reference for quiet sites.
      'simple_1f2'    — purely 1/f² spectrum, good enough for a first pass.

    The NLNM is expressed here as displacement PSD converted from the
    standard acceleration PSD via S_x = S_a / (2πf)⁴.
    """
    f = np.asarray(freqs, dtype=float)

    if model == "simple_1f2":
        # S_x(f) = A / f²   [m²/Hz]
        A = 1e-14  # amplitude tuned to give ~nm RMS above 1 Hz
        return A / (f ** 2 + 1e-30)

    elif model == "peterson_nlnm":
        # Piecewise acceleration PSD [m²/s⁴/Hz] from Peterson 1993 Table 1
        # converted to displacement: S_x = S_a / (2πf)⁴
        # Coefficients (period-based in original, converted here to frequency)
        log10_Pa = np.zeros_like(f)

        # Low-frequency microseismic noise (0.003 – 1 Hz range)
        mask_lf = f < 0.01
        mask_ms1 = (f >= 0.01) & (f < 0.07)
        mask_ms2 = (f >= 0.07) & (f < 0.13)  # primary microseismic peak
        mask_ms3 = (f >= 0.13) & (f < 0.3)  # secondary microseismic peak
        mask_hf = (f >= 0.3) & (f < 5.0)
        mask_vhf = f >= 5.0

        log10_Pa[mask_lf] = -166.7 + 16.73 * np.log10(1.0 / f[mask_lf])
        log10_Pa[mask_ms1] = -168.6 + 18.5 * np.log10(1.0 / f[mask_ms1])
        log10_Pa[mask_ms2] = -155.5 + 10.5 * np.log10(1.0 / f[mask_ms2])
        log10_Pa[mask_ms3] = -168.0 + 22.0 * np.log10(1.0 / f[mask_ms3])
        log10_Pa[mask_hf] = -194.0 + 30.0 * np.log10(1.0 / f[mask_hf])
        log10_Pa[mask_vhf] = -175.0 + 10.0 * np.log10(1.0 / f[mask_vhf])

        Sa = 10.0 ** (log10_Pa / 10.0)  # [m²/s⁴/Hz]
        Sx = Sa / (2 * np.pi * f) ** 4  # [m²/Hz]
        return Sx

    else:
        raise ValueError(f"Unknown seismic model: {model!r}")


# ═══════════════════════════════════════════════════════════════════════════
# Part 2 — Isolation Platform Transfer Function
# ═══════════════════════════════════════════════════════════════════════════

def second_order_tf(freqs, f0, Q):

    f = np.asarray(freqs)

    return (
        f0**2 /
        (
            f0**2 - f**2 + 1j*f*f0/Q
        )
    )


def ip_tf(freqs):
    return second_order_tf(freqs, 0.10, 30)


def gas_tf(freqs):
    return second_order_tf(freqs, 0.35, 50)


def spring_box_tf(freqs, magicwand=False):

    if magicwand:
        return second_order_tf(freqs, 15.0, 5)
    else:
        return second_order_tf(freqs, 15.0, 20)


def table_tf(freqs):
    return second_order_tf(freqs, 45.0, 15)

def aei_sas_tf(freqs, magicwand=False):

    H_ip = ip_tf(freqs)

    H_gas = gas_tf(freqs)

    H_sb = spring_box_tf(
        freqs,
        magicwand=magicwand
    )

    H_table = table_tf(freqs)

    return (
        H_ip
        * H_gas
        * H_sb
        * H_table
    )


def residual_psd(
        freqs,
        Sx_in,
        magicwand=True
):

    H = aei_sas_tf(
        freqs,
        magicwand=magicwand
    )

    return np.abs(H)**2 * Sx_in


# ═══════════════════════════════════════════════════════════════════════════
# Part 3 — Cavity Length → Frequency Noise
# ═══════════════════════════════════════════════════════════════════════════

def freq_noise_psd(freqs: np.ndarray,
                   Sx_res: np.ndarray,
                   nu0: float,
                   L: float,
                   alpha: float = 1.0) -> np.ndarray:
    """
    Convert residual displacement PSD to laser frequency noise PSD [Hz²/Hz].

    From ν = nc/2L  →  δν/ν₀ = −δL/L

    S_ν(f) = (ν₀ · α / L)² · S_x_res(f)

    Parameters
    ----------
    Sx_res : residual vibration PSD [m²/Hz]
    nu0    : laser carrier frequency [Hz]   (e.g. 2.82e14 for 1064 nm)
    L      : cavity length [m]
    alpha  : coupling coefficient (0–1); accounts for non-axial vibration
             or finite mirror-mount compliance.  Default 1 = worst case.
    """
    return (nu0 * alpha / L) ** 2 * Sx_res


# ═══════════════════════════════════════════════════════════════════════════
# Part 4 — Allan Deviation from Frequency Noise PSD
# ═══════════════════════════════════════════════════════════════════════════

def adev_from_psd(freqs: np.ndarray,
                  Snu: np.ndarray,
                  taus: np.ndarray,
                  nu0: float) -> np.ndarray:
    """
    Compute Allan deviation σ_y(τ) from one-sided frequency noise PSD.

    Exact formula (IEEE Std 1139):

        σ_y²(τ) = (2/ν₀²) ∫₀^∞ S_ν(f) · [sin⁴(πfτ) / (πfτ)²] df

    The integrand is the ADEV transfer function applied to S_ν(f).
    Numerical integration via the trapezoidal rule over log-spaced frequency.

    Parameters
    ----------
    freqs  : frequency array [Hz]   (must be log-spaced for accuracy)
    Snu    : one-sided frequency noise PSD [Hz²/Hz]
    taus   : averaging times [s]
    nu0    : laser frequency [Hz]

    Returns
    -------
    sigma_y : Allan deviation (dimensionless fractional frequency)
    """
    sigma_y = np.zeros(len(taus))

    for i, tau in enumerate(taus):
        # ADEV transfer function
        pft = np.pi * freqs * tau
        # Avoid divide-by-zero at f→0
        with np.errstate(invalid='ignore', divide='ignore'):
            kernel = np.where(
                pft < 1e-10,
                0.0,
                np.sin(pft) ** 4 / pft ** 2
            )
        integrand = Snu * kernel
        # Integrate using trapz in log-frequency space for accuracy
        integral = np.trapz(integrand, freqs)
        sigma_y[i] = np.sqrt(2.0 * integral) / nu0

    return sigma_y


# ═══════════════════════════════════════════════════════════════════════════
# Part 5 — Parameter Sweep Utilities
# ═══════════════════════════════════════════════════════════════════════════

def sweep_f0(freqs, taus, f0_list, Q=2.0,
             nu0=2.82e14, L=0.1, alpha=1.0,
             seismic_model="peterson_nlnm"):
    """
    Compute ADEV curves for a list of isolation resonance frequencies f0.
    Returns dict {f0: sigma_y array}.
    """
    results = {}
    for f0 in f0_list:
        Sres = residual_psd(freqs, f0, Q, seismic_model)
        Snu = freq_noise_psd(freqs, Sres, nu0, L, alpha)
        adev = adev_from_psd(freqs, Snu, taus, nu0)
        results[f0] = adev
    return results


def sweep_L(freqs, taus, L_list, f0=1.0, Q=2.0,
            nu0=2.82e14, alpha=1.0,
            seismic_model="peterson_nlnm"):
    """
    Compute ADEV curves for a list of cavity lengths.
    """
    results = {}
    for L in L_list:
        Sx_in = seismic_psd(freqs, seismic_model)

        Sres = residual_psd(
            freqs,
            Sx_in
        )
        Snu = freq_noise_psd(freqs, Sres, nu0, L, alpha)
        adev = adev_from_psd(freqs, Snu, taus, nu0)
        results[L] = adev
    return results


# ═══════════════════════════════════════════════════════════════════════════
# Part 6 — Plotting
# ═══════════════════════════════════════════════════════════════════════════

STYLE = {
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#0d1117",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#e6edf3",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.linewidth": 0.6,
    "text.color": "#e6edf3",
    "legend.facecolor": "#161b22",
    "legend.edgecolor": "#30363d",
    "font.family": "monospace",
}

PALETTE = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff", "#ffa657",
           "#79c0ff", "#56d364", "#ff7b72"]


def plot_main_chain(freqs,
                    nu0=2.82e14,
                    L=0.1,
                    alpha=1.0):
    """
    Four-panel figure showing each step in the noise propagation chain.
    """
    taus = np.logspace(-2, 4, 300)

    Sx_in = seismic_psd(freqs, "peterson_nlnm")
    Sx_si = seismic_psd(freqs, "simple_1f2")
    H = aei_sas_tf(freqs)
    Sres = residual_psd(freqs, Sx_in)
    Snu = freq_noise_psd(freqs, Sres, nu0, L, alpha)
    adev = adev_from_psd(freqs, Snu, taus, nu0)

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(14, 10))
        gs = gridspec.GridSpec(2, 2, hspace=0.42, wspace=0.38)

        # ── Panel A: Seismic PSD ─────────────────────────────────────────
        ax0 = fig.add_subplot(gs[0, 0])
        ax0.loglog(freqs, np.sqrt(Sx_in), color=PALETTE[0], lw=1.8,
                   label="Peterson NLNM")
        ax0.loglog(freqs, np.sqrt(Sx_si), color=PALETTE[2], lw=1.2,
                   ls="--", label="Simple 1/f²")
        ax0.set_xlabel("Frequency  [Hz]")
        ax0.set_ylabel(r"$\sqrt{S_x}$  [m/√Hz]")
        ax0.set_title("A — Seismic Ground Noise", loc="left", fontsize=9)
        ax0.legend(fontsize=7)
        ax0.grid(True, which="both")

        # ── Panel B: Transfer function |H(f)|² ──────────────────────────
        ax1 = fig.add_subplot(gs[0, 1])
        ax1.loglog(
            freqs,
            np.abs(H) ** 2,
            color=PALETTE[1],
            lw=1.8,
            label="AEI-SAS"
        )
        ax1.axhline(1.0, color="#444c56", ls="-", lw=0.7)
        ax1.set_xlabel("Frequency  [Hz]")
        ax1.set_ylabel(r"$|H(f)|^2$  [dimensionless]")
        ax1.set_title("B — Platform Transfer Function |H|²", loc="left", fontsize=9)
        ax1.legend(fontsize=7)
        ax1.grid(True, which="both")

        # ── Panel C: Frequency noise PSD ────────────────────────────────
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.loglog(freqs, np.sqrt(Snu), color=PALETTE[4], lw=1.8,
                   label="After isolation")
        # Also show noise without isolation
        Snu_noiso = freq_noise_psd(freqs, Sx_in, nu0, L, alpha)
        ax2.loglog(freqs, np.sqrt(Snu_noiso), color=PALETTE[2], lw=1.0,
                   ls="--", alpha=0.7, label="No isolation")
        ax2.set_xlabel("Frequency  [Hz]")
        ax2.set_ylabel(r"$\sqrt{S_\nu}$  [Hz/√Hz]")
        ax2.set_title("C — Laser Frequency Noise PSD", loc="left", fontsize=9)
        ax2.legend(fontsize=7)
        ax2.grid(True, which="both")

        # ── Panel D: Allan deviation ─────────────────────────────────────
        ax3 = fig.add_subplot(gs[1, 1])
        adev_noiso = adev_from_psd(freqs, Snu_noiso, taus, nu0)
        ax3.loglog(taus, adev, color=PALETTE[0], lw=2.0,
                   label="With isolation")
        ax3.loglog(taus, adev_noiso, color=PALETTE[2], lw=1.2,
                   ls="--", alpha=0.8, label="No isolation")
        # Reference lines for optical clocks
        ax3.axhline(1e-15, color="#444c56", ls=":", lw=0.9)
        ax3.text(1.2e-2, 1.3e-15, "10⁻¹⁵ (optical clock target)",
                 fontsize=6, color="#8b949e")
        ax3.set_xlabel(r"Averaging time  $\tau$  [s]")
        ax3.set_ylabel(r"$\sigma_y(\tau)$")
        ax3.set_title("D — Allan Deviation", loc="left", fontsize=9)
        ax3.legend(fontsize=7)
        ax3.grid(True, which="both")
        fig.suptitle(
            "AEI-SAS Seismic → Frequency Instability Chain",
            fontsize=10,
            y=1.01
        )
        fig.savefig(OUT / "main_chain.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved: figures/main_chain.png")




def plot_sweep_Q(freqs, taus, Q_list, f0=1.0, nu0=2.82e14, L=0.1):
    results = sweep_Q(freqs, taus, Q_list, f0=f0, nu0=nu0, L=L)

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 5))
        for k, (Q, adev) in enumerate(results.items()):
            c = PALETTE[k % len(PALETTE)]
            ax.loglog(taus, adev, color=c, lw=1.8, label=f"$Q$ = {Q}")

        ax.axhline(1e-15, color="#444c56", ls=":", lw=0.9)
        ax.set_xlabel(r"Averaging time  $\tau$  [s]")
        ax.set_ylabel(r"$\sigma_y(\tau)$")
        ax.set_title(f"ADEV vs Q Factor  ($f_0$={f0} Hz, $L$={L} m)")
        ax.legend(fontsize=8)
        ax.grid(True, which="both")
        fig.tight_layout()
        fig.savefig(OUT / "sweep_Q.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved: figures/sweep_Q.png")


def plot_sweep_L(freqs, taus, L_list, nu0=2.82e14):
    results = sweep_L(freqs, taus, L_list, f0=1.0, Q=2.0,
            nu0=2.82e14, alpha=1.0,
            seismic_model="peterson_nlnm")

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7, 5))
        for k, (L, adev) in enumerate(results.items()):
            c = PALETTE[k % len(PALETTE)]
            ax.loglog(taus, adev, color=c, lw=1.8, label=f"$L$ = {L * 100:.0f} cm")

        ax.axhline(1e-15, color="#444c56", ls=":", lw=0.9)
        ax.set_xlabel(r"Averaging time  $\tau$  [s]")
        ax.set_ylabel(r"$\sigma_y(\tau)$")
        ax.set_title(f"ADEV vs Cavity Length  AEI-SAS Model")
        ax.legend(fontsize=8)
        ax.grid(True, which="both")
        fig.tight_layout()
        fig.savefig(OUT / "sweep_L.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("Saved: figures/sweep_L.png")

def plot_aei_sas_tf(freqs):

    H_ip = ip_tf(freqs)

    H_gas = gas_tf(freqs)

    H_sb = spring_box_tf(freqs)

    H_table = table_tf(freqs)

    H_total = (
        H_ip
        * H_gas
        * H_sb
        * H_table
    )

    plt.figure(figsize=(8,5))

    plt.loglog(freqs,np.abs(H_ip),label='IP')

    plt.loglog(freqs,np.abs(H_gas),label='GAS')

    plt.loglog(freqs,np.abs(H_sb),label='Spring Box')

    plt.loglog(freqs,np.abs(H_table),label='Optical Table')

    plt.loglog(
        freqs,
        np.abs(H_total),
        lw=2,
        label='AEI-SAS Total'
    )

    plt.grid(True,which='both')

    plt.legend()

    plt.show()


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    # Frequency axis: 1 mHz to 1 kHz, log-spaced (critical for integration)
    freqs = np.logspace(-3, 3, 4000)  # [Hz]

    # Averaging time axis
    taus = np.logspace(-2, 4, 300)  # [s]

    # ── Physical parameters ───────────────────────────────────────────────
    # Laser: 1064 nm Nd:YAG (common in gravitational-wave / clock experiments)
    lam0 = 1064e-9  # [m]
    c = 2.998e8  # [m/s]
    nu0 = c / lam0  # ≈ 2.82e14 Hz

    # Cavity: 10 cm ULE spacer (typical for compact optical clock reference)
    L = 0.10  # [m]
    alpha = 0.3  # coupling: 30% of motion couples axially


    print("=" * 60)
    print("Seismic → Cavity Frequency Instability Simulation")
    print("=" * 60)
    print(f"  Laser freq   ν₀  = {nu0:.3e} Hz  (λ = {lam0 * 1e9:.0f} nm)")
    print(f"  Cavity length L  = {L * 100:.0f} cm")
    print(f"  Coupling     α   = {alpha}")
    print()

    # Quick summary numbers
    Sx_in = seismic_psd(freqs, "peterson_nlnm")
    Sres = residual_psd(freqs, Sx_in)
    Snu = freq_noise_psd(freqs, Sres, nu0, L, alpha)
    adev = adev_from_psd(freqs, Snu, taus, nu0)

    # RMS displacement before/after isolation (integrated 0.1–100 Hz)
    mask = (freqs >= 0.1) & (freqs <= 100)
    rms_in = np.sqrt(np.trapz(Sx_in[mask], freqs[mask]))
    rms_res = np.sqrt(np.trapz(Sres[mask], freqs[mask]))
    print(f"  Seismic RMS  (0.1–100 Hz)  = {rms_in * 1e9:.2f} nm")
    print(f"  Residual RMS (0.1–100 Hz)  = {rms_res * 1e12:.3f} pm")
    print(f"  Isolation improvement       = {rms_in / rms_res:.1f}×")
    print()

    # ADEV at key averaging times
    for tau_key in [0.1, 1.0, 10.0, 100.0]:
        idx = np.argmin(np.abs(taus - tau_key))
        print(f"  σ_y(τ={tau_key:6.1f} s) = {adev[idx]:.2e}")
    print()

    # ── Generate figures ─────────────────────────────────────────────────
    print("Generating figures...")
    plot_main_chain(
        freqs,
        nu0=nu0,
        L=L,
        alpha=alpha
    )


    Q_list = [0.5, 1.0, 2.0, 5.0, 10.0]

    L_list = [0.05, 0.10, 0.20, 0.50]
    plot_sweep_L(freqs, taus, L_list, nu0=2.82e14)

    plot_aei_sas_tf(freqs)

    print("\nAll done. Figures saved to ./figures/")
    print("Save path:", OUT.resolve())