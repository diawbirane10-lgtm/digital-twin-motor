#!/usr/bin/env python3
"""
================================================================================
MODULE 2 — ÉLECTRONIQUE
Hacheur 4 quadrants (pont en H) + MLI bipolaire
Simulation des commutations, calcul THD et ondulation du courant d'induit
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt


class HBridgePWM:
    """
    Pont en H alimenté par une source DC.
    Commande MLI bipolaire : tension de sortie = ±Vdc.
    """

    def __init__(self, Vdc: float, f_pwm: float, Ra: float, La: float, Ke: float = 0.0):
        self.Vdc = Vdc
        self.f_pwm = f_pwm
        self.T_pwm = 1.0 / f_pwm
        self.Ra = Ra
        self.La = La
        self.Ke = Ke

    # --------------------------------------------------------------------- #
    def carrier(self, t: np.ndarray) -> np.ndarray:
        """Porteuse triangulaire normalisée [-1, +1]."""
        phase = (t % self.T_pwm) / self.T_pwm
        return 1.0 - 4.0 * np.abs(phase - 0.5)

    # --------------------------------------------------------------------- #
    def pwm_voltage(self, t: np.ndarray, m: np.ndarray) -> np.ndarray:
        """
        m : index de modulation [-1, +1].
        Retourne tension instantanée : +Vdc si m ≥ porteuse, -Vdc sinon.
        Valeur moyenne = m * Vdc.
        """
        c = self.carrier(t)
        return np.where(m >= c, self.Vdc, -self.Vdc)

    # --------------------------------------------------------------------- #
    def simulate_current(self, t: np.ndarray, v_pwm: np.ndarray,
                         omega: float = 0.0, i0: float = 0.0) -> np.ndarray:
        """
        Résout : La·di/dt + Ra·i + Ke·ω = v_pwm(t)
        Euler explicite (suffisant car pas fixe très fin).
        """
        dt = t[1] - t[0]
        i = np.zeros_like(t)
        i[0] = i0
        E = self.Ke * omega
        for k in range(1, len(t)):
            di = (v_pwm[k - 1] - self.Ra * i[k - 1] - E) / self.La
            i[k] = i[k - 1] + dt * di
        return i

    # --------------------------------------------------------------------- #
    @staticmethod
    def compute_thd(signal: np.ndarray, dt: float, f_pwm: float) -> tuple:
        """
        FFT → THD du courant.
        Fondamentale = pic maximum dans la bande [0.8·f_pwm, 1.2·f_pwm]
        pour éviter les fuites numériques basses fréquences.
        """
        N = len(signal)
        fft = np.fft.rfft(signal)
        freqs = np.fft.rfftfreq(N, dt)
        amps = np.abs(fft) / N
        amps[1:] *= 2.0          # amplitude single-sided
        amps[0] = 0.0            # retirer DC

        # Recherche fondamentale autour de f_pwm
        band = (freqs >= 0.8 * f_pwm) & (freqs <= 1.2 * f_pwm)
        if np.any(band):
            idx_band = np.where(band)[0]
            fund_local = np.argmax(amps[idx_band])
            fund_idx = idx_band[fund_local]
        else:
            fund_idx = np.argmax(amps)

        fund_amp = amps[fund_idx]
        fund_freq = freqs[fund_idx]

        power_total = np.sum(amps ** 2)
        power_fund = fund_amp ** 2
        thd = np.sqrt(max(power_total - power_fund, 0.0)) / fund_amp if fund_amp > 0 else 0.0
        return thd, freqs, amps, fund_freq, fund_amp

    # --------------------------------------------------------------------- #
    @staticmethod
    def ripple_metrics(i: np.ndarray) -> tuple:
        """Ondulation : crête-crête et RMS de la composante AC."""
        i_avg = np.mean(i)
        i_ac = i - i_avg
        ripple_pp = np.max(i) - np.min(i)
        ripple_rms = np.sqrt(np.mean(i_ac ** 2))
        return ripple_pp, ripple_rms, i_avg


# ============================================================================ #
# VISUALISATION
# ============================================================================ #
def plot_pwm_analysis(t, carrier, v_pwm, i, m_arr, f_pwm,
                      thd, freqs, amps, fund_freq, fund_amp,
                      iavg1, iavg2, rpp1, save_path=None):
    """Figure matplotlib 3×2 avec zooms et spectre."""
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.25)

    # 1. Porteuse & commande (zoom 5 périodes)
    ax1 = fig.add_subplot(gs[0, 0])
    zoom_ms = 5 * 1000 / f_pwm
    mask_z = t * 1000 <= zoom_ms
    ax1.plot(t[mask_z] * 1000, carrier[mask_z], 'k--', lw=0.8, alpha=0.6, label='Porteuse')
    ax1.plot(t[mask_z] * 1000, m_arr[mask_z], 'r-', lw=1.5, label='Commande $m$')
    ax1.set_xlim([0, zoom_ms])
    ax1.set_ylim([-1.2, 1.2])
    ax1.set_xlabel('Temps [ms]')
    ax1.set_ylabel('Amplitude normalisée')
    ax1.set_title('MLI — Porteuse & signal de commande (zoom)')
    ax1.legend(loc='upper right')
    ax1.grid(True, ls='--', alpha=0.4)

    # 2. Tension PWM (zoom)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(t[mask_z] * 1000, v_pwm[mask_z], color='#1f77b4', lw=1.0)
    ax2.set_xlim([0, zoom_ms])
    ax2.set_xlabel('Temps [ms]')
    ax2.set_ylabel('Tension [V]')
    ax2.set_title('$v_{pwm}(t)$ — Tension de sortie hacheur')
    ax2.grid(True, ls='--', alpha=0.4)

    # 3. Courant complet (2 phases)
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(t * 1000, i, color='#d62728', lw=1.0, label='$i_a(t)$')
    ax3.axvline(60, color='gray', ls=':', lw=1.0, label='Changement $m$')
    ax3.axhline(iavg1, color='C0', ls='--', lw=1.0, label=f'$I_{{moy}}$ ph1 = {iavg1:.2f} A')
    ax3.axhline(iavg2, color='C2', ls='--', lw=1.0, label=f'$I_{{moy}}$ ph2 = {iavg2:.2f} A')
    ax3.set_xlabel('Temps [ms]')
    ax3.set_ylabel('Courant [A]')
    ax3.set_title('Courant d\'induit — Régime établi & transition')
    ax3.legend(loc='center right')
    ax3.grid(True, ls='--', alpha=0.4)

    # 4. Zoom ondulation phase 1
    ax4 = fig.add_subplot(gs[2, 0])
    n_pts = int(5 * 1000 / f_pwm / ((t[1] - t[0]) * 1000))
    start = len(i) // 2 - n_pts
    end = len(i) // 2
    ax4.plot(t[start:end] * 1000, i[start:end], color='#2ca02c', lw=1.5)
    ax4.set_xlabel('Temps [ms]')
    ax4.set_ylabel('Courant [A]')
    ax4.set_title(f'Zoom ondulation — Phase 1 ($m$=0.90)\nTHD={thd*100:.1f}%, ripple={rpp1:.3f} A')
    ax4.grid(True, ls='--', alpha=0.4)

    # 5. Spectre FFT phase 1
    ax5 = fig.add_subplot(gs[2, 1])
    f_max = 5 * f_pwm
    mask_f = freqs <= f_max
    ax5.stem(freqs[mask_f] / 1000, amps[mask_f], basefmt=' ', linefmt='C0-', markerfmt='C0o')
    ax5.axvline(fund_freq / 1000, color='r', ls='--', lw=1.0,
                label=f'Fondamentale {fund_freq / 1000:.1f} kHz')
    ax5.set_xlabel('Fréquence [kHz]')
    ax5.set_ylabel('Amplitude [A]')
    ax5.set_title(f'Spectre courant — THD = {thd * 100:.1f} %')
    ax5.legend()
    ax5.grid(True, ls='--', alpha=0.4)

    fig.suptitle('Module 2 — Hacheur 4 Quadrants & MLI bipolaire',
                 fontsize=14, fontweight='bold')
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


# ============================================================================ #
# TEST INDÉPENDANT
# ============================================================================ #
if __name__ == "__main__":
    # Paramètres cohérents avec Module 1
    Vdc = 220.0
    f_pwm = 10e3
    Ra, La = 1.5, 0.02
    Ke = 220.0 / (1500.0 * 2 * np.pi / 60)   # 1.401 V/(rad/s)
    E = 180.0                                 # FEM (omega ≈ 128 rad/s)
    omega = E / Ke

    hacheur = HBridgePWM(Vdc, f_pwm, Ra, La, Ke)

    # Pas de temps : 1 µs = T_pwm/100 (résolution suffisante, moyenne exacte)
    dt = hacheur.T_pwm / 100.0
    T_phase = 60e-3          # 60 ms ≈ 4.5τ électrique

    # Phase 1 : m=0.90 → V_moy=198 V → I≈(198-180)/1.5 = 12 A (moteur)
    t1 = np.arange(0, T_phase, dt)
    m1 = np.full_like(t1, 0.90)
    v1 = hacheur.pwm_voltage(t1, m1)
    i1 = hacheur.simulate_current(t1, v1, omega=omega, i0=0.0)

    # Phase 2 : m=0.60 → V_moy=132 V → I≈(132-180)/1.5 = -32 A (freinage)
    t2 = np.arange(0, T_phase, dt)
    m2 = np.full_like(t2, 0.60)
    v2 = hacheur.pwm_voltage(t2, m2)
    i2 = hacheur.simulate_current(t2, v2, omega=omega, i0=i1[-1])

    # Concaténation
    t = np.concatenate([t1, t1[-1] + dt + t2])
    m = np.concatenate([m1, m2])
    carrier = np.concatenate([hacheur.carrier(t1), hacheur.carrier(t2)])
    v_pwm = np.concatenate([v1, v2])
    i = np.concatenate([i1, i2])

    # Analyse sur les 10 derniers ms de chaque phase (100 périodes PWM exactes)
    win = int(10e-3 / dt)

    i_p1 = i1[-win:]
    i_p2 = i2[-win:]

    thd1, freqs1, amps1, ff1, fa1 = HBridgePWM.compute_thd(i_p1, dt, f_pwm)
    rpp1, rrms1, iavg1 = HBridgePWM.ripple_metrics(i_p1)

    thd2, freqs2, amps2, ff2, fa2 = HBridgePWM.compute_thd(i_p2, dt, f_pwm)
    rpp2, rrms2, iavg2 = HBridgePWM.ripple_metrics(i_p2)

    # Affichage
    fig = plot_pwm_analysis(t, carrier, v_pwm, i, m, f_pwm,
                            thd1, freqs1, amps1, ff1, fa1,
                            iavg1, iavg2, rpp1,
                            save_path='module2_hacheur_mli.png')
    plt.show()

    print("\n=== RÉSULTATS MODULE 2 ===")
    print(f"Tension bus DC         : {Vdc:.0f} V")
    print(f"Fréquence MLI          : {f_pwm / 1e3:.0f} kHz")
    print(f"FEM moteur E=Ke·ω      : {E:.1f} V  (ω={omega:.1f} rad/s)")
    print(f"\n--- Phase 1 : m = 0.90 (V_moy = +{0.90 * Vdc:.0f} V) ---")
    print(f"Courant moyen          : {iavg1:.2f} A  (théorie: {(0.90 * Vdc - E) / Ra:.2f} A)")
    print(f"Ondulation crête-crête : {rpp1:.3f} A")
    print(f"Ondulation RMS         : {rrms1:.3f} A")
    print(f"THD courant            : {thd1 * 100:.1f} %")
    print(f"\n--- Phase 2 : m = 0.60 (V_moy = +{0.60 * Vdc:.0f} V) ---")
    print(f"Courant moyen          : {iavg2:.2f} A  (théorie: {(0.60 * Vdc - E) / Ra:.2f} A)")
    print(f"Ondulation crête-crête : {rpp2:.3f} A")
    print(f"Ondulation RMS         : {rrms2:.3f} A")
    print(f"THD courant            : {thd2 * 100:.1f} %")