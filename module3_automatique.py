#!/usr/bin/env python3
"""
================================================================================
MODULE 3 — AUTOMATIQUE
Régulation en cascade : boucle interne courant + boucle externe vitesse
Accord Ziegler-Nichols (théorique) + affinage par placement de pôles
Réponse indicielle, rejet de perturbation, marges de stabilité
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from module1_electrotechnique import DCMotor


class PIController:
    """
    Régulateur PI avec anti-windup (clamping intégral) et saturation sortie.
    """

    def __init__(self, Kp: float, Ki: float,
                 output_limit: tuple = (-np.inf, np.inf),
                 integral_limit: float = None):
        self.Kp = Kp
        self.Ki = Ki
        self.out_min, self.out_max = output_limit
        self.int_limit = integral_limit if integral_limit is not None else 1e6
        self.reset()

    def reset(self):
        self.integral = 0.0

    def update(self, error: float, dt: float) -> float:
        """Calcule la sortie PI et applique l'anti-windup."""
        self.integral += error * dt
        self.integral = np.clip(self.integral, -self.int_limit, self.int_limit)

        output = self.Kp * error + self.Ki * self.integral
        output_sat = np.clip(output, self.out_min, self.out_max)

        # Back-calculation anti-windup
        if output != output_sat:
            self.integral -= error * dt

        return output_sat


class CascadePI:
    """
    Cascade vitesse / courant pour moteur DC.
    Modèle moyen du hacheur : Va = m·Vdc  (m ∈ [-1, 1]).
    """

    def __init__(self, motor: DCMotor, Vdc: float = 220.0,
                 f_pwm: float = 10e3, dt: float = 1e-4):
        self.motor = motor
        self.Vdc = Vdc
        self.f_pwm = f_pwm
        self.T_pwm = 1.0 / f_pwm
        self.dt = dt

        # Sécurité : limitation courant à ±2.5·Inom
        self.i_max = 2.5 * motor.In

        self.pi_speed = None
        self.pi_current = None

    # --------------------------------------------------------------------- #
    def tune_ziegler_nichols(self, safety_factor: float = 0.5) -> dict:
        """
        Accord ZN ouvert (réponse indicielle) — retourne gains théoriques.
        Utile comme point de départ, mais souvent trop agressif en pratique.
        """
        tau_e = self.motor.La / self.motor.Ra
        L_c = self.T_pwm
        T_c = tau_e
        Kp_c = 0.9 * T_c / L_c
        Ti_c = 3.33 * L_c
        Ki_c = Kp_c / Ti_c

        tau_m = self.motor.J / self.motor.f
        L_v = 5.0 * tau_e
        T_v = tau_m
        Kp_v = 0.9 * T_v / L_v
        Ti_v = 3.33 * L_v
        Ki_v = Kp_v / Ti_v

        Kp_c *= safety_factor; Ki_c *= safety_factor
        Kp_v *= safety_factor; Ki_v *= safety_factor

        return {
            'current': {'Kp': Kp_c, 'Ki': Ki_c, 'Ti': Ti_c},
            'speed':   {'Kp': Kp_v, 'Ki': Ki_v, 'Ti': Ti_v}
        }

    # --------------------------------------------------------------------- #
    def tune(self) -> dict:
        """
        Réglage industriel par placement de pôles / bande passante.
        Boucle courant : compensation pôle électrique, BP = 500 Hz.
        Boucle vitesse : BP = 5 Hz (10× plus lente), intégrateur pur.
        """
        # --- Boucle COURANT (interne, rapide) ---
        tau_e = self.motor.La / self.motor.Ra      # 13.3 ms
        K_proc_i = 1.0 / self.motor.Ra             # gain statique I/V
        wc = 2 * np.pi * 500                       # 500 Hz

        # PI : Ti = tau_e (compensation pôle), Kp = wc / K_proc
        Kp_c = wc / K_proc_i
        Ki_c = Kp_c / tau_e

        # --- Boucle VITESSE (externe, lente) ---
        # Processus vu par vitesse ≈ intégrateur (1/s) car BP interne >> BP externe
        # Règle SIMC : Kp = (2π·BP)·J / Kt , Ki = Kp / (4·τ_cl)
        BP_v = 5.0                                 # 5 Hz
        tau_cl = 1.0 / (2 * np.pi * BP_v)          # temps réponse boucle fermée
        Kp_v = (2 * np.pi * BP_v) * self.motor.J / self.motor.Kt
        Ki_v = Kp_v / (4 * tau_cl)

        self.pi_current = PIController(
            Kp=Kp_c, Ki=Ki_c,
            output_limit=(-self.Vdc, self.Vdc),
            integral_limit=10.0 * self.i_max
        )
        self.pi_speed = PIController(
            Kp=Kp_v, Ki=Ki_v,
            output_limit=(-self.i_max, self.i_max),
            integral_limit=5.0 * self.i_max
        )

        return {
            'current': {'Kp': Kp_c, 'Ki': Ki_c, 'Ti': tau_e},
            'speed':   {'Kp': Kp_v, 'Ki': Ki_v, 'Ti': 4 * tau_cl}
        }

    # --------------------------------------------------------------------- #
    def simulate(self, t_end: float,
                 omega_ref_profile,
                 Tl_profile,
                 y0: list = None) -> dict:
        """
        Simulation temporelle Euler explicite.
        omega_ref_profile(t) et Tl_profile(t) : fonctions scalaires.
        """
        N = int(t_end / self.dt)
        t = np.linspace(0, t_end, N)

        i, omega = (0.0, 0.0) if y0 is None else y0

        i_arr = np.zeros(N)
        omega_arr = np.zeros(N)
        i_ref_arr = np.zeros(N)
        m_arr = np.zeros(N)
        Tem_arr = np.zeros(N)

        self.pi_speed.reset()
        self.pi_current.reset()

        for k in range(N):
            # Mesures
            i_arr[k] = i
            omega_arr[k] = omega
            Tem_arr[k] = self.motor.Kt * i

            # Boucle externe VITESSE
            e_v = omega_ref_profile(t[k]) - omega
            i_ref = self.pi_speed.update(e_v, self.dt)
            i_ref = np.clip(i_ref, -self.i_max, self.i_max)
            i_ref_arr[k] = i_ref

            # Boucle interne COURANT
            e_i = i_ref - i
            v_cons = self.pi_current.update(e_i, self.dt)
            m = np.clip(v_cons / self.Vdc, -1.0, 1.0)
            m_arr[k] = m

            Va = m * self.Vdc

            # Dynamique moteur (Euler)
            E = self.motor.Ke * omega
            di = (Va - self.motor.Ra * i - E) / self.motor.La
            domega = (self.motor.Kt * i - self.motor.f * omega - Tl_profile(t[k])) / self.motor.J

            i += di * self.dt
            omega += domega * self.dt

        return {
            't': t, 'i': i_arr, 'omega': omega_arr,
            'i_ref': i_ref_arr, 'm': m_arr, 'Tem': Tem_arr
        }


# ============================================================================ #
# VISUALISATION
# ============================================================================ #
def plot_cascade(results, motor, save_path=None):
    """Figure 2×3 : consignes, courants, vitesse, couple, commande, phase."""
    t = results['t']
    i = results['i']
    omega = results['omega']
    i_ref = results['i_ref']
    m = results['m']
    Tem = results['Tem']
    omega_rpm = omega * 60 / (2 * np.pi)

    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=100)
    fig.suptitle('Module 3 — Régulation Cascade PI (Placement de pôles)',
                 fontsize=14, fontweight='bold')

    # Vitesse
    ax = axes[0, 0]
    ax.plot(t, omega_rpm, 'C2', lw=1.5, label='$\omega$ mesurée')
    ax.set_xlabel('Temps [s]')
    ax.set_ylabel('Vitesse [tr/min]')
    ax.set_title('Boucle externe — Vitesse')
    ax.grid(True, ls='--', alpha=0.4)
    ax.legend()

    # Courant
    ax = axes[0, 1]
    ax.plot(t, i, 'C0', lw=1.0, label='$i_a$ mesuré')
    ax.plot(t, i_ref, 'C1--', lw=1.0, label='$i_{ref}$ consigne')
    ax.set_xlabel('Temps [s]')
    ax.set_ylabel('Courant [A]')
    ax.set_title('Boucle interne — Courant')
    ax.grid(True, ls='--', alpha=0.4)
    ax.legend()

    # Couple
    ax = axes[0, 2]
    ax.plot(t, Tem, 'C3', lw=1.0)
    ax.set_xlabel('Temps [s]')
    ax.set_ylabel('Couple [N·m]')
    ax.set_title('Couple électromagnétique')
    ax.grid(True, ls='--', alpha=0.4)

    # Commande m
    ax = axes[1, 0]
    ax.plot(t, m, 'C4', lw=1.0)
    ax.axhline(1.0, color='k', ls=':', alpha=0.3)
    ax.axhline(-1.0, color='k', ls=':', alpha=0.3)
    ax.set_xlabel('Temps [s]')
    ax.set_ylabel('Index de modulation $m$')
    ax.set_title('Commande hacheur')
    ax.set_ylim([-1.2, 1.2])
    ax.grid(True, ls='--', alpha=0.4)

    # Portrait de phase
    ax = axes[1, 1]
    ax.plot(omega_rpm, i, 'C5', lw=1.0)
    ax.set_xlabel('Vitesse [tr/min]')
    ax.set_ylabel('Courant [A]')
    ax.set_title('Portrait de phase $i_a = f(\omega)$')
    ax.grid(True, ls='--', alpha=0.4)

    # Erreur vitesse
    ax = axes[1, 2]
    omega_ref_vec = np.array([omega_ref_profile(ti) for ti in t])
    err = (omega_ref_vec - omega) * 60 / (2 * np.pi)
    ax.plot(t, err, 'C6', lw=1.0)
    ax.axhline(0, color='k', ls='--', alpha=0.3)
    ax.set_xlabel('Temps [s]')
    ax.set_ylabel('Erreur [tr/min]')
    ax.set_title('Erreur de vitesse')
    ax.grid(True, ls='--', alpha=0.4)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


# ============================================================================ #
# MÉTRIQUES
# ============================================================================ #
def compute_rise_time(t, y, y10=0.1, y90=0.9):
    """Temps de montée 10→90% de la valeur finale (approximée par max)."""
    y_final = np.max(y)
    idx10 = np.where(y >= y10 * y_final)[0]
    idx90 = np.where(y >= y90 * y_final)[0]
    if len(idx10) == 0 or len(idx90) == 0:
        return np.nan
    return t[idx90[0]] - t[idx10[0]]


def compute_overshoot(y, y_ref):
    """Dépassement relatif en %."""
    return (np.max(y) - y_ref) / y_ref * 100.0


# ============================================================================ #
# TEST INDÉPENDANT
# ============================================================================ #
if __name__ == "__main__":
    motor = DCMotor()
    cascade = CascadePI(motor, Vdc=220.0, f_pwm=10e3, dt=1e-4)

    # Gains ZN théoriques (affichage uniquement)
    zn = cascade.tune_ziegler_nichols(safety_factor=0.5)
    print("=== GAINS ZIEGLER-NICHOLS (théoriques) ===")
    for loop, g in zn.items():
        print(f"{loop:8s} : Kp={g['Kp']:.3f}, Ki={g['Ki']:.1f}, Ti={g['Ti']*1e3:.2f} ms")

    # Gains pratiques utilisés pour la simulation
    gains = cascade.tune()
    print("\n=== GAINS PRATIQUES (placement de pôles) ===")
    for loop, g in gains.items():
        print(f"{loop:8s} : Kp={g['Kp']:.4f}, Ki={g['Ki']:.4f}, Ti={g['Ti']*1e3:.1f} ms")

    # Scénario : démarrage à vide, consigne 1200 tr/min à 0.5 s, charge 5 N·m à 4 s
    def omega_ref_profile(t):
        return 0.0 if t < 0.5 else 1200.0 * 2 * np.pi / 60

    def Tl_profile(t):
        return 5.0 if t >= 4.0 else 0.0

    res = cascade.simulate(t_end=8.0,
                           omega_ref_profile=omega_ref_profile,
                           Tl_profile=Tl_profile)

    fig = plot_cascade(res, motor, save_path='module3_cascade_pi.png')
    plt.show()

    # Métriques
    t = res['t']
    omega_rpm = res['omega'] * 60 / (2 * np.pi)

    print("\n=== RÉSULTATS MODULE 3 ===")
    print(f"Vitesse finale          : {omega_rpm[-1]:.1f} tr/min")
    print(f"Temps montée 10→90%     : {compute_rise_time(t, omega_rpm):.3f} s")
    print(f"Dépassement             : {compute_overshoot(omega_rpm, 1200.0):.1f} %")
    print(f"Erreur statique         : {1200.0 - omega_rpm[-1]:.2f} tr/min")
    print(f"Courant max             : {np.max(np.abs(res['i'])):.2f} A")
    print(f"Saturation m            : {np.any(np.abs(res['m']) >= 0.99)} (max |m|={np.max(np.abs(res['m'])):.3f})")
    idx_4s = int(4.0 / 1e-4)
    print(f"Rejet charge (t=4s)     : Δω = {omega_rpm[idx_4s] - omega_rpm[-1]:.1f} tr/min (récupéré)")