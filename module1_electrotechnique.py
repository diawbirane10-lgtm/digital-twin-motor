#!/usr/bin/env python3
"""
================================================================================
MODULE 1 — ÉLECTROTECHNIQUE
Modèle numérique d'un moteur DC à excitation séparée (indépendante)
Simulation par Runge-Kutta (scipy.integrate.solve_ivp)
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp


class DCMotor:
    """
    Moteur DC industriel ~2.2 kW, 220 V, 1500 tr/min.
    Équations d'état :
        di/dt = (Va - Ra·i - Ke·ω) / La
        dω/dt = (Kt·i - f·ω - Tl) / J
    """

    def __init__(self):
        # --- Nominal (plaque signalétique) ---
        self.Pn = 2200.0                      # Puissance nominale [W]
        self.Un = 220.0                       # Tension nominale [V]
        self.In = 12.0                        # Courant nominal [A]
        self.n_n = 1500.0                     # Vitesse nominale [tr/min]
        self.omega_n = self.n_n * 2 * np.pi / 60   # [rad/s]

        # --- Électriques ---
        self.Ra = 1.5                         # Résistance d'induit [Ω]
        self.La = 0.02                        # Inductance d'induit [H]
        self.Ke = self.Un / self.omega_n      # Const. f.e.m. [V/(rad/s)]
        self.Kt = self.Ke                     # Const. de couple [N·m/A] (SI)

        # --- Mécaniques ---
        self.J = 0.05                         # Inertie [kg·m²]
        self.f = 0.01                         # Frottement visqueux [N·m·s/rad]

    # --------------------------------------------------------------------- #
    def dynamics(self, t: float, state: list, Va: float, Tl: float) -> list:
        """Équations d'état non-linéaires (affine en réalité)."""
        i, omega = state
        di_dt = (Va - self.Ra * i - self.Ke * omega) / self.La
        domega_dt = (self.Kt * i - self.f * omega - Tl) / self.J
        return [di_dt, domega_dt]

    # --------------------------------------------------------------------- #
    def simulate(self, t_span: tuple, y0: list, Va: float, Tl: float,
                 t_eval: np.ndarray = None, method: str = 'RK45'):
        """
        Résolution ODE par solve_ivp (RK45 = Runge-Kutta-Fehlberg adaptatif,
        équivalent RK4 d'ordre 5 avec pas adaptatif — plus robuste qu'un RK4
        fixe pour ce type de système raide/inductif).
        """
        sol = solve_ivp(
            fun=lambda t, y: self.dynamics(t, y, Va, Tl),
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method=method,
            dense_output=True
        )
        if not sol.success:
            raise RuntimeError(f"solve_ivp a échoué : {sol.message}")
        return sol

    # --------------------------------------------------------------------- #
    def compute_derived(self, i: np.ndarray, omega: np.ndarray,
                        Va: float) -> tuple:
        """Grandeurs dérivées : Tem, P_elec, P_meca, rendement η."""
        Tem = self.Kt * i
        P_elec = Va * i
        P_meca = Tem * omega
        # Éviter division par zéro au démarrage
        eta = np.where(np.abs(P_elec) > 1.0, P_meca / P_elec, 0.0)
        return Tem, P_elec, P_meca, eta


# ============================================================================ #
# VISUALISATION
# ============================================================================ #
def plot_results(t, i, omega, Tem, P_elec, P_meca, eta, save_path=None):
    """Figure matplotlib soignée : 2×3 subplots avec unités et grilles."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), dpi=100)
    fig.suptitle("Module 1 — Simulation Moteur DC", fontsize=14, fontweight='bold')

    # Courant
    ax = axes[0, 0]
    ax.plot(t, i, color='#1f77b4', lw=1.5)
    ax.set_xlabel('Temps [s]'); ax.set_ylabel('Courant [A]')
    ax.set_title('$i_a(t)$ — Courant induit')
    ax.grid(True, ls='--', alpha=0.4)

    # Vitesse (tr/min pour lisibilité)
    ax = axes[0, 1]
    ax.plot(t, omega * 60 / (2 * np.pi), color='#d62728', lw=1.5)
    ax.set_xlabel('Temps [s]'); ax.set_ylabel('Vitesse [tr/min]')
    ax.set_title('$n(t)$ — Vitesse rotation')
    ax.grid(True, ls='--', alpha=0.4)

    # Couple
    ax = axes[0, 2]
    ax.plot(t, Tem, color='#2ca02c', lw=1.5)
    ax.set_xlabel('Temps [s]'); ax.set_ylabel('Couple [N·m]')
    ax.set_title('$T_{em}(t)$ — Couple électromagnétique')
    ax.grid(True, ls='--', alpha=0.4)

    # Puissance électrique
    ax = axes[1, 0]
    ax.plot(t, P_elec, color='#9467bd', lw=1.5)
    ax.set_xlabel('Temps [s]'); ax.set_ylabel('Puissance [W]')
    ax.set_title('$P_{elec}(t)$ — Puissance électrique')
    ax.grid(True, ls='--', alpha=0.4)

    # Puissance mécanique
    ax = axes[1, 1]
    ax.plot(t, P_meca, color='#ff7f0e', lw=1.5)
    ax.set_xlabel('Temps [s]'); ax.set_ylabel('Puissance [W]')
    ax.set_title('$P_{meca}(t)$ — Puissance mécanique')
    ax.grid(True, ls='--', alpha=0.4)

    # Rendement
    ax = axes[1, 2]
    ax.plot(t, eta * 100, color='#333333', lw=1.5)
    ax.set_xlabel('Temps [s]'); ax.set_ylabel('Rendement [%]')
    ax.set_title(r'$\eta(t)$ — Rendement')
    ax.set_ylim(0, 100)
    ax.grid(True, ls='--', alpha=0.4)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    return fig


# ============================================================================ #
# TEST INDÉPENDANT
# ============================================================================ #
if __name__ == "__main__":
    motor = DCMotor()

    # Scénario : démarrage à vide puis application charge à t=1 s
    t_end = 3.0
    t_eval = np.linspace(0, t_end, 3000)

    # Couple de charge variable (échelon à 1 s)
    def Tl_profile(t):
        return 5.0 if t >= 1.0 else 0.0

    # Simulation avec charge variable → utiliser dense_output + manual step
    # pour gérer le couple discontinu, ou bien solve_ivp avec events.
    # Ici : approche simple par deux simulations concaténées.
    
    # Phase 1 : démarrage à vide (0 → 1 s)
    sol1 = motor.simulate((0, 1.0), [0.0, 0.0], Va=220.0, Tl=0.0,
                          t_eval=np.linspace(0, 1.0, 1000))
    # Phase 2 : avec charge (1 s → 3 s)
    sol2 = motor.simulate((1.0, t_end),
                          [sol1.y[0, -1], sol1.y[1, -1]],
                          Va=220.0, Tl=5.0,
                          t_eval=np.linspace(1.0, t_end, 2000))

    # Concaténation
    t = np.concatenate([sol1.t, sol2.t])
    i = np.concatenate([sol1.y[0, :], sol2.y[0, :]])
    omega = np.concatenate([sol1.y[1, :], sol2.y[1, :]])

    Tem, P_elec, P_meca, eta = motor.compute_derived(i, omega, Va=220.0)

    fig = plot_results(t, i, omega, Tem, P_elec, P_meca, eta,
                       save_path='module1_dc_motor.png')
    plt.show()

    print("\n=== RÉSULTATS MODULE 1 ===")
    print(f"Vitesse nominale théorique : {motor.omega_n*60/(2*np.pi):.1f} tr/min")
    print(f"Vitesse finale simulation  : {omega[-1]*60/(2*np.pi):.1f} tr/min")
    print(f"Courant final              : {i[-1]:.2f} A")
    print(f"Couple final               : {Tem[-1]:.2f} N·m")
    print(f"Rendement final            : {eta[-1]*100:.1f} %")