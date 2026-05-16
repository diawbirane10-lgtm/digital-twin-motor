#!/usr/bin/env python3
"""
================================================================================
MODULE 4 — INFORMATIQUE INDUSTRIELLE
Interface HMI avec CustomTkinter (look moderne et fluide)
Scénarios prédéfinis auto + Mode manuel + Horloge + Chrono + Export CSV
================================================================================
"""

import customtkinter as ctk
import tkinter as tk
from tkinter import messagebox, filedialog
import numpy as np
import pandas as pd
from datetime import datetime
import threading
import time
import os

from module1_electrotechnique import DCMotor
from module3_automatique import CascadePI


# ============================================================================ #
# CONFIG CUSTOMTKINTER
# ============================================================================ #
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("dark-blue")


# ============================================================================ #
# SIMULATION ENGINE
# ============================================================================ #
class SimulationEngine:
    def __init__(self):
        self.motor = DCMotor()
        self.cascade = CascadePI(self.motor, Vdc=220.0, f_pwm=10e3, dt=1e-3)
        self.cascade.tune()

        self.running = False
        self.t = 0.0
        self.dt = 1e-3

        self.max_points = 5000
        self.data = {
            'time': [], 'omega': [], 'i': [], 'Tem': [], 'P': [],
            'omega_ref': [], 'i_ref': [], 'm': [], 'alarm': []
        }

        self.omega_ref_setpoint = 1200.0 * 2 * np.pi / 60
        self.Tl = 0.0
        self.alarm_speed = 1600.0 * 2 * np.pi / 60
        self.alarm_current = 25.0

        self._i = 0.0
        self._omega = 0.0

    def reset(self):
        self.t = 0.0
        self._i = 0.0
        self._omega = 0.0
        self.cascade.pi_speed.reset()
        self.cascade.pi_current.reset()
        for key in self.data:
            self.data[key] = []

    def step(self, n_steps: int = 50):
        for _ in range(n_steps):
            if not self.running:
                return

            omega_ref = self.omega_ref_setpoint
            Tl = self.Tl

            e_v = omega_ref - self._omega
            i_ref = self.cascade.pi_speed.update(e_v, self.dt)
            i_ref = np.clip(i_ref, -self.cascade.i_max, self.cascade.i_max)

            e_i = i_ref - self._i
            v_cons = self.cascade.pi_current.update(e_i, self.dt)
            m = np.clip(v_cons / self.cascade.Vdc, -1.0, 1.0)

            Va = m * self.cascade.Vdc
            E = self.motor.Ke * self._omega
            di = (Va - self.motor.Ra * self._i - E) / self.motor.La
            domega = (self.motor.Kt * self._i - self.motor.f * self._omega - Tl) / self.motor.J

            self._i += di * self.dt
            self._omega += domega * self.dt
            self.t += self.dt

            alarm = []
            if abs(self._omega) > self.alarm_speed:
                alarm.append('SURVITESSE')
            if abs(self._i) > self.alarm_current:
                alarm.append('SURCHARGE')

            self.data['time'].append(self.t)
            self.data['omega'].append(self._omega * 60 / (2 * np.pi))
            self.data['i'].append(self._i)
            self.data['Tem'].append(self.motor.Kt * self._i)
            self.data['P'].append(self.motor.Kt * self._i * self._omega)
            self.data['omega_ref'].append(omega_ref * 60 / (2 * np.pi))
            self.data['i_ref'].append(i_ref)
            self.data['m'].append(m)
            self.data['alarm'].append(', '.join(alarm) if alarm else 'OK')

            if len(self.data['time']) > self.max_points:
                for key in self.data:
                    self.data[key] = self.data[key][-self.max_points:]

    def get_dataframe(self):
        return pd.DataFrame(self.data)

    def to_csv(self, filepath):
        df = self.get_dataframe()
        df.to_csv(filepath, index=False)


# ============================================================================ #
# SCÉNARIOS
# ============================================================================ #
SCENARIOS = {
    1: {'name': 'Démarrage & Régime', 'speed': 1200, 'load': 0.0, 'duration': 3.0,
        'filename': 'scenario1_demarrage.csv'},
    2: {'name': 'Rejet de Charge', 'speed': 1200, 'load_profile': [(0, 2.0, 0.0), (2.0, 6.0, 5.0)],
        'duration': 6.0, 'filename': 'scenario2_rejet_charge.csv'},
    3: {'name': 'Alarmes & Saturation', 'speed': 1600, 'load': 8.0, 'duration': 4.0,
        'filename': 'scenario3_alarmes.csv'},
    4: {'name': 'Changement Consigne', 'speed_profile': [(0, 3.0, 800), (3.0, 6.0, 1400)],
        'load': 3.0, 'duration': 6.0, 'filename': 'scenario4_changement_consigne.csv'}
}


# ============================================================================ #
# HMI APP
# ============================================================================ #
class HMIApp:
    def __init__(self):
        self.root = ctk.CTk()
        self.root.title("Digital Twin — HMI Industrielle")
        self.root.geometry("1400x900")
        self.root.configure(fg_color="#0a0a0a")

        self.engine = SimulationEngine()
        self.sim_thread = None
        self.running = False
        self.scenario_mode = False
        self.current_scenario = None
        self.scenario_start_time = 0

        self.colors = {
            'bg': '#0a0a0a', 'card': '#1a1a1a', 'accent': '#00d4ff',
            'warning': '#ff6b35', 'danger': '#d62728', 'success': '#2ca02c',
            'text': '#ffffff', 'muted': '#888888', 'purple': '#9467bd'
        }

        self.build_ui()
        self.update_clock()
        self.update_display()

    # --------------------------------------------------------------------- #
    def build_ui(self):
        # === HEADER === #
        header = ctk.CTkFrame(self.root, fg_color="#1a1a1a", height=70, corner_radius=0)
        header.pack(fill='x', padx=0, pady=0)
        header.pack_propagate(False)

        ctk.CTkLabel(header, text="⚡ Digital Twin", font=('Segoe UI', 20, 'bold'),
                    text_color=self.colors['accent']).pack(side='left', padx=25, pady=15)
        ctk.CTkLabel(header, text="Entraînement Électrique à Vitesse Variable — HMI Industrielle",
                    font=('Segoe UI', 12), text_color=self.colors['muted']).pack(side='left', padx=10, pady=15)

        self.lbl_clock = ctk.CTkLabel(header, text="00:00:00", font=('Segoe UI', 14, 'bold'),
                                      text_color=self.colors['accent'])
        self.lbl_clock.pack(side='right', padx=25, pady=15)

        # === MAIN === #
        main = ctk.CTkFrame(self.root, fg_color=self.colors['bg'])
        main.pack(fill='both', expand=True, padx=20, pady=10)

        # === LEFT PANEL AVEC SCROLLBAR === #
        left_container = ctk.CTkFrame(main, fg_color=self.colors['card'], width=360, corner_radius=15)
        left_container.pack(side='left', fill='y', padx=(0, 15))
        left_container.pack_propagate(False)

        # Canvas pour scroll
        left_canvas = tk.Canvas(left_container, bg=self.colors['card'], highlightthickness=0)
        left_canvas.pack(side='left', fill='both', expand=True, padx=5, pady=5)

        # Scrollbar CustomTkinter
        scrollbar = ctk.CTkScrollbar(left_container, command=left_canvas.yview)
        scrollbar.pack(side='right', fill='y', padx=(0, 5))

        left_canvas.configure(yscrollcommand=scrollbar.set)

        # Frame intérieur scrollable
        left = ctk.CTkFrame(left_canvas, fg_color=self.colors['card'], corner_radius=0)
        left_canvas.create_window((0, 0), window=left, anchor='nw', width=330)

        def on_configure(event):
            left_canvas.configure(scrollregion=left_canvas.bbox('all'))
        left.bind('<Configure>', on_configure)

        # --- CONTENU GAUCHE --- #

        # SCÉNARIOS
        ctk.CTkLabel(left, text="📋 SCÉNARIOS PRÉDÉFINIS", font=('Segoe UI', 13, 'bold'),
                    text_color=self.colors['accent']).pack(pady=(15, 10), padx=15, anchor='w')

        self.scenario_buttons = []
        for i in range(1, 5):
            scenario = SCENARIOS[i]
            btn = ctk.CTkButton(left, text=f"Scénario {i} — {scenario['name']}",
                               font=('Segoe UI', 10), height=50,
                               fg_color='#2a2a2a', hover_color='#3a3a3a',
                               command=lambda x=i: self.run_scenario(x))
            btn.pack(padx=15, pady=4, fill='x')
            self.scenario_buttons.append(btn)

        # Chrono + Progress
        self.lbl_chrono = ctk.CTkLabel(left, text="Chrono: --:--", font=('Segoe UI', 12, 'bold'),
                                       text_color=self.colors['warning'])
        self.lbl_chrono.pack(pady=(10, 5), padx=15)

        self.progress = ctk.CTkProgressBar(left, width=300, height=10,
                                          progress_color=self.colors['accent'],
                                          fg_color='#333')
        self.progress.pack(fill='x', padx=15, pady=5)
        self.progress.set(0)

        ctk.CTkLabel(left, text="⏱️ Arrêt auto + export CSV à la fin",
                    font=('Segoe UI', 9), text_color=self.colors['muted']).pack(padx=15)

        # SÉPARATEUR
        ctk.CTkFrame(left, fg_color='#333', height=2).pack(fill='x', padx=10, pady=15)

        # MODE MANUEL
        ctk.CTkLabel(left, text="🔧 MODE MANUEL", font=('Segoe UI', 13, 'bold'),
                    text_color=self.colors['warning']).pack(pady=(5, 10), padx=15, anchor='w')

        # Boutons Start/Stop/Reset
        btn_frame = ctk.CTkFrame(left, fg_color="transparent")
        btn_frame.pack(fill='x', padx=15, pady=5)

        self.btn_start = ctk.CTkButton(btn_frame, text="▶ START", width=90, height=35,
                                       font=('Segoe UI', 10, 'bold'),
                                       fg_color=self.colors['success'], hover_color='#1a5c1a',
                                       command=self.start_manual)
        self.btn_start.pack(side='left', padx=3)

        self.btn_stop = ctk.CTkButton(btn_frame, text="⏹ STOP", width=90, height=35,
                                      font=('Segoe UI', 10, 'bold'),
                                      fg_color=self.colors['danger'], hover_color='#8b1a1a',
                                      state='disabled', command=self.stop_manual)
        self.btn_stop.pack(side='left', padx=3)

        self.btn_reset = ctk.CTkButton(btn_frame, text="🔄 RESET", width=90, height=35,
                                       font=('Segoe UI', 10, 'bold'),
                                       fg_color=self.colors['warning'], hover_color='#cc5500',
                                       command=self.reset_sim)
        self.btn_reset.pack(side='left', padx=3)

        # Sliders CustomTkinter
        ctk.CTkLabel(left, text="Consigne Vitesse", font=('Segoe UI', 11, 'bold'),
                    text_color=self.colors['text']).pack(pady=(15, 5), padx=15, anchor='w')

        self.slider_speed = ctk.CTkSlider(left, from_=0, to=1500, number_of_steps=30,
                                          width=290, height=20,
                                          progress_color=self.colors['accent'],
                                          button_color=self.colors['accent'],
                                          command=self.update_speed_manual)
        self.slider_speed.set(1200)
        self.slider_speed.pack(padx=15)

        self.lbl_speed = ctk.CTkLabel(left, text="1200 tr/min", font=('Segoe UI', 12, 'bold'),
                                       text_color=self.colors['accent'])
        self.lbl_speed.pack(pady=(5, 10))

        ctk.CTkLabel(left, text="Couple de Charge", font=('Segoe UI', 11, 'bold'),
                    text_color=self.colors['text']).pack(pady=(10, 5), padx=15, anchor='w')

        self.slider_load = ctk.CTkSlider(left, from_=0, to=10, number_of_steps=20,
                                          width=290, height=20,
                                          progress_color=self.colors['warning'],
                                          button_color=self.colors['warning'],
                                          command=self.update_load_manual)
        self.slider_load.set(0)
        self.slider_load.pack(padx=15)

        self.lbl_load = ctk.CTkLabel(left, text="0.0 N·m", font=('Segoe UI', 12, 'bold'),
                                      text_color=self.colors['warning'])
        self.lbl_load.pack(pady=(5, 10))

        # SÉPARATEUR
        ctk.CTkFrame(left, fg_color='#333', height=2).pack(fill='x', padx=10, pady=15)

        # EXPORT CSV — SECTION VIOLETTE TRÈS VISIBLE
        ctk.CTkLabel(left, text="💾 EXPORT DONNÉES", font=('Segoe UI', 13, 'bold'),
                    text_color=self.colors['purple']).pack(pady=(5, 10), padx=15, anchor='w')

        self.btn_export_manual = ctk.CTkButton(left, text="📥 EXPORT CSV MANUEL",
                                               font=('Segoe UI', 12, 'bold'), height=45,
                                               fg_color=self.colors['purple'], hover_color='#6b4c8a',
                                               command=self.export_manual)
        self.btn_export_manual.pack(padx=15, pady=5, fill='x')

        ctk.CTkLabel(left, text="Exporte toutes les données actuelles\nen fichier CSV",
                    font=('Segoe UI', 9), text_color=self.colors['muted']).pack(padx=15)

        # SÉPARATEUR
        ctk.CTkFrame(left, fg_color='#333', height=2).pack(fill='x', padx=10, pady=15)

        # ALARMES
        ctk.CTkLabel(left, text="🚨 ALARMES", font=('Segoe UI', 12, 'bold'),
                    text_color=self.colors['danger']).pack(pady=(5, 5), padx=15, anchor='w')

        self.alarm_card = ctk.CTkFrame(left, fg_color='#2a2a2a', height=60, corner_radius=10)
        self.alarm_card.pack(fill='x', padx=15, pady=5)
        self.alarm_card.pack_propagate(False)

        self.lbl_alarm = ctk.CTkLabel(self.alarm_card, text="Système OK",
                                      font=('Segoe UI', 14, 'bold'),
                                      text_color=self.colors['success'])
        self.lbl_alarm.place(relx=0.5, rely=0.5, anchor='center')

        # === RIGHT PANEL === #
        right = ctk.CTkFrame(main, fg_color=self.colors['bg'])
        right.pack(side='left', fill='both', expand=True)

        self.lbl_scenario_info = ctk.CTkLabel(right, text="Mode: Manuel",
                                              font=('Segoe UI', 11), text_color=self.colors['muted'])
        self.lbl_scenario_info.pack(anchor='w', pady=(0, 5))

        # Métriques
        metrics = ctk.CTkFrame(right, fg_color="transparent")
        metrics.pack(fill='x', pady=(0, 10))

        self.metric_labels = {}
        metric_configs = [
            ('omega', 'Vitesse', 'tr/min', self.colors['accent']),
            ('i', 'Courant', 'A', self.colors['warning']),
            ('Tem', 'Couple', 'N·m', self.colors['success']),
            ('P', 'Puissance', 'kW', self.colors['purple'])
        ]

        for i, (key, name, unit, color) in enumerate(metric_configs):
            card = ctk.CTkFrame(metrics, fg_color=self.colors['card'], width=230, height=110,
                               corner_radius=12)
            card.grid(row=0, column=i, padx=8, pady=5)
            card.grid_propagate(False)

            ctk.CTkLabel(card, text=name, font=('Segoe UI', 10), text_color=self.colors['muted']).place(x=15, y=10)
            lbl = ctk.CTkLabel(card, text="0.00", font=('Segoe UI', 24, 'bold'), text_color=color)
            lbl.place(x=15, y=35)
            ctk.CTkLabel(card, text=unit, font=('Segoe UI', 9), text_color=self.colors['muted']).place(x=15, y=70)

            self.metric_labels[key] = lbl

        # Graphiques avec Canvas standard
        self.graphs = []
        graph_configs = [
            ('omega', 'Vitesse [tr/min]', self.colors['accent'], 1600, True),
            ('i', 'Courant [A]', self.colors['warning'], 30, False),
            ('Tem', 'Couple [N·m]', self.colors['success'], 50, False),
            ('m', 'Commande m [-1, 1]', '#ff7f0e', 1.2, False)
        ]

        for key, title, color, ymax, show_ref in graph_configs:
            frame = ctk.CTkFrame(right, fg_color=self.colors['card'], height=200, corner_radius=12)
            frame.pack(fill='x', pady=5)
            frame.pack_propagate(False)

            ctk.CTkLabel(frame, text=title, font=('Segoe UI', 10, 'bold'),
                        text_color=color).pack(anchor='w', padx=10, pady=(6, 0))

            canvas = tk.Canvas(frame, bg='#0a0a0a', highlightthickness=0, height=160)
            canvas.pack(fill='both', expand=True, padx=10, pady=(0, 6))

            self.graphs.append({
                'canvas': canvas, 'key': key, 'color': color,
                'ymax': ymax, 'show_ref': show_ref
            })

    # --------------------------------------------------------------------- #
    def update_clock(self):
        now = datetime.now().strftime("%H:%M:%S")
        self.lbl_clock.configure(text=now)
        self.root.after(1000, self.update_clock)

    # --------------------------------------------------------------------- #
    def run_scenario(self, num):
        if self.running:
            messagebox.showwarning("En cours", "Arrêtez la simulation en cours d'abord.")
            return

        scenario = SCENARIOS[num]
        self.current_scenario = scenario
        self.scenario_mode = True

        self.engine.reset()
        self.engine.omega_ref_setpoint = scenario['speed'] * 2 * np.pi / 60
        self.engine.Tl = scenario.get('load', 0.0)

        self.lbl_scenario_info.configure(
            text=f"Mode: Scénario {num} — {scenario['name']} | Durée: {scenario['duration']}s",
            text_color=self.colors['accent']
        )

        for btn in self.scenario_buttons:
            btn.configure(state='disabled', fg_color='#1a1a1a')

        self.scenario_start_time = time.time()
        self.engine.running = True
        self.running = True
        self.sim_thread = threading.Thread(target=self.scenario_loop, daemon=True)
        self.sim_thread.start()

    def scenario_loop(self):
        scenario = self.current_scenario
        duration = scenario['duration']
        start_time = time.time()

        load_profile = scenario.get('load_profile', None)
        speed_profile = scenario.get('speed_profile', None)

        while self.running and (time.time() - start_time) < duration:
            t_elapsed = time.time() - start_time

            if load_profile:
                for t_start, t_end, load_val in load_profile:
                    if t_start <= t_elapsed < t_end:
                        self.engine.Tl = load_val
                        break

            if speed_profile:
                for t_start, t_end, speed_val in speed_profile:
                    if t_start <= t_elapsed < t_end:
                        self.engine.omega_ref_setpoint = speed_val * 2 * np.pi / 60
                        break

            self.engine.step(n_steps=50)

            elapsed = time.time() - start_time
            progress = elapsed / duration
            self.root.after(0, lambda e=elapsed, p=progress: self.update_chrono(e, p, duration))

            time.sleep(0.05)

        if self.running:
            self.root.after(0, self.finish_scenario)

    def update_chrono(self, elapsed, progress, duration):
        remaining = duration - elapsed
        self.lbl_chrono.configure(text=f"Chrono: {remaining:.1f}s | {progress*100:.0f}%")
        self.progress.set(progress)

    def finish_scenario(self):
        self.stop_sim()
        self.lbl_chrono.configure(text="Chrono: TERMINÉ")
        self.progress.set(1.0)
        self.export_auto()

        for btn in self.scenario_buttons:
            btn.configure(state='normal', fg_color='#2a2a2a')

        self.lbl_scenario_info.configure(text="Mode: Manuel", text_color=self.colors['muted'])

    def export_auto(self):
        if self.current_scenario:
            filename = self.current_scenario['filename']
            filepath = os.path.join(os.getcwd(), filename)
            self.engine.to_csv(filepath)

            messagebox.showinfo("Scénario terminé",
                              f"✅ Scénario '{self.current_scenario['name']}' terminé.\n\n"
                              f"📁 Données exportées:\n{filepath}\n\n"
                              f"Points enregistrés: {len(self.engine.data['time'])}")

    # --------------------------------------------------------------------- #
    def start_manual(self):
        if self.scenario_mode:
            messagebox.showwarning("Scénario actif", "Attendez la fin du scénario ou cliquez RESET.")
            return

        self.engine.running = True
        self.running = True
        self.btn_start.configure(state='disabled', fg_color='#1a5c1a')
        self.btn_stop.configure(state='normal', fg_color=self.colors['danger'])
        self.lbl_scenario_info.configure(text="Mode: Manuel — En cours", text_color=self.colors['warning'])

        self.sim_thread = threading.Thread(target=self.manual_loop, daemon=True)
        self.sim_thread.start()

    def stop_manual(self):
        self.engine.running = False
        self.running = False
        self.btn_start.configure(state='normal', fg_color=self.colors['success'])
        self.btn_stop.configure(state='disabled', fg_color='#8b1a1a')
        self.lbl_scenario_info.configure(text="Mode: Manuel — Arrêté", text_color=self.colors['muted'])

    def manual_loop(self):
        while self.running:
            self.engine.step(n_steps=50)
            time.sleep(0.05)

    def reset_sim(self):
        self.stop_manual()
        self.engine.reset()
        self.scenario_mode = False
        self.current_scenario = None
        self.lbl_chrono.configure(text="Chrono: --:--")
        self.progress.set(0)
        self.lbl_scenario_info.configure(text="Mode: Manuel", text_color=self.colors['muted'])

        for btn in self.scenario_buttons:
            btn.configure(state='normal', fg_color='#2a2a2a')

        for g in self.graphs:
            g['canvas'].delete('all')

    # --------------------------------------------------------------------- #
    def update_speed_manual(self, val):
        if not self.scenario_mode:
            rpm = float(val)
            self.engine.omega_ref_setpoint = rpm * 2 * np.pi / 60
            self.lbl_speed.configure(text=f"{rpm:.0f} tr/min")

    def update_load_manual(self, val):
        if not self.scenario_mode:
            load = float(val)
            self.engine.Tl = load
            self.lbl_load.configure(text=f"{load:.1f} N·m")

    # --------------------------------------------------------------------- #
    def export_manual(self):
        filepath = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV files', '*.csv'), ('All files', '*.*')],
            initialfile=f"digital_twin_manual_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        )
        if filepath:
            self.engine.to_csv(filepath)
            messagebox.showinfo("Export réussi", f"Données exportées vers:\n{filepath}\n\n"
                              f"Points enregistrés: {len(self.engine.data['time'])}")

    # --------------------------------------------------------------------- #
    def update_display(self):
        if len(self.engine.data['time']) > 0:
            self.metric_labels['omega'].configure(text=f"{self.engine.data['omega'][-1]:.1f}")
            self.metric_labels['i'].configure(text=f"{self.engine.data['i'][-1]:.2f}")
            self.metric_labels['Tem'].configure(text=f"{self.engine.data['Tem'][-1]:.2f}")
            self.metric_labels['P'].configure(text=f"{self.engine.data['P'][-1]/1000:.2f}")

            last_alarm = self.engine.data['alarm'][-1]
            if 'SURVITESSE' in last_alarm or 'SURCHARGE' in last_alarm:
                self.lbl_alarm.configure(text=last_alarm, text_color=self.colors['danger'])
                self.alarm_card.configure(fg_color='#3a1a1a')
            else:
                self.lbl_alarm.configure(text="Système OK", text_color=self.colors['success'])
                self.alarm_card.configure(fg_color='#2a2a2a')

            for g in self.graphs:
                self.draw_graph(g)

        self.root.after(100, self.update_display)

    def draw_graph(self, g):
        canvas = g['canvas']
        canvas.delete('all')
        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w < 10:
            return

        key = g['key']
        data = self.engine.data[key]
        n_show = min(400, len(data))
        if n_show < 2:
            return

        y_data = np.array(data[-n_show:])
        y_max = g['ymax']
        y_min = -y_max if np.min(y_data) < 0 else 0

        for i in range(5):
            y = h - (i / 4) * h
            canvas.create_line(0, y, w, y, fill='#1a1a1a', width=1)

        x_scale = w / n_show
        y_scale = h / (y_max - y_min)

        points = []
        for i, y in enumerate(y_data):
            x = i * x_scale
            y_canvas = h - (y - y_min) * y_scale
            points.extend([x, y_canvas])

        if len(points) >= 4:
            canvas.create_line(points, fill=g['color'], width=2, smooth=True)

        if g['show_ref']:
            ref_data = self.engine.data['omega_ref'][-n_show:]
            points_ref = []
            for i, y in enumerate(ref_data):
                x = i * x_scale
                y_canvas = h - (y - y_min) * y_scale
                points_ref.extend([x, y_canvas])
            if len(points_ref) >= 4:
                canvas.create_line(points_ref, fill='gray', width=1, dash=(4, 4))


# ============================================================================ #
# LANCEMENT
# ============================================================================ #
if __name__ == "__main__":
    app = HMIApp()
    app.root.mainloop()