# Digital Twin: Variable-Speed DC Drive

Python model of a variable-speed DC drive (2.2 kW, 220 V, 1500 rpm), from the motor equations to the speed control and the operator panel.

[Case study](https://b-diaw.com/projects/digital-twin-electric-drive) · [Full report (PDF, French)](Digital_Twin_complet-report.pdf)

| File | Content |
|---|---|
| `module1_electrotechnique.py` | Separately excited DC motor, state equations solved with `solve_ivp` |
| `module2_electronique.py` | Four-quadrant H-bridge chopper, 10 kHz bipolar PWM, current ripple and THD |
| `module3_automatique.py` | Cascade PI control: 500 Hz current loop, 5 Hz speed loop, anti-windup |
| `module4_hmi.py` | Desktop operator panel with predefined scenarios, manual mode and CSV export |

## Run

```bash
pip install -r requirements.txt
python module1_electrotechnique.py
python module2_electronique.py
python module3_automatique.py
```

The operator panel also needs `customtkinter` and `pandas`:

```bash
pip install customtkinter pandas
python module4_hmi.py
```

Each module runs on its own; `main_integration.py` is only a placeholder. All results are simulations, with no comparison against a real motor.

## Author

Birane DIAW · [b-diaw.com](https://b-diaw.com/)
