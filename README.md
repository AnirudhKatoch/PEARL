# ⚡ PEARL

PEARL is an open-source Python framework for electro–thermal lifetime assessment of power-electronic converters.
It integrates electrical loss calculation, dynamic thermal RC-network simulation, and physics-based fatigue modeling 
into a unified workflow, enabling accurate reliability estimation under realistic mission profiles. Designed for
research and system-level analysis, PEARL captures the coupled behaviour of electrical loading, thermal cycling, and 
degradation mechanisms that govern wear-out in modern power-converter hardware. The framework provides a reproducible, 
extensible environment for studying lifetime impacts of grid services, reactive-power operation, control strategies,
and device-level design decisions, helping bridge the gap between practical converter operation and rigorous 
reliability evaluation.

---


## 👤 Author

**Anirudh Katoch**<br>
PhD Candidate<br>
ESR - Energy Systems Resilience, Reliability and Risk<br>
Munich Institute of Integrated Materials, Energy and Process Engineering (MEP)<br>
Technical University of Munich<br>
Lichtenbergstr. 4a, 85748 Garching<br>
Supervisor: Prof. Dr. Thomas Hamacher<br>
📧 [anirudh.katoch@tum.de](mailto:anirudh.katoch@tum.de)

---

## 🗂️ Structure

PEARL consists of three component modules and an inverter level that combines them. Each module runs on its own
or as part of the inverter.

```
PEARL/
├── main.py                    run the whole inverter (all three modules on one mission profile)
├── Inverter_functions.py      combines the modules into the reliability of the inverter
├── requirements.txt
├── README.md
├── DC Link Capacitor/         module: DC-link capacitor bank (8 cans)
│   ├── main.py                run this module on its own
│   ├── Input_parameters.py    every input of the module
│   ├── Calculation_functions.py
│   ├── Plotting_function.py
│   ├── mother_function.py
│   └── doc/                   documentation of the module
├── IGBT and Diode/            module: power modules (6 switches, IGBT + diode)
│   └── ...                    same files as above
└── LCL filter/                module: LCL filter (3 L1, 6 capacitor cans, 3 L2)
    └── ...                    same files as above
```

---

## ⚙️ Installation

**Requirements:** Python 3.13 or later and the packages in `requirements.txt`.

```
python -m venv PEARL_env
PEARL_env\Scripts\activate          (Windows)
source PEARL_env/bin/activate       (Linux, macOS)
python -m pip install -r requirements.txt
```

---

## ▶️ Running the inverter

The inverter run evaluates all three modules on the same mission profile and combines their 26 components
into one series system.

```
cd PEARL
python main.py
```

The inputs are set at the top of `main.py`:

| Setting              | Meaning                                                                   | Default       |
|----------------------|---------------------------------------------------------------------------|---------------|
| `RUN`                | mission profile: `"rated_day"` (24 h at rated power) or `"pv_day"` (one-day PV example) | `"rated_day"` |
| `RUN_DC_LINK`        | include the DC-link capacitor module (`True` / `False`)                   | `True`        |
| `RUN_IGBT`           | include the IGBT and diode module                                         | `True`        |
| `RUN_LCL`            | include the LCL filter module                                             | `True`        |
| `S_RATED`            | rated apparent power [VA]                                                 | `1e6`         |
| `PF`                 | power factor, constant over the profile, 0 to 1                           | `1.0`         |
| `PF_MODE`            | `"inductive"` (Q absorbed) or `"capacitive"` (Q injected)                 | `"inductive"` |
| `T_AMB`              | ambient temperature [°C], constant over the profile                      | `40.0`        |
| `VDC`                | DC-link voltage [V]                                                       | `800.0`       |
| `VG_LL`              | grid line-to-line voltage, rms [V]                                        | `400.0`       |
| `SECONDS_PER_SAMPLE` | duration of one sample of the profile [s]                                 | `60.0`        |

Active and reactive power follow from the apparent power of the profile, P = S·PF and Q = ∓S·√(1 − PF²).
A module set to `False` is not run and its components are left out of the inverter. Every other input
(component data, lifetime models, Monte Carlo settings) is in the `Input_parameters.py` of each module.

---

## ▶️ Running one module

Each module runs on its own from its folder:

```
cd "PEARL/IGBT and Diode"
python main.py
```

`RUN` at the top of each module's `main.py` selects `"rated_day"`, `"pv_day"` or `"pf_sweep"` (21 constant
operating points from pf 1 to pf 0, inductive and capacitive). The documentation in each module's `doc/` folder
describes its models, inputs and results.

---

## 📁 Results

Every inverter run writes one folder named after its start time:

```
Results/<dd.mm.yyyy_hh.mm.ss>/
├── Inverter/
│   ├── Dataframes/            df_1_inverter, df_2_groups, df_3_MC_lives, df_4_rating_checks, df_5_module_inputs
│   └── Figures/               Fig_01_unreliability, Fig_02_B10, Fig_03_failure_share, Fig_04_life_Miner
├── DC Link Capacitor/         results of the module, as when it runs on its own
├── IGBT and Diode/
└── LCL filter/
```

Tables are saved as `.parquet` files. A module run on its own writes to `Results/<time stamp>/` inside its
own folder.

---

## 📚 How to Cite

If you use PEARL in your research, please cite the paper(s) describing the module(s) you used.

**IGBT–diode module**<br>
Katoch, A., Hamacher, T., & Pant, P. (2026). *An Open-Source Tool for Lifetime Estimation of IGBT–Diode Power Modules: A Module in PEARL.* 2026 10th International Conference on Power Energy Systems and Applications (ICoPESA), pp. 1–6. https://doi.org/10.1109/ICoPESA70850.2026.11754905

**DC-link capacitor module**  
Katoch, A., Hamacher, T., & Pant, P. (2026). *An Open-Source Tool for Lifetime Assessment of DC-Link
Capacitors in Grid-Connected Converters.* IEEE PES ISGT Europe 2026, Budapest, Hungary.
Preprint, Zenodo. https://doi.org/10.5281/zenodo.25008304

**LCL filter module**  
Citation will be added upon publication.
