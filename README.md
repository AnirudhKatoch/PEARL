# ⚡ PEARL

PEARL (Power Electronics Age and Reliability) is an open-source Python framework for electro–thermal lifetime
assessment of power-electronic converters. It integrates electrical loss calculation, dynamic thermal
RC-network simulation, and physics-based fatigue modeling into a unified workflow, enabling accurate
reliability estimation under realistic mission profiles. Designed for research and system-level analysis,
PEARL captures the coupled behaviour of electrical loading, thermal cycling, and degradation mechanisms that
govern wear-out in modern power-converter hardware. The framework provides a reproducible, extensible
environment for studying lifetime impacts of grid services, reactive-power operation, control strategies,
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

PEARL consists of independent component modules and an inverter level that combines them. Each module can be
run on its own or as part of the inverter, and every module can be adapted to other components, ratings and
lifetime models through its own input file. All source code is in `src/`.

```
PEARL/
├── README.md
├── LICENSE.txt                    GNU General Public License v3.0
├── NOTICE.txt                     copyright, citation and commercial licensing notice
├── CITATION.cff
├── requirements.txt
└── src/
    ├── main.py                    runs the inverter: all selected modules on one mission profile
    ├── Inverter_functions.py      combines the modules into the reliability of the inverter
    ├── DC Link Capacitor/         module: DC-link capacitor bank
    │   ├── main.py                runs this module on its own
    │   ├── Input_parameters.py    every input of the module (component data, models, settings)
    │   ├── Calculation_functions.py
    │   ├── Plotting_function.py
    │   ├── mother_function.py
    │   └── docs/                  documentation of the module
    ├── IGBT and Diode/            module: power semiconductors (IGBT and diode)
    │   └── ...                    same files as above
    └── LCL Filter/                module: LCL filter (inductors and capacitors)
        └── ...                    same files as above, plus LCL_filter_design.py
```

---

## ⚙️ Installation

**Requirements:** Python 3.13 or later and the packages in `requirements.txt`.

```
git clone https://github.com/AnirudhKatoch/PEARL.git
cd PEARL
python -m venv PEARL_env
PEARL_env\Scripts\activate          (Windows)
source PEARL_env/bin/activate       (Linux, macOS)
python -m pip install -r requirements.txt
```

---

## ▶️ Running the inverter

The inverter run evaluates the selected modules on the same mission profile and combines all their units
(capacitor cans, switches, inductors) into one series system. It returns the life of every component by
Miner's rule, the Monte Carlo B_x life of every component group and of the whole inverter, and the share of
each group in the inverter failures.

```
cd PEARL/src
python main.py
```

The inputs at the top of `src/main.py` are:

| Setting              | Meaning                                                                      |
|----------------------|------------------------------------------------------------------------------|
| `RUN`                | mission profile to evaluate (see below)                                      |
| `RUN_DC_LINK`        | include the DC-link capacitor module (`True` / `False`)                      |
| `RUN_IGBT`           | include the IGBT and diode module (`True` / `False`)                         |
| `RUN_LCL`            | include the LCL filter module (`True` / `False`)                             |
| `S_RATED`            | rated apparent power of the inverter [VA]                                    |
| `PF`, `PF_MODE`      | power factor (0 to 1) and its sign, `"inductive"` (Q absorbed) or `"capacitive"` (Q injected) |
| `T_AMB`              | ambient temperature [°C]                                                     |
| `VDC`                | DC-link voltage [V]                                                          |
| `VG_LL`              | grid line-to-line voltage, rms [V]                                           |
| `SECONDS_PER_SAMPLE` | duration of one sample of the profile [s]                                    |
| `DRIFT`              | parameter drift of the components with their damage, in every module (`True` / `False`) |
| `OVERRIDES`          | inputs of a module replaced for this run only, e.g. the Monte Carlo seed     |

A module set to `False` is not run and its units are left out of the inverter. The rated values in `main.py`
must match those in the `Input_parameters.py` of every module; the run stops with a message if they differ.

**Mission profiles.** A profile is a series of apparent power values S, one per sample, of any length and
resolution (seconds to hours, one day to many years). Active and reactive power follow as P = S·PF and
Q = ∓S·√(1 − PF²). Two example profiles are included, `"rated_day"` (constant rated power) and `"pv_day"`
(an illustrative PV day). To evaluate your own data, add a function to `main.py` that returns your profile,
or pass your own P and Q series to `run_inverter` directly. The modules also accept a time series for the
ambient temperature and both voltages.

**Components and models.** Everything that describes the hardware and the physics is set in the
`Input_parameters.py` of each module: datasheet values, number of units, thermal network, lifetime model,
design life, parameter drift, Monte Carlo settings and the B_x percentile. Replacing these values evaluates
another converter with the same workflow.

---

## ▶️ Running one module

Each module runs on its own from its folder:

```
cd "PEARL/src/IGBT and Diode"
python main.py
```

`RUN` at the top of each module's `main.py` selects the example profile, for instance a single day or a
sweep of the power factor.

---

## 📖 Documentation

Each module has its own documentation, which explains its models, equations, inputs, assumptions and results
in detail. Read it before changing a module's input file or adapting it to another component.

| Module | Documentation | Covers |
|---|---|---|
| DC-link capacitor | [DC Link Capacitor.pdf](src/DC%20Link%20Capacitor/docs/DC%20Link%20Capacitor.pdf) | ripple current, hot-spot temperature, lifetime model, parameter drift, Monte Carlo reliability of the bank |
| IGBT and diode | [IGBT and Diode power module.pdf](src/IGBT%20and%20Diode/docs/IGBT%20and%20Diode%20power%20module.pdf) | losses, thermal network, power-cycling lifetime models, parameter drift, Monte Carlo reliability of the switches |
| LCL filter | [LCL Filter.pdf](src/LCL%20Filter/docs/LCL%20Filter.pdf) | filter design, inductor and capacitor losses, insulation and capacitor ageing, parameter drift, reliability of the filter |

The input files (`Input_parameters.py`) also document every value next to its source.

---

## 📁 Results

Every inverter run writes one folder named after its start time in `src/Results/`:

```
src/Results/<dd.mm.yyyy_hh.mm.ss>/
├── Inverter/
│   ├── Dataframes/            inverter, component groups, Monte Carlo lives, rating checks, module inputs
│   └── Figures/               unreliability, B_x lives, failure share, life by Miner's rule
├── DC Link Capacitor/         results of the module, as when it runs on its own
├── IGBT and Diode/
└── LCL Filter/
```

Tables are saved as `.parquet` files. A module run on its own writes to `Results/<time stamp>/` inside its
own folder.

---

## 🔬 Case study

The input files shipped with PEARL describe one example: a 1 MVA, 400 V three-phase two-level grid-connected
inverter with an 800 V DC link and an LCL filter, with every component designed for a life of 20 years at
rated power, unity power factor and 40 °C ambient. It is a starting point, not a limitation: any rating,
component or lifetime model can be set in the input files.

---

## ⚖️ License

PEARL is released under the GNU General Public License v3.0 (see [`LICENSE.txt`](LICENSE.txt) and
[`NOTICE.txt`](NOTICE.txt)). You are free to use, study, modify and share it. If you distribute PEARL or
software built on it, you must do so under the same license, with its source code, and keep the license and
the notice with every copy.

**Commercial licensing.** To use PEARL in a product that is not released under the GPL, a separate
commercial license is required. Contact [anirudh.katoch@tum.de](mailto:anirudh.katoch@tum.de).

---

## 📚 How to Cite

If PEARL contributes to published work, please cite the paper(s) of the module(s) you used.
The same references are in [`CITATION.cff`](CITATION.cff); GitHub shows them under "Cite this repository".

**PEARL (framework)**<br>
Citation of the SoftwareX article will be added upon publication. Until then, please cite the
module paper(s) below.

**IGBT–diode module**<br>
Katoch, A., Hamacher, T., & Pant, P. (2026). *An Open-Source Tool for Lifetime Estimation of IGBT–Diode Power
Modules: A Module in PEARL.* 2026 10th International Conference on Power Energy Systems and Applications
(ICoPESA), pp. 1–6. https://doi.org/10.1109/ICoPESA70850.2026.11754905

**DC-link capacitor module**<br>
Katoch, A., Hamacher, T., & Pant, P. (2026). *An Open-Source Tool for Lifetime Assessment of DC-Link
Capacitors in Grid-Connected Converters.* IEEE PES ISGT Europe 2026, Budapest, Hungary.
Preprint, Zenodo. https://doi.org/10.5281/zenodo.25008304

**LCL filter module**<br>
Citation will be added upon publication.
