# NewtonianPropagator: Multi-Body Orbital Dynamics & Swarm Simulation Engine

[![CI Test Suite](https://github.com/mukid1805/NewtonianPropagator/actions/workflows/tests.yml/badge.svg)](https://github.com/mukid1805/NewtonianPropagator/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


[![Release](https://img.shields.io/github/v/release/mukid1805/NewtonianPropagator?include_prereleases&color=blue&logo=github)](https://github.com/mukid1805/NewtonianPropagator/releases)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Last Commit](https://img.shields.io/github/last-commit/mukid1805/NewtonianPropagator?logo=github)](https://github.com/mukid1805/NewtonianPropagator/commits/main/)
[![API Docs](https://img.shields.io/badge/API_Docs-GitHub_Pages-181717?style=flat&logo=github&logoColor=white)](https://mukid1805.github.io/NewtonianPropagator/)

[Quickstart Guide](QUICKSTART.md) • [References & Reading Guide](REFERENCES.md) • [Interactive Notebooks](#interactive-notebooks) • [Architecture](#repository-architecture) • [System Workflow](#system-architecture)

---

A high-fidelity, modular astrodynamics simulation suite written in Python. It supports non-linear 6-DOF/7-DOF orbital mechanics, adaptive numerical integration with local truncation error control, environmental perturbation superposition, launch vehicle $C_3$ injection modeling, multi-agent relative motion (LVLH / Hill's frame), Circular Restricted Three-Body Problem (CR3BP) cislunar dynamics, and interplanetary multi-leg gravity assist trajectory optimization.

---

## Key Capabilities

* **Variational Dynamics & STM-Based Targeting:**
  * Coupled 42-DOF numerical integration of the 6-DOF orbital state alongside the $6 \times 6$ State Transition Matrix (STM):
    $$\dot{\Phi}(t, t_0) = \mathbf{A}(t) \Phi(t, t_0), \quad \Phi(t_0, t_0) = \mathbf{I}_{6 \times 6}$$
  * Analytical gravity gradient tensor $\mathbf{G}(\mathbf{r}) = \partial \mathbf{a}/\partial \mathbf{r}$ incorporating both point-mass gravity and non-spherical $J_2$ geopotential harmonics.
  * Rigorous phase-space volume preservation monitoring via Liouville's theorem ($\det \Phi(t, t_0) \equiv 1$ for conservative fields).
  * Two-point boundary value problem (TPBVP) differential correction solver combining two-body Lambert warm-start velocity seeding with Newton-Raphson sensitivity inversion ($\Phi_{rv}^{-1}$).
  * Linear covariance mapping for uncertainty propagation: $\mathbf{P}(t) = \Phi(t, t_0) \mathbf{P}_0 \Phi(t, t_0)^T$.
* **Dual Numerical Solvers & Adaptive Step Control:**
  * **Classical RK4:** Deterministic, fixed-step 4th-order Runge-Kutta integrator.
  * **Adaptive Dormand-Prince (RK45):** Embedded 5(4) pair with adaptive step-size scaling via local truncation error (LTE) monitoring and First Same As Last (FSAL) efficiency.
  * Dynamically expands time steps across smooth interplanetary cruise (up to 5-day intervals) while autonomously refining down to sub-second resolutions during periapsis passages and flybys.
  * Cross-validated in-memory against NASA's General Mission Analysis Tool (`GMAT R2026a`, `RungeKutta89`) across LEO and GTO perturbation tiers.
* **Launch Vehicle Injection & Mission Energetics:**
  * Empirical and analytical payload mass capacity curves as a function of characteristic energy ($C_3$).
  * Built-in launch vehicle performance profiles across multiple configurations (e.g., Falcon 9, Falcon Heavy, Atlas V, Vulcan Centaur, SLS).
  * Direct coupling between interplanetary Lambert departure energy ( $C_3$ ) and net deliverable spacecraft mass.
* **Multi-Leg Trajectories & Planetary Gravity Assists:**
  * Hyperbolic turning angle ($\delta$) and excess velocity ($\mathbf{v}_\infty$) vector matching in planetary flyby frames.
  * Automated flyby feasibility checks (periapsis altitude $h_p \ge h_{\text{safe}}$ and powered $\Delta v$ deficit computation). 
  * Patched-conic multi-leg chaining across interplanetary bodies (e.g., Earth $\to$ Venus $\to$ Mars). 
  * 3D calendar grid-search optimizer across departure, flyby, and arrival epochs for minimum - $\Delta v$ trajectory windows.
* **Interplanetary Mission Design:**
  * Universal Variable Lambert solver (Bate-Mueller-White formulation) for robust two-point boundary value targeting (elliptical, parabolic, and hyperbolic transfers).
  * Automated Porkchop Plot generation for launch window optimization scanning characteristic energy ($C_3$), arrival excess velocity ($v_\infty$), and total $\Delta v$.
  * Analytical planetary ephemerides and precision astronomical time conversions (JD, MJD, J2000 offsets).
* **Environmental Perturbation Superposition:**
  * Nonspherical Earth Geopotential Harmonics ($J_2$, $J_3$, $J_4$).
  * Atmospheric Drag with diurnal Earth rotation velocity coupling and exponential density scale height.
  * Cannonball Solar Radiation Pressure (SRP) with cylindrical Earth umbra eclipse modeling.
  * Third-Body Gravitational Perturbations (Moon direct and indirect acceleration).
* **Propulsion & Mass Depletion:**
  * Timed fixed-thrust impulsive maneuvers.
  * Continuous low-thrust electric propulsion (e.g., Hall effect thrusters) with dynamic mass flow:
    $$\dot{m} = -\frac{T}{g_0 I_{\text{sp}}}$$
* **Multi-Agent Formation Dynamics:**
  * Multi-satellite swarm propagation across identical or disparate perturbation models.
  * Real-time ECI to rotating Local-Vertical Local-Horizontal (LVLH / Hill's) frame coordinate transformations for relative motion and proximity operations.
* **Cislunar Three-Body Mechanics (CR3BP):**
  * Rotating (synodic) frame formulation for the Earth-Moon system.
  * Root-finding solvers for collinear ($L_1, L_2, L_3$) and triangular ($L_4, L_5$) equilibrium Lagrange points.
  * Free-return cislunar trajectory propagation with Jacobi Integral ($\mathcal{C}$) conservation tracking.
---
## Interactive Notebooks

The [`notebooks/`](./notebooks) directory contains hands-on mission design tutorials and trajectory simulations. Run them directly in your browser with zero local setup:

| Notebook                                 | Focus Area                                                                          |                                                                                                    Launch Runtime                                                                                                    |
|:-----------------------------------------|:------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:|
| **01: Interplanetary Mission Design**    | Lambert targeting, Earth-Mars porkchop plots, launcher $C_3$ matching               |   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukid1805/NewtonianPropagator/blob/main/notebooks/01_interplanetary_mission_design.ipynb)    |
| **02: Gravity Assist & Flyby Mechanics** | Hyperbolic turning angles, $B$-plane scattering, post-encounter heliocentric energy | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mukid1805/NewtonianPropagator/blob/main/notebooks/02_gravity_assist_and_flyby_mechanics.ipynb) |
---
## Numerical Performance & Benchmark Telemetry

Empirical performance benchmarks comparing fixed-step RK4 ($\Delta t = 1800\text{ s}$ cruise / $10\text{ s}$ cislunar) against adaptive RK45 across production mission scenarios:

| Mission Scenario   | Physics Model / Trajectory                          | Fixed RK4 Steps | RK45 Adaptive Steps | Step Reduction | Runtime Speedup |        Targeting / Energy Drift        |
|:-------------------|:----------------------------------------------------|:---------------:|:-------------------:|:--------------:|:---------------:|:--------------------------------------:|
| **Scenario 6**     | Cislunar CR3BP Free-Return ($10.4\text{ d}$)        |     23,999      |         375         |   **98.4%**    |    **19.3x**    |  Jacobi drift: $8.66 \times 10^{-7}$   |
| **Scenario 7**     | Earth $\to$ Mars Lambert Arc ($310.9\text{ d}$)     |     14,923      |         81          |   **99.5%**    |    **79.4x**    |       Arrival miss: **0.00 km**        |
| **Scenario 8**     | Earth $\to$ Venus $\to$ Mars EVM ($505.0\text{ d}$) |     24,242      |         171         |   **99.3%**    |    **40.9x**    |      Intercept miss: **0.00 km**       |
| **GTO Drift Test** | 3 Orbits Highly Elliptical ($e = 0.7265$)           |        -        |         838         |       -        |        -        | Relative drift: $8.14 \times 10^{-10}$ |


### NASA GMAT R2026a Cross-Validation

Trajectory propagation accuracy is verified in-memory against NASA's General Mission Analysis Tool (`GMAT R2026a`, `RungeKutta89` at `1e-12` tolerance) via [`tests/test_gmat_validation.py`](./tests/test_gmat_validation.py) (see [Quickstart Guide](QUICKSTART.md#3-verify-the-installation) to enable `GMAT_ROOT`):

| Orbital Regime & Force Model                          | Duration | Position Residual ($\Delta r$) | Velocity Residual ($\Delta v$) | Modeling Notes                                                                     |
|:------------------------------------------------------|:--------:|:------------------------------:|:------------------------------:|:-----------------------------------------------------------------------------------|
| **LEO Two-Body Point Mass** (`500 km`, `i = 51.6°`)   |   24 h   |            `0.97 m`            |          `1.08 mm/s`           | Sub-meter numerical agreement; residual reflects $\mu_\oplus$ constant convention  |
| **LEO Zonal Harmonics ($J_2$– $J_4$)** (`J2000` epoch) |   24 h   |           `39.71 m`            |          `41.71 mm/s`          | Matches JGM-2 zonal harmonics to within $6 \times 10^{-8}$ relative position error |
| **GTO + Analytical Moon & SRP** (`e = 0.73`)          |   48 h   |          `817.96 km`           |          `111.78 m/s`          | Compares circular planar Moon & fixed Sun vector against JPL DE421 ephemerides     |
---

## Mathematical Formulations

### Newtonian Acceleration Superposition Junction
The equation of motion in the Earth-Centered Inertial (ECI) frame sums all central and non-spherical forces:

$$\mathbf{a}_{\text{total}} = \mathbf{a}_{\text{grav}} + \mathbf{a}_{J2} + \mathbf{a}_{J3} + \mathbf{a}_{J4} + \mathbf{a}_{\text{lunar}} + \mathbf{a}_{\text{drag}} + \mathbf{a}_{\text{SRP}} + \mathbf{a}_{\text{thrust}}$$

* **Central Body Gravity:**

$$\mathbf{a}_{\text{grav}} = -\frac{\mu_{\text{E}}}{r^3} \mathbf{r}$$

* **Atmospheric Drag:**

$$\mathbf{a}_{\text{drag}} = -\frac{1}{2} \rho(h) \frac{C_D A_{\text{drag}}}{m} \|\mathbf{v}_{\text{rel}}\| \mathbf{v}_{\text{rel}}, \quad \mathbf{v}_{\text{rel}} = \mathbf{v} - (\vec{\omega}_{\text{E}} \times \mathbf{r})$$

* **Solar Radiation Pressure (SRP):**

$$\mathbf{a}_{\text{SRP}} = P_{\text{sun}} C_R \frac{A_{\text{SRP}}}{m} \hat{\mathbf{r}}_{\text{sun}} \quad (\text{zero in Earth umbra})$$

### Interplanetary Characteristic Energy

* **Departure Characteristic Energy ($C_3$):**

$$C_3 = v_\infty^2 = \Vert{}\mathbf{v}_{\text{dep}} - \mathbf{v}_{\text{planet}}\Vert{}^2$$


* **Hyperbolic Turning Angle ($\delta$):**

$$\sin\left(\frac{\delta}{2}\right) = \frac{1}{1 + \frac{r_p v_\infty^2}{\mu_p}}$$

### State Transition Matrix & Differential Correction Targeting

* **Variational Equations of Motion (42-DOF System):**

$$\dot{\mathbf{X}}_{\text{aug}} = \begin{bmatrix} \dot{\mathbf{r}} \\ \dot{\mathbf{v}} \\ \text{vec}(\dot{\Phi}) \end{bmatrix} = \begin{bmatrix} \mathbf{v} \\ \mathbf{a}(\mathbf{r}, t) \\ \text{vec}(\mathbf{A}(\mathbf{r}, t) \Phi(t, t_0)) \end{bmatrix}$$

where the first-order Jacobian plant matrix $\mathbf{A}(\mathbf{r}, t)$ is structured as:

$$\mathbf{A}(\mathbf{r}, t) = \begin{bmatrix} \mathbf{0}_{3 \times 3} & \mathbf{I}_{3 \times 3} \\ \mathbf{G}(\mathbf{r}) & \mathbf{0}_{3 \times 3} \end{bmatrix}, \quad \mathbf{G}(\mathbf{r}) = \frac{\partial \mathbf{a}}{\partial \mathbf{r}}$$

* **Newton-Raphson Departure Velocity Correction:**
Using the upper-right $3 \times 3$ sensitivity partition $\Phi_{rv} = \frac{\partial \mathbf{r}(t_f)}{\partial \mathbf{v}(t_0)}$ :

$$\Delta \mathbf{v}_0^{(k+1)} = \Delta \mathbf{v}_0^{(k)} + \Phi_{rv}^{-1} \left(\mathbf{r}_t(t_f) - \mathbf{r}_c^{(k)}(t_f)\right)$$

* **Arrival Braking Manoeuvre:**

$$\Delta \mathbf{v}_f = \mathbf{v}_t(t_f) - \mathbf{v}_c^-(t_f)$$

---
## Repository Architecture

```text
NewtonianPropagator/
├── .github/
│   └── workflows/
│       ├── docs.yml                         # Automated MkDocs deployment to GitHub Pages
│       ├── tests.yml                        # Automated multi-OS CI test pipeline
│       └── update-citation.yml              # Automated CITATION.cff tag sync & retag workflow
├── core/
│   ├── __init__.py                          # Package definitions and version hook
│   ├── constants.py                         # Universal physical, gravitational, and orbital constants
│   ├── cr3bp.py                             # CR3BP synodic dynamics, Lagrange solvers, frame transforms
│   ├── ephemeris.py                         # Analytical planetary ephemerides and state vectors
│   ├── flyby.py                             # Hyperbolic gravity assist mechanics and turning angle analysis
│   ├── forces.py                            # Superposition acceleration models (Gravity, J2-J4, Drag, SRP, Thrust)
│   ├── integrators.py                       # Classical RK4 & Adaptive Dormand-Prince (RK45) solvers
│   ├── lambert.py                           # Universal Variable Lambert problem solver
│   ├── launchers.py                         # Multi-agency launch vehicle catalog (ISRO, SpaceX, NASA, ULA) & C3 curves
│   ├── propagator.py                        # Unified 6-DOF / 7-DOF / 42-DOF (STM) spacecraft propagation engine
│   ├── swarm.py                             # Multi-agent constellation and relative motion engine
│   ├── targeting.py                         # STM-based differential correction & two-impulse rendezvous solver
│   └── time.py                              # Astronomical time conversions (JD, MJD, J2000 offsets)
├── customscripts/
│   ├── __init__.py
│   ├── template_custom_orbit.py             # Parametric sandbox for custom orbital propagation
│   └── template_interplanetary_mission.py   # Starter template for Lambert targeting & launch sizing
├── docs/
│   ├── javascripts/
│   │   └── mathjax.js                       # MathJax configuration & math typesetting integration
│   ├── stylesheets/
│   │   └── extra.css                        # Custom typography, layout overrides & sticky TOC styling
│   ├── gen_ref_nav.py                       # Automated MkDocs reference navigation generator script
│   └── index.md                             # Automated MkDocs Core API Reference landing page
├── examples/
│   ├── __init__.py
│   ├── ex01_lunar_impulsive_transfer.py     # Scenario 1: Lunar 3rd-body perturbation & impulsive burn
│   ├── ex02_drag_and_srp_decay.py           # Scenario 2: LEO orbital decay under atmospheric drag & SRP
│   ├── ex03_electric_orbit_raising.py       # Scenario 3: 30-day continuous low-thrust spiral transfer
│   ├── ex04_frozen_orbit_j3_j4.py           # Scenario 4: Higher-order zonal harmonics (J3, J4) frozen orbit
│   ├── ex05_satellite_swarm_lvlh.py         # Scenario 5: Multi-agent satellite swarm & LVLH relative motion
│   ├── ex06_cislunar_free_return.py         # Scenario 6: Cislunar free-return & Earth-Moon Lagrange points (CR3BP)
│   ├── ex07_earth_mars_transfer.py          # Scenario 7: Earth-to-Mars mission design, Porkchop plot & RK45 arc
│   ├── ex08_gravity_assist_transfer.py      # Scenario 8: Automated Earth-Venus-Mars multi-leg gravity assist
│   └── ex09_rendezvous_targeting.py         # Scenario 9: Two-impulse orbital rendezvous & docking (STM differential correction)
├── notebooks/
│   ├── 01_interplanetary_mission_design.ipynb       # Jupyter Notebook 01: Lambert targeting & porkchop plots
│   └── 02_gravity_assist_and_flyby_mechanics.ipynb  # Jupyter Notebook 02: Hyperbolic scattering & B-plane targeting
├── tests/
│   ├── __init__.py
│   ├── test_cr3bp.py                        # Lagrange equilibrium points & Jacobi constant conservation
│   ├── test_energy_conservation.py          # Specific mechanical energy drift assertions (RK4 & RK45)
│   ├── test_ephemeris.py                    # Heliocentric state projections and SOI bounds verification
│   ├── test_flyby.py                        # Gravity assist turning angle & Delta-V validation
│   ├── test_forces.py                       # Acceleration models, harmonics, drag, SRP, and frame transforms
│   ├── test_gmat_validation.py              # Optional NASA GMAT R2026a trajectory & force cross-validation
│   ├── test_lambert.py                      # Validation of BVP solver boundary conditions
│   ├── test_launchers.py                    # Empirical C3 curve decay & Tsiolkovsky multi-stage tests
│   ├── test_propagator.py                   # 6-DOF/7-DOF engine state transitions and burn window tests
│   ├── test_stm_targeting.py                # Variational STM dynamics, Liouville determinant, and targeting convergence
│   ├── test_swarm.py                        # Multi-agent constellation registration and LVLH tests
│   └── test_time.py                         # Epoch and temporal conversion assertions
├── .gitattributes                           # Path overrides & Linguist language filtering
├── .gitignore                               # Comprehensive Git exclusion rules
├── CITATION.cff                             # Academic citation metadata
├── environment.yml                          # Conda environment definition
├── LICENSE                                  # MIT Open-Source License
├── main.py                                  # Interactive CLI demonstration launcher
├── mkdocs.yml                               # MkDocs configuration & Material theme settings
├── pyproject.toml                           # PEP 517/621 package configuration
├── QUICKSTART.md                            # Rapid deployment instructions
├── README.md                                # Project documentation and engineering guide
├── REFERENCES.md                            # Theoretical foundations, citations, and literature guide
└── requirements.txt                         # Pip package dependencies
```
---

## System Architecture
Pipeline architecture for data flow across the propagation, mission design, and validation pipelines.
### Computational Workflow
```mermaid
flowchart TD
    %% Global Styling
    classDef input fill:#1e293b,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc;
    classDef core fill:#0f172a,stroke:#818cf8,stroke-width:1.5px,color:#f8fafc;
    classDef force fill:#1e1b4b,stroke:#c084fc,stroke-width:1.5px,color:#f8fafc;
    classDef solver fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#f8fafc;
    classDef app fill:#701a75,stroke:#f472b6,stroke-width:1.5px,color:#f8fafc;
    classDef output fill:#451a03,stroke:#fb923c,stroke-width:1.5px,color:#f8fafc;

    %% 1. Input Layer
    subgraph Inputs ["1. Mission Configuration & Initial State"]
        IN_STATE["Initial State [r₀, v₀] & Epoch (MJD/JD)"]:::input
        IN_BODY["Spacecraft Specs: Mass m, Area A, C_d, C_r"]:::input
        IN_CONST["Planetary & Physical Constants (constants.py)"]:::input
    end

    %% 2. Ephemeris & Frame Resolution
    subgraph EphemerisLayer ["2. Ephemeris & Frame Transformations"]
        EPH["Analytical Planetary Ephemeris (ephemeris.py)<br/>Standish / JPL Secular Elements (1800-2050)"]:::core
        FRAME["Frame Conversions<br/>Ecliptic ↔ ICRF/J2000 Equatorial (ε₀ = 23.439°)"]:::core
    end

    %% 3. Superposition Dynamics
    subgraph DynamicsLayer ["3. Acceleration & Variational Dynamics (forces.py)"]
        F_GRAV["Two-Body Central Gravity<br/>-μ / r³ · r"]:::force
        F_J2["Geopotential Zonal Harmonics<br/>J2, J3, J4 Perturbations"]:::force
        F_TENSOR["Gravity Gradient Tensor G(r)<br/>∂a/∂r (Point-Mass + J2 Harmonics)"]:::force
        F_DRAG["Diurnal Exponential Drag<br/>Coupled Earth Rotation (ω_E)"]:::force
        F_SRP["Solar Radiation Pressure (SRP)<br/>Cylindrical Umbral Shadow"]:::force
        F_3RD["Third-Body Gravity<br/>Lunar / Solar Point-Masses"]:::force
        F_THRUST["Low-Thrust Electric Propulsion<br/>dm/dt = -T / (g₀ · I_sp)"]:::force
        SUM["Superposition Junction<br/>a_net = a_grav + a_J + a_drag + a_srp + a_3rd + a_thrust"]:::force
    end

    %% 4. Numerical Integration Core
    subgraph IntegratorLayer ["4. Numerical Integration Core (propagator.py)"]
        DIFF_EQ["Derivative Evaluation<br/>dx/dt = [v, a_net, dm/dt]ᵀ (6/7-DOF)<br/>dΦ/dt = A(t)·Φ (42-DOF Variational)"]:::solver
        subgraph Solvers ["Integrators"]
            RK4["Deterministic Solver<br/>Fixed-Step 4th-Order Runge-Kutta"]:::solver
            RK45["Adaptive Dormand-Prince (RK45)<br/>LTE Step Control & FSAL Efficiency"]:::solver
        end
        CONSERV["Conservation & Invariant Monitors<br/>Energy Drift | Jacobi Drift | det(Φ) ≡ 1"]:::solver
    end

    %% 5. Downstream Mission Applications
    subgraph ApplicationLayer ["5. Astrodynamic Mission Engines"]
        TARGET["Targeting Engine (targeting.py)<br/>STM Differential Correction & Two-Impulse Rendezvous"]:::app
        LAMBERT["Lambert Targeter (lambert.py)<br/>Universal Variable Boundary Solver"]:::app
        PORKCHOP["Interplanetary Mission Design<br/>Porkchop Plots & C3 Injection Sizing"]:::app
        FLYBY["Patched-Conic Gravity Assist (flyby.py)<br/>Hyperbolic Turn-Angle Matching (Earth-Venus-Mars)"]:::app
        CR3BP["Cislunar 3-Body Dynamics (cr3bp.py)<br/>Synodic Rotating Frame & L1-L5 Solvers"]:::app
        SWARM["Relative Swarm Dynamics (swarm.py)<br/>ECI ↔ Curvilinear LVLH / Hill Frame"]:::app
    end

    %% 6. Outputs & Results
    subgraph OutputLayer ["6. Outputs & Visualizations"]
        OUT_TRAJ["Propagated Ephemerides & Covariance Histories"]:::output
        OUT_PLOTS["Interactive Visualizations<br/>3D Orbits, LVLH Docking, Porkchop Plots"]:::output
        OUT_BUDGET["Flight Optimization Deliverables<br/>Two-Impulse Δv Budget (Δv₀, Δvf) & C3 Capacity"]:::output
    end

    %% Connections
    IN_CONST --> EPH
    IN_CONST --> DynamicsLayer
    IN_BODY --> DynamicsLayer

    EPH --> FRAME
    FRAME --> F_3RD
    FRAME --> LAMBERT

    F_GRAV --> SUM
    F_J2 --> SUM
    F_DRAG --> SUM
    F_SRP --> SUM
    F_3RD --> SUM
    F_THRUST --> SUM
    F_TENSOR --> DIFF_EQ

    SUM --> DIFF_EQ
    IN_STATE --> RK4
    IN_STATE --> RK45
    DIFF_EQ --> RK4
    DIFF_EQ --> RK45
    RK45 --> CONSERV
    RK4 --> CONSERV

    LAMBERT --> TARGET
    DIFF_EQ --> TARGET
    LAMBERT --> PORKCHOP
    PORKCHOP --> FLYBY
    LAMBERT -. Initial State / Transfer .-> IN_STATE

    RK45 --> CR3BP
    RK45 --> SWARM

    RK4 --> OUT_TRAJ
    RK45 --> OUT_TRAJ
    TARGET --> OUT_BUDGET
    TARGET --> OUT_PLOTS
    FLYBY --> OUT_BUDGET
    PORKCHOP --> OUT_PLOTS
    CR3BP --> OUT_PLOTS
    SWARM --> OUT_PLOTS
```

### Verification & Cross-Validation Suite Architecture

```mermaid
flowchart TD
    %% Global Styling (Matches System Architecture Palette)
    classDef trigger fill:#1e293b,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc;
    classDef core fill:#0f172a,stroke:#818cf8,stroke-width:1.5px,color:#f8fafc;
    classDef solver fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#f8fafc;
    classDef gmat fill:#701a75,stroke:#f472b6,stroke-width:1.5px,color:#f8fafc;
    classDef output fill:#451a03,stroke:#fb923c,stroke-width:1.5px,color:#f8fafc;

    %% 1. Entrypoint
    subgraph Runner ["1. Test Discovery & Environment Detection"]
        CLI["unittest Discovery<br/>python -m unittest discover tests"]:::trigger
        ENV{"GMAT_ROOT Set &<br/>gmatpy Loaded?"}:::trigger
    end

    %% 2. Core Standalone Suite (40 Tests)
    subgraph Standalone ["2. Standalone Physics & Invariant Suite (40 Tests — Always Active)"]
        T_INT["Integrators & Conservation<br/>test_energy_conservation.py · test_propagator.py"]:::solver
        T_FORCE["Forces, Ephemeris & Time<br/>test_forces.py · test_ephemeris.py · test_time.py"]:::core
        T_NAV["Targeting, Lambert & STM<br/>test_stm_targeting.py · test_lambert.py · test_flyby.py"]:::core
        T_MULTI["Multi-Body, Swarm & Launchers<br/>test_cr3bp.py · test_swarm.py · test_launchers.py"]:::core
    end

    %% 3. Optional GMAT Cross-Validation (1 Test / 3 SubTests)
    subgraph GMATSuite ["3. NASA GMAT R2026a Cross-Validation (test_gmat_validation.py)"]
        SKIP["@unittest.skipUnless(HAS_GMAT)<br/>Cleanly Skipped in CI / Non-GMAT Hosts"]:::gmat
        GMAT_PROP["GMAT In-Memory Engine<br/>ODEModel + PropSetup + RungeKutta89 (tol 1e-12)"]:::gmat
        PY_PROP["NewtonianPropagator Engine<br/>core.forces + rk45_adaptive (rtol 1e-12)"]:::solver
        RES["Residual Assertions (dR, dV across 3 subTests)<br/>LEO Point Mass (0.97 m) · J2-J4 (39.71 m) · GTO (817.96 km)"]:::output
    end

    %% 4. Gate
    PASS["CI / Local Verification Gate<br/>40 Passed (CI) · 41 Passed (Local GMAT)"]:::output

    %% Connections
    CLI --> Standalone
    CLI --> ENV
    ENV -- "No (CI / Default)" --> SKIP
    ENV -- "Yes (GMAT_ROOT)" --> GMAT_PROP
    ENV -- "Yes (GMAT_ROOT)" --> PY_PROP

    GMAT_PROP --> RES
    PY_PROP --> RES

    Standalone --> PASS
    SKIP --> PASS
    RES --> PASS
```
---

## License

This project is licensed under the MIT License - see the [**LICENSE**](https://raw.githubusercontent.com/mukid1805/NewtonianPropagator/refs/heads/main/LICENSE) for details.

---
