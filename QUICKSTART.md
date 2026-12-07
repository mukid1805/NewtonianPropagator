# Quickstart Guide

A step-by-step operational guide to configuring the environment, installing dependencies, and executing baseline orbital mechanics simulations with **NewtonianPropagator**.

---

## 1. Prerequisites

Ensure you have either **Conda / Mamba** (recommended) or **Python 3.10+** installed.

---

## 2. Clone & Environment Setup

### Option A: Using Conda (Recommended)
```bash
# Clone the repository
git clone [https://github.com/mukid1805/NewtonianPropagator.git](https://github.com/mukid1805/NewtonianPropagator.git)
cd NewtonianPropagator

# Create and activate the conda environment
conda env create -f environment.yml
conda activate astrodynamics
```

### Option B: Using Pip & Virtual Environment
```bash
# Clone the repository
git clone [https://github.com/mukid1805/NewtonianPropagator.git](https://github.com/mukid1805/NewtonianPropagator.git)
cd NewtonianPropagator

# Create and activate a venv
python -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```
---

## 3. Verify the Installation
Run the automated numerical validation suite to verify the RK4 integrator's symplectic-like energy conservation:
```bash
python -m unittest discover tests
```
Expected output:
```text
.....          
--- RK45 Adaptive Energy Conservation Verification ---
Orbit Type: Highly Elliptical GTO (e = 0.7265)
Number of Orbits: 3
Total Adaptive Steps Taken: 838
Initial Specific Energy: -8160972.2307 J/kg
Maximum Relative Energy Drift: 8.14e-10
.
--- RK4 Energy Conservation Verification ---
Orbit Type: Circular LEO (e = 0)
Number of Orbits: 5
Initial Specific Energy: -28975901.5995 J/kg
Maximum Relative Energy Drift: 4.54e-12
..................................
----------------------------------------------------------------------
Ran 40 tests in 2.960s

OK
```


> The optional NASA GMAT cross-validation suite: To run [`tests/test_gmat_validation.py`](./tests/test_gmat_validation.py), 
set the `GMAT_ROOT` environment variable to your local GMAT installation directory,
then reopen your terminal before running `python -m unittest discover tests`.

**Windows (PowerShell):**

```bash
[Environment]::SetEnvironmentVariable("GMAT_ROOT", "D:\GMAT\R2026a", "User")
```

**Linux / macOS:**

```bash
export GMAT_ROOT=~/GMAT/R2026a
```

*When `GMAT_ROOT` is unset (such as in CI pipelines), `unittest` skips the GMAT benchmark automatically.*

To check and verify the resolved dynamic version from Git metadata using `setuptools_scm`, run the CLI command:

```bash
python -m setuptools_scm
```

---

## 4. Run Interactive CLI
Launch the main interactive selector to run any scenario and generate 3D/2D plots:
```bash
python main.py
```
Expected output:
```text
=================================================================
      NEWTONIAN MULTI-BODY & SWARM DYNAMICS PROPAGATOR
=================================================================
1. Scenario 1: Lunar 3rd-Body & Impulsive Directional Burn
2. Scenario 2: LEO Trajectory with Drag, SRP & J2 Precession
3. Scenario 3: 30-Day Electric Low-Thrust Orbit Raising Spiral
4. Scenario 4: Higher-Order Harmonics (J3, J4) & Frozen Orbit
5. Scenario 5: Multi-Agent Satellite Swarm & LVLH Relative Motion
6. Scenario 6: Cislunar Free-Return Trajectory & Lagrange Points
7. Scenario 7: Earth-to-Mars Interplanetary Mission Design & Flight Dynamics
8. Scenario 8: Multi-Leg & Gravity Assist Transfers (Earth-Venus-Mars)
9. Scenario 9: Two-Impulse Orbital Rendezvous and Docking
x. Exit
=================================================================
Select a scenario to run [1-9]: 
```
---

## 5. Run Individual Scenarios Directly
You can execute any scenario directly using Python's `-m` module flag:
```bash
# Continuous low-thrust spiral with mass depletion
python -m examples.ex03_electric_orbit_raising

# Multi-satellite formation flying in the LVLH frame
python -m examples.ex05_satellite_swarm_lvlh

# Apollo-style Earth-Moon figure-8 free-return & Lagrange points
python -m examples.ex06_cislunar_free_return

# Interplanetary Earth-Mars porkchop scan & Lambert transfer arc
python -m examples.ex07_earth_mars_transfer
```
---

## 6. Minimal Python Code Example
You can write custom simulations directly using the starter templates in `customscripts/`:

* `customscripts/template_custom_orbit.py`: High-order perturbation analysis and geocentric propagation.

* `customscripts/template_interplanetary_mission.py`: Lambert boundary value targeting and launch vehicle injection sizing.

### Example A: LEO Orbit with Perturbations

```python
import numpy as np
from core.propagator import SpacecraftPropagator
from core.constants import R_EARTH, G_EARTH

# 1. Define initial state (500 km altitude circular orbit)
r0 = np.array([R_EARTH + 500_000.0, 0.0, 0.0])
v_mag = np.sqrt(G_EARTH / np.linalg.norm(r0))
v0 = np.array([0.0, v_mag, 0.0])

# 2. Configure propagator with perturbations
engine = SpacecraftPropagator(
    mass=500.0,
    use_j2=True,
    use_j3=True,
    use_drag=True,
    drag_area=2.0,
    cd=2.2
)

# 3. Propagate for 3 orbits (~5 hours)
period = 2.0 * np.pi * np.sqrt(np.linalg.norm(r0)**3 / G_EARTH)
times, states = engine.propagate(r0, v0, t_span=3 * period, dt=5.0)

# 4. Render 3D orbit plot
SpacecraftPropagator.plot_3d(states, title="Custom 500 km LEO Orbit with Drag & J2/J3")
```

### Example B: Interplanetary Lambert Targeting & Launch Vehicle Sizing

```python
import numpy as np
from core.ephemeris import get_planet_state, MU_SUN
from core.lambert import solve_lambert
from core.launchers import get_launcher

# 1. Get Earth departure and Mars arrival states (MJD2000)
r_earth, v_earth = get_planet_state('earth', mjd2000=9812.0)
r_mars, v_mars = get_planet_state('mars', mjd2000=10122.0)

# 2. Solve 2-point boundary value problem across 310 days
tof_sec = 310.0 * 86400.0
v_sc_dep, v_sc_arr = solve_lambert(r_earth, r_mars, tof_sec, MU_SUN, prograde=True)

# 3. Compute injection C3 characteristic energy
c3 = np.linalg.norm(v_sc_dep - v_earth)**2
print(f"Required Departure C3 Energy: {c3:.2f} km^2/s^2")

# 4. Sizing with Launch Vehicle Performance Model
lv = get_launcher("Falcon Heavy (Expendable)")
payload_cap = lv.payload_to_c3(c3)
print(f"Delivered Payload Capacity:   {payload_cap:.1f} kg")
```

#### Inspect Available Launch Vehicles
Query all supported rocket performance curves directly from the terminal:

```bash
python -c "from core import list_available_launchers; print('\n'.join(x['name'] for x in list_available_launchers()))"
```
---

## 7. API Documentation
For exhaustive function signatures, mathematical formulations and argument definitions across all modules (`forces`, `propagator`, `lambert`, `cr3bp`, etc.), visit the hosted **[NewtonianPropagator API Reference](https://mukid1805.github.io/NewtonianPropagator/)**.

---