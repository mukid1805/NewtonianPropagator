import os
import sys
import unittest
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

GMAT_ROOT = os.environ.get("GMAT_ROOT", "")
GMAT_BIN = os.path.join(GMAT_ROOT, "bin") if GMAT_ROOT else ""

if GMAT_BIN and os.path.isdir(GMAT_BIN):
    if GMAT_BIN not in sys.path:
        sys.path.insert(0, GMAT_BIN)
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(GMAT_BIN)

try:
    import gmatpy as gmat
    HAS_GMAT = True
except Exception as exc:
    if GMAT_BIN:
        print(f"[GMAT] Import failed ({type(exc).__name__}): {exc}")
    HAS_GMAT = False

from core.forces import (
    accel_atmospheric_drag,
    accel_earth_gravity,
    accel_j2_perturbation,
    accel_j3_perturbation,
    accel_j4_perturbation,
    accel_lunar_gravity,
    accel_solar_radiation_pressure,
)
from core.integrators import rk45_adaptive


@unittest.skipUnless(HAS_GMAT, "GMAT R2026a (Python 3.12) unavailable; set GMAT_ROOT")
class TestGMATValidation(unittest.TestCase):
    """Cross-validates core.forces and core.integrators against NASA GMAT R2026a."""

    DRY_MASS_KG = 850.0
    CD = 2.2
    CR = 1.8
    DRAG_AREA_M2 = 15.0
    SRP_AREA_M2 = 1.0

    @classmethod
    def setUpClass(cls) -> None:
        orig_dir = os.getcwd()
        try:
            os.chdir(GMAT_BIN)
            gmat.Initialize()
        finally:
            os.chdir(orig_dir)

    def _run_gmat_scenario(
        self,
        sma_km: float,
        ecc: float,
        inc_deg: float,
        duration_sec: float,
        zonal_degree: int = 0,
        use_drag: bool = False,
        use_srp: bool = False,
        point_masses: list[str] | None = None,
        epoch_utc: str = "01 Jan 2000 12:00:00.000",
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Propagates a reference trajectory in EarthMJ2000Eq and returns states in km, km/s."""
        orig_dir = os.getcwd()
        try:
            os.chdir(GMAT_BIN)
            gmat.Clear()

            sc = gmat.Construct("Spacecraft", "ValSC")
            sc.SetField("DateFormat", "UTCGregorian")
            sc.SetField("Epoch", epoch_utc)
            sc.SetField("CoordinateSystem", "EarthMJ2000Eq")
            sc.SetField("DisplayStateType", "Keplerian")
            sc.SetField("SMA", sma_km)
            sc.SetField("ECC", ecc)
            sc.SetField("INC", inc_deg)
            sc.SetField("RAAN", 0.0)
            sc.SetField("AOP", 0.0)
            sc.SetField("TA", 0.0)
            sc.SetField("DryMass", self.DRY_MASS_KG)
            sc.SetField("Cd", self.CD)
            sc.SetField("Cr", self.CR)
            sc.SetField("DragArea", self.DRAG_AREA_M2)
            sc.SetField("SRPArea", self.SRP_AREA_M2)

            fm = gmat.Construct("ODEModel", "ValFM")

            if zonal_degree > 0:
                earth_grav = gmat.Construct("GravityField")
                earth_grav.SetField("BodyName", "Earth")
                earth_grav.SetField("PotentialFile", "JGM2.cof")
                earth_grav.SetField("Degree", zonal_degree)
                earth_grav.SetField("Order", 0)
                fm.AddForce(earth_grav)
            else:
                earth_grav = gmat.Construct("PointMassForce")
                earth_grav.SetField("BodyName", "Earth")
                fm.AddForce(earth_grav)

            if point_masses:
                for body in point_masses:
                    pm = gmat.Construct("PointMassForce")
                    pm.SetField("BodyName", body)
                    fm.AddForce(pm)

            if use_srp:
                srp = gmat.Construct("SolarRadiationPressure")
                fm.AddForce(srp)

            if use_drag:
                drag = gmat.Construct("DragForce")
                atmos = gmat.Construct("JacchiaRoberts")
                drag.SetReference(atmos)
                fm.AddForce(drag)

            prop = gmat.Construct("PropSetup", "ValProp")
            rk89 = gmat.Construct("RungeKutta89", "ValRK89")
            rk89.SetField("InitialStepSize", 60.0)
            rk89.SetField("Accuracy", 1e-12)
            rk89.SetField("MinStep", 0.001)
            rk89.SetField("MaxStep", 2700.0)

            prop.SetReference(rk89)
            prop.SetReference(fm)
            prop.AddPropObject(sc)

            gmat.Initialize()
            prop.PrepareInternals()
            integrator = prop.GetPropagator()

            state0 = integrator.GetState()
            r0 = np.array(state0[0:3], dtype=float)
            v0 = np.array(state0[3:6], dtype=float)

            elapsed = 0.0
            while elapsed < duration_sec - 1e-9:
                step = min(60.0, duration_sec - elapsed)
                integrator.Step(step)
                elapsed += integrator.GetStepTaken()

            statef = integrator.GetState()
            rf = np.array(statef[0:3], dtype=float)
            vf = np.array(statef[3:6], dtype=float)
            return (r0, v0), (rf, vf)
        finally:
            gmat.Clear()
            os.chdir(orig_dir)

    def _run_python_scenario(
        self,
        r0_km: np.ndarray,
        v0_km_s: np.ndarray,
        duration_sec: float,
        zonal_degree: int = 0,
        use_drag: bool = False,
        use_srp: bool = False,
        use_moon: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagates initial state in SI units via rk45_adaptive and returns km, km/s."""
        y0_si = np.concatenate([r0_km * 1000.0, v0_km_s * 1000.0])

        def eom(t: float, y: np.ndarray) -> np.ndarray:
            r = y[0:3]
            v = y[3:6]
            acc = accel_earth_gravity(r)

            if zonal_degree >= 2:
                acc = acc + accel_j2_perturbation(r)
            if zonal_degree >= 3:
                acc = acc + accel_j3_perturbation(r)
            if zonal_degree >= 4:
                acc = acc + accel_j4_perturbation(r)
            if use_moon:
                acc = acc + accel_lunar_gravity(r, t)
            if use_srp:
                acc = acc + accel_solar_radiation_pressure(
                    r, self.CR, self.SRP_AREA_M2, self.DRY_MASS_KG
                )
            if use_drag:
                acc = acc + accel_atmospheric_drag(
                    r, v, self.CD, self.DRAG_AREA_M2, self.DRY_MASS_KG
                )

            return np.concatenate([v, acc])

        _, y_hist = rk45_adaptive(
            eom,
            t_span=(0.0, duration_sec),
            y0=y0_si,
            rtol=1e-12,
            atol=1e-14,
            h_init=30.0,
            h_max=300.0,
        )
        yf_si = y_hist[-1]
        return yf_si[0:3] / 1000.0, yf_si[3:6] / 1000.0

    def test_multi_scenario_propagation(self) -> None:
        """Evaluates position and velocity residuals against GMAT across force tiers."""
        scenarios = [
            {
                "name": "LEO Two-Body Point Mass (24h)",
                "sma": 6878.14,
                "ecc": 0.001,
                "inc": 51.6,
                "dur": 86400.0,
                "deg": 0,
                "drag": False,
                "srp": False,
                "moon": False,
                "max_pos_err_m": 2.0,
            },
            {
                "name": "LEO Zonal Harmonics J2-J4 (24h, J2000)",
                "sma": 6878.14,
                "ecc": 0.001,
                "inc": 51.6,
                "dur": 86400.0,
                "deg": 4,
                "drag": False,
                "srp": False,
                "moon": False,
                "max_pos_err_m": 50.0,
            },
            {
                "name": "GTO J2 + Analytical Moon/SRP (48h)",
                "sma": 24364.0,
                "ecc": 0.73,
                "inc": 28.5,
                "dur": 172800.0,
                "deg": 2,
                "drag": False,
                "srp": True,
                "moon": True,
                "max_pos_err_m": 1_000_000.0,
            },
        ]

        print("\n--- GMAT R2026a Cross-Validation Residuals ---")
        for cfg in scenarios:
            with self.subTest(scenario=cfg["name"]):
                pm_list = ["Luna"] if cfg["moon"] else None
                (r0, v0), (r_gmat, v_gmat) = self._run_gmat_scenario(
                    sma_km=cfg["sma"],
                    ecc=cfg["ecc"],
                    inc_deg=cfg["inc"],
                    duration_sec=cfg["dur"],
                    zonal_degree=cfg["deg"],
                    use_drag=cfg["drag"],
                    use_srp=cfg["srp"],
                    point_masses=pm_list,
                )

                r_py, v_py = self._run_python_scenario(
                    r0_km=r0,
                    v0_km_s=v0,
                    duration_sec=cfg["dur"],
                    zonal_degree=cfg["deg"],
                    use_drag=cfg["drag"],
                    use_srp=cfg["srp"],
                    use_moon=cfg["moon"],
                )

                pos_err_m = float(np.linalg.norm(r_py - r_gmat) * 1000.0)
                vel_err_mms = float(np.linalg.norm(v_py - v_gmat) * 1e6)
                print(f"{cfg['name']:<42} | dR = {pos_err_m:10.4f} m | dV = {vel_err_mms:10.4f} mm/s")

                self.assertLess(
                    pos_err_m,
                    cfg["max_pos_err_m"],
                    f"{cfg['name']} position residual {pos_err_m:.4f} m exceeds limit",
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)