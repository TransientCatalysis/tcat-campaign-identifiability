"""Fig. crossover: fixed-feed CO oxidation at 500 K, 1 bar; PSSH coverages vs p_CO (O2 balance).

Each point relaxes the clean surface to steady state at the prescribed gas (tcat forward),
as the archived gen_figures.py fig2 solved each point independently. Sensitivity to a
+1 meV change in Ea2 by forward difference, as archived. Writes results/coverage_crossover_v3.json.
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcat_ident import coox as C  # noqa: E402

T = 500.0
p = np.logspace(np.log10(0.003), np.log10(0.5), 100)


def sweep(Ea):
    k = C.rate_constants(np.full(3, C.eyring(T)), Ea, T)
    out = []
    for pc in p:
        th, _ = C.relax_surface(k, np.array([pc, 1 - pc, 0.0]), C.clean_surface())
        out.append(th[0])
    return np.array(out)


th0 = sweep(C.EA_TRUE)
Ep = C.EA_TRUE.copy(); Ep[1] += 0.001
sens = (sweep(Ep) - th0) / 0.001
i03 = int(np.argmin(np.abs(p - 0.03)))
res = {"p_CO": p.tolist(), "theta_CO": th0.tolist(), "dtheta_dEa2": sens.tolist(),
       "theta_at_0.5": float(th0[-1]), "p_near_0.03": float(p[i03]), "theta_near_0.03": float(th0[i03]),
       "p_at_max_abs_sens": float(p[int(np.argmax(np.abs(sens)))])}
json.dump(res, open(ROOT / "results" / "coverage_crossover_v3.json", "w"), indent=1)
print({k: v for k, v in res.items() if not isinstance(v, list)})
