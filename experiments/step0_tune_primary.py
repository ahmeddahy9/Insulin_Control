"""Primary tuning on the nominal noise-free T0 scenario and noise-aware tuning on six noisy
T0 realisations. Same DE budget (1,980 evaluations/seed), same objective, N seeds each."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *

budget = float(sys.argv[1]) if len(sys.argv) > 1 else 240.0
t_start = time.time()
done_all = True
for tag, scen in (("nf", [t0()]), ("na", tuning_noise_scenarios())):
    for kind in ("PID", "Fuzzy"):
        left = budget - (time.time() - t_start)
        res, done = tune_all_seeds(tag, kind, BOUNDS_BASE[kind], scen, budget_s=max(left, 0))
        done_all &= done
        for r in res:
            print(f"{tag:2s} {kind:5s} seed{r['seed']} J={r['J']:.3f} x={[round(v,5) for v in r['x']]} "
                  f"bound={r['at_bound']} {r['seconds']:.0f}s")
print("ALL DONE" if done_all else "INCOMPLETE - rerun to resume")
