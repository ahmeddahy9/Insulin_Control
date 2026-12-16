"""PRIORITY 3 - optimisation diagnostics (multi-start, wider bounds, parameter stability).

3a PID: baseline bounds (Ki in [0, 0.1]) vs log10(Ki) in [-9, -0.5]; nominal objective AND a
        mismatch-aware objective (T0 + six parameter-shift scenarios).
3b Fuzzy: S_u_pos upper bound 12.6 / 14 / 28 / 56 with wide S_e_pos, S_de bounds.
Same objective, same DE budget (1,980 evaluations/seed), same number of seeds for both controllers.
"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
from insulin_control.scenarios import mc_scenarios, primary_suite
from insulin_control.params import NOMINAL
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

budget = float(sys.argv[1]) if len(sys.argv) > 1 else 250.0
t_start = time.time()

def left(): return max(budget - (time.time() - t_start), 0)

MM_SET = [t0()] + [Scenario(f"mm_{k}_{m}", patient=NOMINAL.scaled(**{k: m}), group="mm")
                   for k, m in (("p3", 0.7), ("p3", 1.3), ("p4", 0.7), ("p4", 1.3), ("p1", 0.7), ("p2", 1.3))]

JOBS = []   # (tag, kind, bounds, scenarios)
JOBS += [("wide_nf", "PID_logKi", BOUNDS_WIDE["PID_logKi"], [t0()]),
         ("wide_nf", "Fuzzy", BOUNDS_WIDE["Fuzzy"], [t0()])]
for ub in (14.0, 28.0):
    b = [list(x) for x in BOUNDS_WIDE["Fuzzy"]]; b[2] = (1.0, ub)
    JOBS.append((f"sup{int(ub)}_nf", "Fuzzy", [tuple(x) for x in b], [t0()]))
JOBS += [("wide_mm", "PID_logKi", BOUNDS_WIDE["PID_logKi"], MM_SET),
         ("wide_mm", "Fuzzy", BOUNDS_WIDE["Fuzzy"], MM_SET),
         ("base_mm", "PID", BOUNDS_BASE["PID"], MM_SET),
         ("base_mm", "Fuzzy", BOUNDS_BASE["Fuzzy"], MM_SET)]
ok = True
for tag, kind, b, scs in JOBS:
    _, d = tune_all_seeds(tag, kind, b, scs, budget_s=left())
    ok &= d
    if not d: break
if not ok:
    print("INCOMPLETE - rerun to resume"); sys.exit(0)

# ----------------------------------------------------------------- report
def all_seeds(tag, kind):
    return sorted([json.load(open(os.path.join(TUNE_DIR, f))) for f in os.listdir(TUNE_DIR)
                   if f.startswith(f"{tag}_{kind}_seed")], key=lambda r: r["seed"])

rows = []
def add(tag, kind, label):
    for r in all_seeds(tag, kind):
        x = list(r["x"])
        if kind == "PID_logKi": x[1] = 10 ** x[1]
        names = ["Kp", "Ki", "Kd"] if kind.startswith("PID") else ["S_e_pos", "S_de", "S_u_pos"]
        rows.append(dict(setting=label, tag=tag, kind=kind, seed=r["seed"], J=r["J"], track=r["track"],
                         penalty=r["penalty"], **{n: v for n, v in zip(names, x)},
                         at_bound="|".join(f"{n}:{'Y' if b else 'n'}" for n, b in zip(names, r["at_bound"]))))
add("nf", "PID", "PID base bounds, nominal obj"); add("wide_nf", "PID_logKi", "PID wide bounds (log Ki), nominal obj")
add("nf", "Fuzzy", "Fuzzy base bounds (S_u_pos<=12.6), nominal obj")
add("sup14_nf", "Fuzzy", "Fuzzy S_u_pos<=14"); add("sup28_nf", "Fuzzy", "Fuzzy S_u_pos<=28")
add("wide_nf", "Fuzzy", "Fuzzy wide bounds (S_u_pos<=56)")
add("base_mm", "PID", "PID base bounds, mismatch-aware obj"); add("wide_mm", "PID_logKi", "PID wide bounds, mismatch-aware obj")
add("base_mm", "Fuzzy", "Fuzzy base bounds, mismatch-aware obj"); add("wide_mm", "Fuzzy", "Fuzzy wide bounds, mismatch-aware obj")
seeds_df = pd.DataFrame(rows); seeds_df.to_csv(os.path.join(CSV_DIR, "exp3_optimization_all_seeds.csv"), index=False)

def stab(g):
    cols = [c for c in ("Kp", "Ki", "Kd", "S_e_pos", "S_de", "S_u_pos") if g[c].notna().all()]
    d = dict(n_seeds=len(g), J_best=g.J.min(), J_median=g.J.median(), J_spread=g.J.max() - g.J.min())
    for c in cols:
        d[f"{c}_median"] = g[c].median(); d[f"{c}_min"] = g[c].min(); d[f"{c}_max"] = g[c].max()
        d[f"{c}_cv"] = g[c].std() / abs(g[c].mean()) if g[c].mean() else np.nan
    d["seeds_with_bound_hits"] = int((g.at_bound.str.contains(":Y")).sum())
    return pd.Series(d)
stab_df = seeds_df.groupby("setting").apply(stab, include_groups=False).reset_index()
stab_df.to_csv(os.path.join(CSV_DIR, "exp3_optimization_stability.csv"), index=False)
print(stab_df.T.round(5).to_string())

# ---- held-out comparison of the best-seed controllers --------------------------------------------
best = {}
def pick(label, tag, kind):
    r = best_of(all_seeds(tag, kind)); best[label] = controller_from(kind, r["x"]); return r
pick("PID_base_nominal", "nf", "PID"); pick("PID_wide_nominal", "wide_nf", "PID_logKi")
pick("PID_base_mismatchaware", "base_mm", "PID"); pick("PID_wide_mismatchaware", "wide_mm", "PID_logKi")
pick("Fuzzy_base_nominal", "nf", "Fuzzy"); pick("Fuzzy_sup14_nominal", "sup14_nf", "Fuzzy")
pick("Fuzzy_sup28_nominal", "sup28_nf", "Fuzzy"); pick("Fuzzy_wide_nominal", "wide_nf", "Fuzzy")
pick("Fuzzy_base_mismatchaware", "base_mm", "Fuzzy"); pick("Fuzzy_wide_mismatchaware", "wide_mm", "Fuzzy")

test = mc_scenarios(50)
shift = [s for s in primary_suite() if s.group in ("param_shift", "meal", "disturbance")]
rows = []
for nm, c in best.items():
    for grp, scs in (("clean_mc", test), ("param_meal_dist_suite", shift)):
        for s in scs:
            rows.append(dict(config=nm, group=grp, scenario=s.name, **metrics(run(c, s, "A"))))
ho = pd.DataFrame(rows); ho.to_csv(os.path.join(CSV_DIR, "exp3_heldout_per_run.csv"), index=False)
hs = ho.groupby(["group", "config"]).agg(median_MAE=("MAE", "median"), mean_MAE=("MAE", "mean"),
                                         worst_Gmin=("Gmin", "min"), cases_below70=("below70", "sum"),
                                         median_du_rms=("du_rms", "median")).reset_index()
hs.to_csv(os.path.join(CSV_DIR, "exp3_heldout_summary.csv"), index=False)
print(hs.round(3).to_string(index=False))

# ---- plots ---------------------------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
sd = seeds_df
for lab, col, k in (("PID base bounds, nominal obj", "#c0392b", 0), ("PID wide bounds (log Ki), nominal obj", "#e59866", 0),
                    ("PID base bounds, mismatch-aware obj", "#7d3c98", 0), ("PID wide bounds, mismatch-aware obj", "#bb8fce", 0)):
    g = sd[sd.setting == lab]; ax[0].scatter(g.Kd, g.Ki.clip(lower=1e-9), c=col, label=lab, s=40)
ax[0].set_yscale("log"); ax[0].set_xlabel("Kd"); ax[0].set_ylabel("Ki (log)"); ax[0].legend(fontsize=6); ax[0].grid(alpha=.3)
ax[0].set_title("PID: where does Ki go?")
for lab, col in (("Fuzzy base bounds (S_u_pos<=12.6), nominal obj", "#2471a3"), ("Fuzzy S_u_pos<=14", "#5dade2"),
                 ("Fuzzy S_u_pos<=28", "#48c9b0"), ("Fuzzy wide bounds (S_u_pos<=56)", "#1e8449")):
    g = sd[sd.setting == lab]; ax[1].scatter(g.S_u_pos, g.J, c=col, label=lab, s=40)
ax[1].set_xlabel("S_u_pos"); ax[1].set_ylabel("J (nominal objective)"); ax[1].legend(fontsize=6); ax[1].grid(alpha=.3)
ax[1].set_title("Fuzzy: S_u_pos vs bound")
for lab, col in (("PID base bounds, nominal obj", "#c0392b"), ("PID wide bounds (log Ki), nominal obj", "#e59866"),
                 ("Fuzzy base bounds (S_u_pos<=12.6), nominal obj", "#2471a3"), ("Fuzzy wide bounds (S_u_pos<=56)", "#1e8449")):
    g = sd[sd.setting == lab]; ax[2].scatter([lab[:14]] * len(g), g.J, c=col, s=40)
ax[2].set_ylabel("J per seed"); ax[2].tick_params(axis="x", labelsize=6, rotation=15); ax[2].grid(alpha=.3)
ax[2].set_title("Seed-to-seed spread (equal budgets)")
fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "exp3_optimization.png"), dpi=140); plt.close(fig)
print("exp3 done")
