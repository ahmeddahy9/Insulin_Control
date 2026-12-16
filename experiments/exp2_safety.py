"""PRIORITY 2 - safety evaluation with scenarios in which the safety penalty is ACTIVE.

2a  Penalty activity: are the G_c penalty / low-glucose events present at the tuned optimum
    of (i) the primary tuning, (ii) a tuning performed on hypo-prone patients?
2b  Levels A / B / C on 100 independent hypo-prone test patients (paired by scenario + noise).
2c  Predictive-supervisor robustness under insulin-sensitivity (p3) and clearance (p4) mismatch.
No claim of safety guarantees is made: results are counts in a finite simulated set.
"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
from insulin_control.scenarios import hypo_prone_scenarios, SEED_HYPO
from insulin_control.params import NOMINAL, MEAL_D0
from insulin_control.stats import paired_summary
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_TEST = int(os.environ.get("N_HYPO", 100))
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 250.0
t_start = time.time()
HYPO_TUNE = hypo_prone_scenarios(6, seed0=SEED_HYPO + 5_000)        # disjoint from test (SEED_HYPO..)
H_SEEDS = [0, 1, 2]

# --- tune on the hypo-prone set (penalty weight M=100, Gc=80) and with M=0 as control -------
ok = True
for tag, M in (("hypoM100", 100.0), ("hypoM0", 0.0)):
    for kind in ("PID", "Fuzzy"):
        _, d = tune_all_seeds(tag, kind, BOUNDS_BASE[kind], HYPO_TUNE, seeds=H_SEEDS,
                              budget_s=max(budget - (time.time() - t_start), 0), M=M, Gc=80.0)
        ok &= d
if not ok:
    print("INCOMPLETE - rerun to resume"); sys.exit(0)

def best3(tag, kind):
    res = [json.load(open(os.path.join(TUNE_DIR, f"{tag}_{kind}_seed{s}.json"))) for s in H_SEEDS]
    return best_of(res)

CFG = {}
for kind in ("PID", "Fuzzy"):
    CFG[f"{kind}_primary(nf)"] = controller_from(kind, load_tuned("nf", kind)["x"])
    CFG[f"{kind}_hypoTuned(M=100)"] = controller_from(kind, best3("hypoM100", kind)["x"])
    CFG[f"{kind}_hypoTuned(M=0)"] = controller_from(kind, best3("hypoM0", kind)["x"])

# ---- 2a penalty activity on the hypo-prone TUNING set -------------------------------------------
rows = []
for name, c in CFG.items():
    parts = [objective(run(c, s, "A"), 100.0, 80.0) for s in HYPO_TUNE]
    rows.append(dict(config=name, mean_J=np.mean([p[0] for p in parts]), mean_tracking=np.mean([p[1] for p in parts]),
                     mean_penalty=np.mean([p[2] for p in parts]),
                     scenarios_with_active_penalty=int(sum(p[2] > 0 for p in parts)), n=len(parts)))
d2a = pd.DataFrame(rows); d2a.to_csv(os.path.join(CSV_DIR, "exp2a_penalty_activity.csv"), index=False)
print("== 2a penalty activity (hypo-prone tuning set, Level A) =="); print(d2a.round(3).to_string(index=False))
nominal_pen = [objective(run(CFG[f"{k}_primary(nf)"], t0(), "A"))[2] for k in ("PID", "Fuzzy")]
print("penalty term on the nominal T0 scenario for primary tuning (PID, Fuzzy):", nominal_pen)

# ---- 2b safety levels on hypo-prone TEST set ---------------------------------------------------------
test_sc = hypo_prone_scenarios(N_TEST, seed0=SEED_HYPO)
rows = []
for name, c in CFG.items():
    for lvl in "ABC":
        for s in test_sc:
            m = metrics(run(c, s, lvl))
            rows.append(dict(config=name, level=lvl, scenario=s.name, sigma=s.noise_sigma, **m))
d2b = pd.DataFrame(rows); d2b.to_csv(os.path.join(CSV_DIR, "exp2b_levels_per_run.csv"), index=False)
sm = d2b.groupby(["config", "level"]).agg(n=("MAE", "size"), cases_below70=("below70", "sum"),
                                          median_Gmin=("Gmin", "median"), worst_Gmin=("Gmin", "min"),
                                          median_t_below70=("t_below70", "median"),
                                          mean_t_below70=("t_below70", "mean"),
                                          median_MAE=("MAE", "median"), median_TIR=("TIR", "median"),
                                          median_du_rms=("du_rms", "median"),
                                          mean_interventions=("interventions", "mean")).reset_index()
sm.to_csv(os.path.join(CSV_DIR, "exp2b_levels_summary.csv"), index=False)
print("\n== 2b hypo-prone test set (n=%d) ==" % N_TEST); print(sm.round(3).to_string(index=False))
prow = []
for name in CFG:
    for lv in ("B", "C"):
        for ref in ("A", "B"):
            if lv <= ref: continue
            a = d2b[(d2b.config == name) & (d2b.level == lv)].sort_values("scenario")
            b = d2b[(d2b.config == name) & (d2b.level == ref)].sort_values("scenario")
            for met in ("Gmin", "t_below70", "MAE"):
                prow.append(dict(config=name, level=lv, vs=ref, metric=met, **paired_summary(a[met], b[met])))
pd.DataFrame(prow).to_csv(os.path.join(CSV_DIR, "exp2b_levels_paired_stats.csv"), index=False)

# ---- 2c predictive-supervisor mismatch -------------------------------------------------------------
rows = []
SENS = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
for cname in ("PID_primary(nf)", "Fuzzy_primary(nf)"):
    c = CFG[cname]
    for sens in SENS:
        for clear in (1.0, 0.7):
            for i in range(30):
                rng = np.random.default_rng(SEED_HYPO + 30_000 + i)
                d0 = MEAL_D0 * float(rng.uniform(0.3, 0.8))
                p = NOMINAL.scaled(p3=sens, p4=clear)
                s = Scenario(f"mm_{sens}_{clear}_{i}", patient=p, meals=((0.0, d0),), noise_sigma=5.0,
                             noise_seed=SEED_HYPO + 40_000 + i, group="mismatch")
                for lvl in "ABC":
                    m = metrics(run(c, s, lvl))
                    rows.append(dict(config=cname, p3_mult=sens, p4_mult=clear, level=lvl, scenario=s.name, **m))
d2c = pd.DataFrame(rows); d2c.to_csv(os.path.join(CSV_DIR, "exp2c_mismatch_per_run.csv"), index=False)
g = d2c.groupby(["config", "p3_mult", "p4_mult", "level"]).agg(
    n=("Gmin", "size"), cases_below70=("below70", "sum"), median_Gmin=("Gmin", "median"),
    worst_Gmin=("Gmin", "min"), mean_t_below70=("t_below70", "mean"), median_MAE=("MAE", "median")).reset_index()
g.to_csv(os.path.join(CSV_DIR, "exp2c_mismatch_summary.csv"), index=False)
print("\n== 2c mismatch (p4 mult = 1.0) =="); print(g[g.p4_mult == 1.0].round(2).to_string(index=False))

# ---- plots -----------------------------------------------------------------------------------------
lc = {"A": "#7f8c8d", "B": "#f39c12", "C": "#27ae60"}
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
cfgs = list(CFG)
for k, (met, yl) in enumerate((("cases_below70", "cases with G<70 mg/dL"), ("median_Gmin", "median minimum glucose [mg/dL]"))):
    for li, lv in enumerate("ABC"):
        vals = [float(sm[(sm.config == c) & (sm.level == lv)][met].iloc[0]) for c in cfgs]
        ax[k].bar(np.arange(len(cfgs)) + (li - 1) * .27, vals, .27, label=f"Level {lv}", color=lc[lv])
    ax[k].set_xticks(range(len(cfgs))); ax[k].set_xticklabels([c.replace("_", "\n") for c in cfgs], fontsize=7)
    ax[k].set_ylabel(yl); ax[k].grid(alpha=.3, axis="y")
    if met == "median_Gmin": ax[k].axhline(70, color="k", ls="--", lw=1)
ax[0].legend(); fig.suptitle(f"Safety levels on {N_TEST} hypo-prone patients [reconstructed plant]")
fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "exp2b_safety_levels.png"), dpi=140); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for k, cname in enumerate(("PID_primary(nf)", "Fuzzy_primary(nf)")):
    for lv in "ABC":
        sub = g[(g.config == cname) & (g.level == lv) & (g.p4_mult == 1.0)]
        ax[k].plot(sub.p3_mult, sub.cases_below70, "o-", color=lc[lv], label=f"Level {lv}")
    ax[k].set_xlabel("true insulin sensitivity p3 / nominal p3 (supervisor assumes 1.0)")
    ax[k].set_ylabel("cases G<70 (of 30)"); ax[k].set_title(cname); ax[k].grid(alpha=.3)
ax[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "exp2c_supervisor_mismatch.png"), dpi=140); plt.close(fig)
print("exp2 done")
