"""PRIORITY 1 - expanded held-out sensor-noise experiment (n per noise level, default 50).

Paired noise: every controller sees the identical noise array for a given scenario.
Tuning noise seeds (1000..11999) are disjoint from test seeds (>=100000).
Outputs: CSV (per-run + summary + paired stats) and plots.
"""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from common import *
from insulin_control.scenarios import noise_scenarios, mc_scenarios, SEED_TEST_NOISE
from insulin_control.stats import paired_summary
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

N = int(os.environ.get("N_NOISE", 50))
CFG = {}
for tag, label in (("nf", "noise-free"), ("na", "noise-aware")):
    for kind in ("PID", "Fuzzy"):
        r = load_tuned(tag, kind)
        CFG[f"{kind}_{label}"] = controller_from(kind, r["x"])
CFG.update(archived_controllers())      # reference only: archived gains on the RECONSTRUCTED plant

noise_sc = noise_scenarios(N, SEED_TEST_NOISE)
mc_sc = mc_scenarios(50)
rows = []
for name, c in CFG.items():
    for grp, scs in (("noise", noise_sc), ("clean_mc", mc_sc)):
        for s in scs:
            m = metrics(run(c, s, "A"))
            rows.append(dict(config=name, controller=c.name, group=s.group if grp == "noise" else "clean_mc",
                             scenario=s.name, noise_sigma=s.noise_sigma, noise_seed=s.noise_seed, **m))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(CSV_DIR, "exp1_noise_per_run.csv"), index=False)

# ---- summary table ------------------------------------------------------------
def summ(g):
    return pd.Series(dict(n=len(g), median_MAE=g.MAE.median(), median_RMSE=g.RMSE.median(),
                          median_Gmin=g.Gmin.median(), worst_Gmin=g.Gmin.min(),
                          cases_below70=int(g.below70.sum()), median_t_below70=g.t_below70.median(),
                          median_du_rms=g.du_rms.median(), median_TIR=g.TIR.median()))
summary = df.groupby(["group", "config"]).apply(summ, include_groups=False).reset_index()
summary.to_csv(os.path.join(CSV_DIR, "exp1_noise_summary.csv"), index=False)
print(summary.round(3).to_string(index=False))

# ---- paired comparisons (same scenario, same noise array) ------------------------
pairs = [("PID_noise-free", "Fuzzy_noise-free"), ("PID_noise-aware", "Fuzzy_noise-aware"),
         ("PID_noise-aware", "PID_noise-free"), ("Fuzzy_noise-aware", "Fuzzy_noise-free")]
prow = []
for grp in sorted(df.group.unique()):
    for a, b in pairs:
        A = df[(df.group == grp) & (df.config == a)].sort_values("scenario")
        B = df[(df.group == grp) & (df.config == b)].sort_values("scenario")
        assert list(A.scenario) == list(B.scenario)
        if grp.startswith("noise"):
            assert (A.noise_seed.values == B.noise_seed.values).all()      # paired noise check
        for met in ("MAE", "RMSE", "Gmin", "t_below70", "du_rms"):
            prow.append(dict(group=grp, a=a, b=b, metric=met, **paired_summary(A[met], B[met])))
pd.DataFrame(prow).to_csv(os.path.join(CSV_DIR, "exp1_noise_paired_stats.csv"), index=False)

# ---- plots -----------------------------------------------------------------------
main_cfg = ["PID_noise-free", "Fuzzy_noise-free", "PID_noise-aware", "Fuzzy_noise-aware"]
colors = {"PID_noise-free": "#c0392b", "Fuzzy_noise-free": "#2471a3",
          "PID_noise-aware": "#e59866", "Fuzzy_noise-aware": "#7fb3d5"}
groups = [g for g in ("noise_s5", "noise_s10", "clean_mc") if g in df.group.unique()]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for k, (met, yl) in enumerate((("MAE", "MAE [mg/dL]"), ("Gmin", "minimum glucose [mg/dL]"), ("du_rms", "du_rms"))):
    pos, data, cols, labs = [], [], [], []
    for gi, g in enumerate(groups):
        for ci, cfg in enumerate(main_cfg):
            data.append(df[(df.group == g) & (df.config == cfg)][met].values)
            pos.append(gi * 5 + ci); cols.append(colors[cfg])
    bp = ax[k].boxplot(data, positions=pos, widths=.8, patch_artist=True, showfliers=True,
                       flierprops=dict(markersize=3))
    for p, c in zip(bp["boxes"], cols): p.set_facecolor(c)
    ax[k].set_xticks([gi * 5 + 1.5 for gi in range(len(groups))]); ax[k].set_xticklabels(groups)
    ax[k].set_ylabel(yl); ax[k].grid(alpha=.3)
    if met == "Gmin": ax[k].axhline(70, color="k", ls="--", lw=1)
ax[0].legend([plt.Rectangle((0, 0), 1, 1, color=colors[c]) for c in main_cfg], main_cfg, fontsize=7)
fig.suptitle(f"Held-out sensor noise (n={N}/level) and clean Monte-Carlo (n=50), Level A  [reconstructed plant]")
fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "exp1_boxplots.png"), dpi=140); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.8))
w = .2
for ci, cfg in enumerate(main_cfg):
    vals = [int(df[(df.group == g) & (df.config == cfg)].below70.sum()) for g in groups]
    ax.bar(np.arange(len(groups)) + (ci - 1.5) * w, vals, w, label=cfg, color=colors[cfg])
ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups); ax.set_ylabel("cases with G < 70 mg/dL")
ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y"); ax.set_title("Low-glucose cases")
fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "exp1_below70_cases.png"), dpi=140); plt.close(fig)

# trajectory example under sigma=10 noise (same noise for all four configs)
s = noise_sc[N + 0]
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for cfg in main_cfg:
    r = run(CFG[cfg], s, "A")
    ax[0].plot(r.t, r.G, label=cfg, color=colors[cfg]); ax[1].plot(np.arange(len(r.u_total)) * 5, r.u_total, color=colors[cfg])
ax[0].axhline(70, color="k", ls="--", lw=1); ax[0].axhline(100, color="g", ls=":", lw=1)
ax[0].set_ylabel("G [mg/dL]"); ax[1].set_ylabel("u_total [mU/L/min]"); ax[1].set_xlabel("min")
ax[0].legend(fontsize=7); ax[0].set_title(f"Example run {s.name} (identical noise sequence for all controllers)")
fig.tight_layout(); fig.savefig(os.path.join(PLOT_DIR, "exp1_example_trajectory.png"), dpi=140); plt.close(fig)
print("exp1 done")
