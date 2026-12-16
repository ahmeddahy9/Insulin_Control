# Insulin Control: PID vs Mamdani Fuzzy PD (EBMM) - reconstruction

Simulation research code, not a clinical system. See `docs/RESULTS_SUMMARY.md` first.

    pip install numpy scipy pandas matplotlib pytest scikit-fuzzy   # scikit-fuzzy optional
    python -m pytest tests -q
    python experiments/run_all.py        # ~40 min, resumable (cache: results/tuning/*.json)

To reproduce against the ORIGINAL project: replace the ASSUMED values in `insulin_control/params.py`
(`NOMINAL`, `MC_SPREAD`, `MEAL_D0`, `FUZZY_ASSUMED`, rule matrix `RULES` in controllers.py, bounds in tuning.py),
delete `results/`, and re-run.
