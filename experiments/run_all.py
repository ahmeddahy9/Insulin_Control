"""Run the whole pipeline (tuning -> exp1 -> exp2 -> exp3). Resumable: tuning results are
cached in results/tuning/*.json. Full run on one CPU core takes roughly 35-45 minutes."""
import subprocess, sys, os
here = os.path.dirname(os.path.abspath(__file__))
for script, args in (("step0_tune_primary.py", ["1e9"]), ("exp1_noise.py", []),
                     ("exp2_safety.py", ["1e9"]), ("exp3_optimization.py", ["1e9"])):
    print(f"\n===== {script} =====", flush=True)
    subprocess.run([sys.executable, os.path.join(here, script), *args], check=True)
