#Runs the MPC run file over a set of scenarios and seeds, one after another, then prints the results table.
#Each run is the run file with RUN_NAME, SCENARIO, SEED (and anything in OVERRIDES) swapped in, written to a temporary
#copy next to it, so the run file itself is never changed. Results go to MPC_runs/<run name>/ as usual, and each
#run's console output to MPC_runs/<run name>.log. A run file that still saves run_data.npz and events.csv gets those
#renamed to <run name>.npz and <run name>_events.csv after each run.
#Usage: python run_sweep.py             run the sweep
#       python run_sweep.py --rename    only rename run_data.npz / events.csv in every MPC_runs folder (older runs)

import re
import subprocess
import sys
import os
import time
from pathlib import Path


#---------------------------------- Sweep settings ----------------------------------------
RUN_FILE = "MPC_Aerial_Manipulator.py"     # the run file to sweep (its other settings are used as they are)
NAME_PREFIX = "FA_swing1"                 # run names are <prefix>_<scenario>_<seed>
SCENARIOS = ["line_vertical", "line_horizontal", "circle"]   # swing row test: compare with FA_sweep5
SEEDS = [7, 42, 1234]
#Extra run-file settings for every run of the sweep: name -> Python expression, written as NAME = expression
OVERRIDES = {
    "ESTIMATE_FRICTION": "True",
    "PUSH_FORCE": "3.0",
    "WIND_RANGE": "(0.5, 3.0)",           # the first FA sweep's wind: seeds 7 / 42 / 1234 get 0.69 / 1.44 / 0.98 m/s
    "UPDATE_DEADLINE": "None",            # timing doesn't mix into the tuning results
    "SWING_TOLERANCE": "1.0",             # N at the pad; FA_sweep5 had no swing row
}
SKIP_DONE = True                          # skip runs whose results are already in MPC_runs (to resume a sweep)


folder = Path(__file__).resolve().parent


def name_files(run_folder):
    #Renames a run's run_data.npz and events.csv to <run name>.npz and <run name>_events.csv (if they're there and the
    #new names aren't taken)
    for old, new in [("run_data.npz", f"{run_folder.name}.npz"), ("events.csv", f"{run_folder.name}_events.csv")]:
        if (run_folder / old).exists() and not (run_folder / new).exists():
            (run_folder / old).rename(run_folder / new)
            print(f"  {run_folder.name}: {old} -> {new}")


if "--rename" in sys.argv:
    for run_folder in sorted(p for p in (folder / "MPC_runs").iterdir() if p.is_dir()):
        name_files(run_folder)
    sys.exit()

source = (folder / RUN_FILE).read_text()


def with_setting(text, name, expression):
    #The run file's text with its first "NAME = ..." line replaced (comment after it dropped)
    new_text, count = re.subn(rf"^{name}\s*=.*$", f"{name} = {expression}", text, count=1, flags=re.MULTILINE)
    if count == 0:
        sys.exit(f"{RUN_FILE} has no '{name} = ...' line to set")
    return new_text


runs = [(scenario, seed) for scenario in SCENARIOS for seed in SEEDS]
finished = []
for number, (scenario, seed) in enumerate(runs, 1):
    name = f"{NAME_PREFIX}_{scenario}_{seed}"
    run_folder = folder / "MPC_runs" / name
    if run_folder.is_dir():
        name_files(run_folder)
    if SKIP_DONE and (run_folder / f"{name}.npz").exists():
        print(f"[{number}/{len(runs)}] {name}: already done, skipping")
        finished.append(run_folder)
        continue

    text = source
    for setting, expression in {"RUN_NAME": repr(name), "SCENARIO": repr(scenario), "SEED": str(seed), **OVERRIDES}.items():
        text = with_setting(text, setting, expression)
    temporary = folder / f"_sweep_{name}.py"
    temporary.write_text(text)

    log_path = folder / "MPC_runs" / f"{name}.log"
    log_path.parent.mkdir(exist_ok=True)
    print(f"[{number}/{len(runs)}] {name} ...", end=" ", flush=True)
    start = time.time()
    try:
        with open(log_path, "w") as log:
            #Agg: plots are saved, not shown, so a plot window can't stop the sweep
            result = subprocess.run([sys.executable, temporary.name], cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "MPLBACKEND": "Agg", "PYTHONUNBUFFERED": "1"})
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{'done' if result.returncode == 0 else f'FAILED (exit {result.returncode}, see {log_path.name})'} "
          f"in {(time.time() - start) / 60:.1f} min")
    if run_folder.is_dir():
        name_files(run_folder)
    if result.returncode == 0:
        finished.append(run_folder)

if finished:
    print()
    subprocess.run([sys.executable, "results_table.py", *map(str, finished)], cwd=folder)
