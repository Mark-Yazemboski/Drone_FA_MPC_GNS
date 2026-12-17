#Collects sweep results into one zip to send: every MPC_runs/<prefix>_*/ run's <run name>.npz and <run name>_events.csv,
#copied into one folder and zipped.
#Usage: python collect_runs.py                      the prefixes below
#       python collect_runs.py FA_fric FA_fric_yaw    just these prefixes

import re
import shutil
import sys
from pathlib import Path

PREFIXES = ["FA_il3_05"]     # this sweep's variants
SCENARIOS = ["push", "line_vertical", "line_horizontal", "circle", "drawn"]
OUTPUT_NAME = "sweep_results"                                                     # -> sweep_results/ and sweep_results.zip

folder = Path(__file__).resolve().parent
prefixes = sys.argv[1:] or PREFIXES
output = folder / OUTPUT_NAME
shutil.rmtree(output, ignore_errors=True)
output.mkdir()

count = 0
for prefix in prefixes:
    #<prefix>_<scenario>_<seed> exactly (so FA_fric doesn't also pick up FA_fric_push_...)
    pattern = re.compile(rf"{re.escape(prefix)}_({'|'.join(SCENARIOS)})_\d+")
    runs = sorted(run for run in (folder / "MPC_runs").glob(f"{prefix}_*") if run.is_dir() and pattern.fullmatch(run.name))
    for run in runs:
        files = [run / f"{run.name}.npz", run / f"{run.name}_events.csv"]
        if not files[0].exists():
            print(f"  {run.name}: no {files[0].name}, skipped")
            continue
        for file in files:
            if file.exists():
                shutil.copy2(file, output / file.name)
        count += 1
    print(f"{prefix}: {len(runs)} runs")

archive = shutil.make_archive(str(output), "zip", root_dir=output)
print(f"{count} runs -> {archive}")
