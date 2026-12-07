"""Run the paper's lightweight reproduction from the bundled research intermediates."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-data",type=Path,help="Use the locally rebuilt team table to redraw Figure 3.1.")
    parser.add_argument("--historical-dir", type=Path, help="Read all historical exhibits and checks from a raw rebuild.")
    args=parser.parse_args()
    if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Run with normal Python assertions enabled.")
    env={**os.environ, "PYTHONDONTWRITEBYTECODE":"1",
         "MPLCONFIGDIR":str(ROOT/"build"/"matplotlib"), "MPLBACKEND":"Agg",
         "OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "VECLIB_MAXIMUM_THREADS":"1"}
    modules = [
        ["tests.verify_files"],
        ["analyses.historical.verify"],
        ["analyses.model.verify"],
        ["analyses.model.illustration"],
        ["analyses.model.validate","--check-sides","2","--check-rosters","1"],
        ["analyses.lineups.reproduce"],
        ["analyses.exhibits"],
        ["unittest","discover","-s","tests","-v"]
    ]
    if args.historical_dir:
        history = args.historical_dir.resolve()
        modules[1].extend(["--results",str(history)])
        modules[-2].extend(["--historical-dir",str(history)])
        if args.team_data is None:
            args.team_data = history/"f3_benchmarks.csv"
    if args.team_data:
        modules[-2].extend(["--team-data",str(args.team_data.resolve())])
    for command in modules:
        print("+ python -m"," ".join(command),flush=True)
        subprocess.run([sys.executable,"-m",*command],cwd=ROOT,env=env,check=True)
    print("Checks passed. Open results/exhibits/ for the figures and tables.")

if __name__=="__main__":
    main()
