"""Download one completed QB4 run and its Slurm log to your laptop.

    python3 download_results.py YOUR_LONI_USERNAME JOBID

Requires the OpenSSH scp command (available on macOS/Linux and recent Windows).
Uses only the Python standard library; PyTorch is not needed.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("username", help="your LONI username")
    parser.add_argument("jobid", help="numeric job ID printed by sbatch")
    parser.add_argument("--host", default="qbd.loni.org", help="QB4 host or SSH config alias")
    parser.add_argument("--remote-dir", help="project directory on QB4 (default: /work/USERNAME/baseline-training)")
    parser.add_argument("--out", help="new local folder (default: downloaded-results/JOBID)")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.username):
        parser.error("use your LONI username, without @hostname")
    if not re.fullmatch(r"[0-9]+", args.jobid):
        parser.error("JOBID must be the numeric job ID printed by sbatch")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.host):
        parser.error("--host must be a hostname or SSH config alias")
    remote = (args.remote_dir or f"/work/{args.username}/baseline-training").rstrip("/")
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", remote):
        parser.error("--remote-dir must be an absolute path without spaces or shell characters")
    if shutil.which("scp") is None:
        parser.error("scp was not found. Install/enable the OpenSSH client first.")
    out = Path(args.out or f"downloaded-results/{args.jobid}").expanduser().resolve()
    if out.exists():
        parser.error(f"destination already exists: {out}\nUse --out with a new folder to avoid overwriting files.")
    run = out / "runs" / args.jobid
    (out / "runs").mkdir(parents=True)
    source = f"{args.username}@{args.host}:{remote}"
    print(f"Downloading job {args.jobid} to {out}", flush=True)
    try:
        subprocess.run(["scp", "-r", f"{source}/runs/{args.jobid}", str(out / "runs")], check=True)
        subprocess.run(["scp", f"{source}/slurm-{args.jobid}.out", str(out)], check=True)
    except subprocess.CalledProcessError:
        print(f"Download failed; partial files may remain in {out}.\n"
              "Check your username, job ID, connection and remote directory.\n"
              "Retry with --out pointing to a new folder.", file=sys.stderr)
        return 1
    required = ["config.json", "log.csv", "checkpoint.pt", "result.json", "samples.txt", "measure-cuda.json"]
    missing = [name for name in required if not (run / name).is_file() or (run / name).stat().st_size == 0]
    if missing:
        print("Incomplete run: missing or empty " + ", ".join(missing) +
              ".\nCheck the Slurm log: the job may still be running or may have failed.", file=sys.stderr)
        return 1
    print(f"Downloaded all six run files and slurm-{args.jobid}.out.\n"
          f"Results: {run}\n"
          "For Phase 1, keep the full baseline run for classroom discussion.\n"
          "Keep the matching source files and include baseline results in your final submission.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
