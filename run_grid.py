#!/usr/bin/env python3
"""
run_grid.py — run able_global_surrogate.py across a grid and collect results.
"""

import argparse, csv, re, sys, time
from pathlib import Path
from subprocess import Popen, PIPE
from datetime import datetime

PAT = {
    "test_n": re.compile(r"Evaluating on Held-out Test \(N=(\d+)\)", re.I),
    "class_fid": re.compile(r"Test class fidelity\s*:\s*([0-9.]+)"),
    "js_fid": re.compile(r"Test JS fidelity\s*:\s*([0-9.]+)"),
    "mse_fid": re.compile(r"Test MSE fidelity \(norm\)\s*:\s*([0-9.]+)"),
    "brier_fid": re.compile(r"Test Brier fidelity \(norm\)\s*:\s*([0-9.]+)"),
    "confw_fid": re.compile(r"Test Conf-weighted fidelity\s*:\s*([0-9.]+)"),
    "maxcorr": re.compile(r"Test Max-prob correlation\s*:\s*([0-9.]+)"),
    "sur_acc": re.compile(r"Surrogate acc vs true\s*:\s*([0-9.]+)"),
    "bb_acc": re.compile(r"Black-box acc vs true\s*:\s*([0-9.]+)"),
    "path_agree": re.compile(r"Path agreement \(boundary\)\s*:\s*([0-9.]+)"),
    "bound_err": re.compile(r"Boundary location error\s*:\s*([0-9.]+)"),
}
SUCCESS_MARK = "🎯 SUMMARY"

def parse_args():
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--python-exe", default=sys.executable)
    p.add_argument("--script", default=str((here / "able_global_surrogate.py").resolve()))
    p.add_argument("--models", nargs="+", default=["TabNet", "TabTransformer"])
    p.add_argument("--datasets", nargs="+", default=["adult", "credit", "breast_cancer", "mushroom"])
    p.add_argument("--attacks", nargs="+", default=["PGD", "FGSM", "HOPSKIPJUMP"])
    p.add_argument("--surrogate", default="MLPProbability")
    p.add_argument("--sample-points", type=int, default=150)
    p.add_argument("--pairs-per-point", type=int, default=12)
    p.add_argument("--sampling", default="diverse")
    p.add_argument("--root-out", default=str(here / "runs"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--extra-args", nargs=argparse.REMAINDER, default=[])
    return p.parse_args()

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def already_success(log_path: Path) -> bool:
    if not log_path.exists(): return False
    t = log_path.read_text(encoding="utf-8", errors="ignore")
    return SUCCESS_MARK in t

def tee_process(cmd, log_path: Path) -> int:
    ensure_dir(log_path.parent)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# CMD: {' '.join(cmd)}\n# START: {datetime.now().isoformat()}\n\n")
        proc = Popen(cmd, stdout=PIPE, stderr=PIPE, text=True, bufsize=1)
        while True:
            out = proc.stdout.readline() if proc.stdout else ""
            err = proc.stderr.readline() if proc.stderr else ""
            if out: sys.stdout.write(out); log.write(out)
            if err: sys.stderr.write(err); log.write(err)
            if not out and not err and proc.poll() is not None: break
        rc = proc.wait()
        log.write(f"\n# END: {datetime.now().isoformat()}\n# RETCODE: {rc}\n")
        return rc

def scrape(log_path: Path) -> dict:
    if not log_path.exists(): return {}
    t = log_path.read_text(encoding="utf-8", errors="ignore")
    def g(k): 
        m = PAT[k].search(t)
        return m.group(1) if m else ""
    return {
        "test_n": g("test_n"),
        "class_fidelity": g("class_fid"),
        "js_fidelity": g("js_fid"),
        "mse_fidelity": g("mse_fid"),
        "brier_fidelity": g("brier_fid"),
        "conf_weighted_fidelity": g("confw_fid"),
        "maxprob_corr": g("maxcorr"),
        "surrogate_acc": g("sur_acc"),
        "blackbox_acc": g("bb_acc"),
        "path_agreement": g("path_agree"),
        "boundary_loc_error": g("bound_err"),
    }

def main():
    args = parse_args()
    script = Path(args.script).resolve()
    root_out = Path(args.root_out).resolve()
    if not script.exists():
        print(f"ERROR: not found: {script}", file=sys.stderr); sys.exit(2)

    rows = []
    total = len(args.models) * len(args.datasets) * len(args.attacks)
    idx = 0

    for m in args.models:
        for d in args.datasets:
            for a in args.attacks:
                idx += 1
                out_dir = root_out / m / d / a
                ensure_dir(out_dir)
                save_model = out_dir / "surrogate.pkl"
                log_file = out_dir / "log.txt"

                cmd = [
                    args.python_exe, str(script),
                    "--model", m, "--dataset", d, "--attack", a,
                    "--surrogate", args.surrogate,
                    "--sample-points", str(args.sample_points),
                    "--pairs-per-point", str(args.pairs_per_point),
                    "--sampling", args.sampling,
                    "--save-model", str(save_model),
                ]
                if args.extra_args:
                    cmd += args.extra_args

                print(f"\n=== [{idx}/{total}] {m}/{d}/{a} ===")
                print("CMD:", " ".join(cmd))
                print("LOG:", log_file)

                if args.resume and already_success(log_file):
                    print("Skip (resume).")
                    rc = 0
                elif args.dry_run:
                    print("Dry-run only.")
                    rc = 0
                else:
                    t0 = time.time()
                    rc = tee_process(cmd, log_file)
                    print(f"Return code: {rc} (elapsed {(time.time()-t0)/60:.1f} min)")

                metrics = scrape(log_file)
                row = {
                    "model": m, "dataset": d, "attack": a, "surrogate": args.surrogate,
                    "sample_points": args.sample_points, "pairs_per_point": args.pairs_per_point,
                    "sampling": args.sampling, "save_model": str(save_model),
                    "log_path": str(log_file), "retcode": rc, "status": "ok" if rc==0 else "error"
                }
                row.update(metrics)
                rows.append(row)

    ensure_dir(root_out)
    out_csv = root_out / "summary.csv"
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f"\nWrote summary → {out_csv} ({len(rows)} rows)")

if __name__ == "__main__":
    main()
