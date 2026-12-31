#!/usr/bin/env python3
"""Input scaling and dynamic scaling on SuiteSparse matrices, simulated in binary16 on a CPU.

    python run.py out.csv pores_2 meg1            # selected matrices from matrices.txt
    python run.py out.csv --set paper             # all nine matrices of the paper
    python run.py out.csv --set paper --figure4   # rerun of the setup behind Figure 4

Matrices are downloaded from sparse.tamu.edu into ./matrices. Needs gcc 12 or newer.
"""
import argparse, csv, ctypes, io, os, subprocess, tarfile, urllib.request, warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse
from scipy.linalg import solve_triangular as tri

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
RULES = ["DP", "GP", "ScaP", "PP", "ScPP", "RP", "CP"]
DS = {"off": 0, "Alg4": 1, "Alg5": 2}
THETAS = [.002, .01, .05, .1, .25, .5, .75, 1]
FP16_MAX = 65504.0


def library(name):
    so, src = HERE / "build" / f"{name}.so", HERE / f"{name}.c"
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        so.parent.mkdir(exist_ok=True)
        subprocess.run(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC",
                        str(src), "-o", str(so), "-lm"], check=True)
    return ctypes.CDLL(str(so))


def ptr(x):
    return x.ctypes.data_as(ctypes.c_void_p)


def matrix_sets():
    sets = {}
    for line in (HERE / "matrices.txt").read_text().split("\n"):
        if line.startswith("#"):
            current = sets.setdefault(line[1:].strip(), [])
        elif line:
            current.append(line)
    return sets


def load(path):
    name = path.split("/")[1]
    f = HERE / "matrices" / f"{name}.mtx"
    if not f.exists():
        f.parent.mkdir(exist_ok=True)
        request = urllib.request.Request(f"https://sparse.tamu.edu/MM/{path}.tar.gz",
                                         headers={"User-Agent": "sparse-scaling-experiment"})
        with urllib.request.urlopen(request) as r:
            with tarfile.open(fileobj=io.BytesIO(r.read())) as t:
                f.write_bytes(t.extractfile(f"{name}/{name}.mtx").read())
    return scipy.sparse.csc_matrix(scipy.io.mmread(f)).astype(float).toarray()


def input_scaling(A, kind):
    """Row and column factors. A number theta gives largest entry theta * 65504."""
    one = np.ones(len(A))
    if kind == "as given":
        return one, one
    inverse = lambda m: 1 / np.where(m > 0, m, 1.0)
    top = 100.0 if kind == "equilibrated x100" else float(kind.split("=")[1]) * FP16_MAX
    r = inverse(np.abs(A).max(1))
    return r * top, inverse(np.abs(A * r[:, None]).max(0))


def factor(B, rule, ds, w):
    n = len(B)
    F = np.asfortranarray(B.astype(np.float16))
    p, q = np.zeros(n, np.int32), np.zeros(n, np.int32)
    divisors, events = np.zeros(n), np.zeros(2, np.int32)
    d = ctypes.c_double
    alg4 = library("lu16").lu16(n, ptr(F), w, RULES.index(rule), d(1.01), 6, ds, d(.25),
                                ptr(p), ptr(q), ptr(divisors), ptr(events))
    return F, p, q, divisors, alg4, int(events[1])


def solve(A, F, p, q, divisors, r, c, scale_rhs):
    """x = ones; first solve in FP16, then at most 50 corrections with FP64 residuals."""
    n = len(A)
    b, norm, LU = A.sum(1), np.abs(A).sum(1).max(), F.astype(float)
    sigma = 2.0 ** -np.ceil(np.log2(np.abs(r * b).max() / .25)) if scale_rhs and b.any() else 1.0

    def back(z):
        x = np.empty(n)
        x[q] = z / divisors
        return c * x

    z = (r * b * sigma)[p].astype(np.float16)
    library("solve16").solve16(n, ptr(np.ascontiguousarray(F)), ptr(z))
    if not np.isfinite(z).all():
        return np.nan, np.nan
    x = back(z.astype(float) / sigma)
    for _ in range(50):
        residual = b - A @ x
        e = np.abs(residual).max() / (norm * np.abs(x).max())
        if not np.isfinite(e) or e < 1e-16:
            break
        y = tri(LU, (r * residual)[p], lower=True, unit_diagonal=True, check_finite=False)
        x = x + back(tri(LU, y, check_finite=False))
    e = np.abs(b - A @ x).max() / (norm * np.abs(x).max())
    return (e, np.abs(x - 1).max()) if np.isfinite(e) else (np.nan, np.nan)


def job(task):
    name, path, kind, figure4 = task
    A = load(path)
    n = len(A)
    r, c = input_scaling(A, kind)
    rows = []
    with np.errstate(all="ignore"):
        for ds in (["off"] if figure4 else DS):
            for rule in RULES:
                F, p, q, divisors, k4, k5 = factor(A * r[:, None] * c, rule, DS[ds], n if figure4 else 64)
                diagonal = np.diag(F)
                state = "overflow" if not np.isfinite(F).all() else "ok" if diagonal.all() else "zero pivot"
                e = solve(A, F, p, q, divisors, r, c, not figure4) if state == "ok" else (np.nan, np.nan)
                rows.append([name, path.split("/")[1], n, kind, ds, rule, k4, k5, state, "%.2e" % e[0], "%.2e" % e[1]])
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("output")
    a.add_argument("names", nargs="*")
    a.add_argument("--set", choices=["paper", "further"])
    a.add_argument("--figure4", action="store_true")
    a.add_argument("--jobs", type=int, default=os.cpu_count())
    a = a.parse_args()
    chosen = [(s, m) for s, v in matrix_sets().items() for m in v if s == a.set or m.split("/")[1] in a.names]
    kinds = ["as given", "equilibrated x100"] if a.figure4 else ["as given"] + [f"theta={t:g}" for t in THETAS]
    for _, m in chosen:
        load(m)
    library("lu16"), library("solve16")
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    with Pool(a.jobs) as pool, open(a.output, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow("set matrix n input ds rule alg4_rescales alg5_rescales lu backward_error forward_error".split())
        for rows in pool.imap_unordered(job, [(s, m, k, a.figure4) for s, m in chosen for k in kinds], chunksize=1):
            out.writerows(rows)
            f.flush()
