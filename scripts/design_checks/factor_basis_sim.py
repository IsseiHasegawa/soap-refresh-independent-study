#!/usr/bin/env python3
"""Factor-level design checks for the 1x64 regression task (NumPy only, no optimizer).

Purpose (docs/experiment_plan.md, Phase 1 preparation): check, before any SOAP run, whether the
manipulations planned for H3 (rotating curvature) and H4(b) (label noise) can move the quantity they
are meant to move: the eigenbasis of SOAP's Kronecker factor.

What is simulated: only the factor rule of SOAP, R <- beta * R + (1 - beta) * g^T g
(Vyas et al., 2025, Algorithm 3, lines 13-14), driven by minibatch gradients of the regression task at a
FROZEN residual e = w - w*. No parameter update is made, so nothing here is a SOAP result.
Two ways of computing the basis at each refresh (every 10 steps) are reported:
  eigh : exact eigendecomposition of the factor;
  pqr  : one power-iteration step followed by QR, started from the previous basis
         (Vyas et al., 2025, Algorithm 4). Details of the official code (e.g. re-sorting) are not modelled.

Task (docs/experiment_plan.md 3.1): x ~ N(0, H), H = U diag(lam) U^T, y = w*^T x + xi, xi ~ N(0, sigma^2),
batch 32, d = 64. S1: eigenvalues {1, 0.1, 0.01, 0.001} x 16. S2: 64 log-spaced eigenvalues from 1 to 0.001.
The residual is scaled so that e^T H e = 1; the label noise is set through rho = sigma^2 / (e^T H e).

Parts:
  moment     Monte Carlo check of E[g g^T] = ((e^T H e + sigma^2)/b) H + (1 + 1/b) H e e^T H at d = 64.
  baseline   metrics of random orthogonal bases (reference level for "no information").
  stationary static H: how good the factor's eigenbasis is and how much it moves per refresh,
             as a function of rho (label noise) and of the factor memory beta.
  rotation   H rotates as H_t = R_t H R_t^T, R_t = exp(t * omega * Omega): a basis frozen at t = 0
             versus a basis refreshed every 10 steps.
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Pool

import numpy as np

D = 64
BATCH = 32
REFRESH = 10
BANDS = [np.arange(16 * k, 16 * (k + 1)) for k in range(4)]  # eigen-index bands, descending eigenvalue
SPEC_ID = {"S1": 1, "S2": 2}
SHAPE_ID = {"param_iso": 1, "loss_iso": 2}


def spectrum(name):
    if name == "S1":
        return np.repeat([1.0, 0.1, 0.01, 0.001], 16)
    if name == "S2":
        return np.logspace(0.0, -3.0, D)
    raise ValueError(name)


def random_orthogonal(rng, d=D):
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    return q * np.sign(np.diag(r))


def random_skew(rng, d=D):
    """Random skew-symmetric matrix scaled so that its fastest rotation plane turns 1 rad per unit time."""
    a = rng.standard_normal((d, d))
    a = a - a.T
    w = np.linalg.eigvalsh(1j * a)
    return a / np.max(np.abs(w))


def make_problem(seed, spec, shape):
    """Problem instance depends only on (seed, spectrum, residual shape), so settings are paired."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, SPEC_ID[spec], SHAPE_ID[shape], 0]))
    lam = spectrum(spec)
    U = random_orthogonal(rng)
    z = rng.standard_normal(D)
    c = z if shape == "param_iso" else z / np.sqrt(lam)  # coordinates of e in the eigenbasis of H
    c = c / np.sqrt(np.sum(lam * c * c))  # e^T H e = 1
    e = U @ c
    omega_mat = random_skew(rng)
    return lam, U, e, omega_mat


def sample_stream(seed, spec, shape):
    return np.random.default_rng(np.random.SeedSequence([seed, SPEC_ID[spec], SHAPE_ID[shape], 1]))


# ---------- metrics ----------
def best_match_overlap(qa, qb):
    """Mean over the vectors of qa of the largest squared overlap with a vector of qb (1 = same basis)."""
    o = (qa.T @ qb) ** 2
    return float(np.mean(np.max(o, axis=1)))


def band_purity(c):
    """c = E^T Q. Mean over basis vectors of the largest share of the vector lying in one eigenvalue band."""
    c2 = c ** 2
    per_band = np.stack([c2[idx].sum(axis=0) for idx in BANDS])
    return float(np.mean(per_band.max(axis=0)))


def eigvec_alignment(c):
    """Mean over the eigenvectors of H of the largest squared overlap with a basis vector."""
    return float(np.mean(np.max(c ** 2, axis=1)))


def log10_jacobi_kappa(c, lam):
    """log10 condition number of H after the best diagonal (Jacobi) scaling in the basis Q; 0 = ideal."""
    a = (c.T * lam) @ c
    dinv = 1.0 / np.sqrt(np.diag(a))
    w = np.linalg.eigvalsh(a * dinv[:, None] * dinv[None, :])
    return float(np.log10(w[-1] / w[0]))


def v_mismatch_decades(q_old, q_new, m):
    """Mean |log10| ratio between the second moments kept from the old basis and those of the new basis.

    SOAP keeps the Adam second moment V entry by entry when the basis is refreshed (Algorithm 3). With
    E[g g^T] = m, the stationary value of V_i is q_i^T m q_i; this measures how wrong the kept values are.
    """
    v_old = np.einsum("ij,ij->j", q_old, m @ q_old)
    v_new = np.einsum("ij,ij->j", q_new, m @ q_new)
    return float(np.mean(np.abs(np.log10(v_old / v_new))))


def expected_moment(lam, U, e, rho, b=BATCH):
    h = (U * lam) @ U.T
    he = h @ e
    ehe = float(e @ he)
    return ((ehe + rho * ehe) / b) * h + (1.0 + 1.0 / b) * np.outer(he, he), h, he


def eigh_desc(f):
    w, q = np.linalg.eigh(f)
    return q[:, ::-1]


def basis_metrics(q, e_basis, lam):
    c = e_basis.T @ q
    return band_purity(c), eigvec_alignment(c), log10_jacobi_kappa(c, lam)


# ---------- parts ----------
def run_moment(cfg):
    spec, rho, seed, n_batches = cfg["spec"], cfg["rho"], cfg["seed"], cfg["n_batches"]
    lam, U, e, _ = make_problem(seed, spec, "param_iso")
    m, h, he = expected_moment(lam, U, e, rho)
    rng = sample_stream(seed, spec, "param_iso")
    sig = np.sqrt(rho * float(e @ he))
    acc = np.zeros((D, D))
    chunk = 1000
    for _ in range(n_batches // chunk):
        x = (rng.standard_normal((chunk, BATCH, D)) * np.sqrt(lam)) @ U.T
        r = x @ e - sig * rng.standard_normal((chunk, BATCH))
        g = np.einsum("nb,nbd->nd", r, x) / BATCH
        acc += g.T @ g
    est = acc / n_batches
    fro = np.linalg.norm(m)
    rel_err = float(np.linalg.norm(est - m) / fro)
    expected_mc = float(np.sqrt((np.trace(m) ** 2 + fro ** 2) / n_batches) / fro)
    wrong = m - (1.0 / BATCH) * np.outer(he, he)  # formula without the 1/b part of the second term
    rel_err_wrong = float(np.linalg.norm(est - wrong) / fro)
    return dict(cfg, part="moment", rel_err=rel_err, expected_mc_err=expected_mc,
                ratio=rel_err / expected_mc, rel_err_without_1_over_b=rel_err_wrong)


def run_baseline(cfg):
    spec, n = cfg["spec"], cfg["n"]
    rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], SPEC_ID[spec], 99]))
    lam = spectrum(spec)
    ov, pu, al, ka = [], [], [], []
    for _ in range(n):
        qa, qb = random_orthogonal(rng), random_orthogonal(rng)
        ov.append(best_match_overlap(qa, qb))
        p, a, k = basis_metrics(qa, np.eye(D), lam)
        pu.append(p), al.append(a), ka.append(k)
    return dict(cfg, part="baseline", overlap=float(np.mean(ov)), purity=float(np.mean(pu)),
                alignment=float(np.mean(al)), log10_kappa=float(np.mean(ka)))


def run_stationary(cfg):
    spec, shape, rho, beta, seed = cfg["spec"], cfg["shape"], cfg["rho"], cfg["beta"], cfg["seed"]
    n_refresh = cfg["n_refresh"]
    lam, U, e, _ = make_problem(seed, spec, shape)
    m, h, he = expected_moment(lam, U, e, rho)
    he_dir = he / np.linalg.norm(he)
    sig = np.sqrt(rho * float(e @ he))
    rng = sample_stream(seed, spec, shape)
    sqrt_lam = np.sqrt(lam)
    n_burn = int(np.ceil(10.0 / (1.0 - beta)))
    f = np.zeros((D, D))

    def step():
        x = (rng.standard_normal((BATCH, D)) * sqrt_lam) @ U.T
        g = ((x @ e - sig * rng.standard_normal(BATCH)) @ x) / BATCH
        return beta * f + (1.0 - beta) * np.outer(g, g)

    for _ in range(n_burn):
        f = step()
    q_e = eigh_desc(f)
    q_p = q_e.copy()
    acc = {k: 0.0 for k in ("overlap_eigh", "overlap_pqr", "purity_eigh", "purity_pqr", "align_eigh",
                            "align_pqr", "log10_kappa_eigh", "log10_kappa_pqr", "vmis_eigh", "vmis_pqr",
                            "spike_eigh")}
    for _ in range(n_refresh):
        for _ in range(REFRESH):
            f = step()
        q_e_new = eigh_desc(f)
        q_p_new, _ = np.linalg.qr(f @ q_p)
        acc["overlap_eigh"] += best_match_overlap(q_e, q_e_new)
        acc["overlap_pqr"] += best_match_overlap(q_p, q_p_new)
        acc["vmis_eigh"] += v_mismatch_decades(q_e, q_e_new, m)
        acc["vmis_pqr"] += v_mismatch_decades(q_p, q_p_new, m)
        p, a, k = basis_metrics(q_e_new, U, lam)
        acc["purity_eigh"] += p
        acc["align_eigh"] += a
        acc["log10_kappa_eigh"] += k
        p, a, k = basis_metrics(q_p_new, U, lam)
        acc["purity_pqr"] += p
        acc["align_pqr"] += a
        acc["log10_kappa_pqr"] += k
        acc["spike_eigh"] += float((q_e_new[:, 0] @ he_dir) ** 2)
        q_e, q_p = q_e_new, q_p_new
    out = {k: v / n_refresh for k, v in acc.items()}
    p, a, k = basis_metrics(eigh_desc(m), U, lam)  # basis of the expected factor (no sampling noise)
    out.update(purity_expected=p, align_expected=a, log10_kappa_expected=k,
               spike_to_bulk=float(np.linalg.norm(he) ** 2 * (1 + 1 / BATCH) / ((1 + rho) * float(e @ he) / BATCH)))
    return dict(cfg, part="stationary", n_burn=n_burn, **out)


def run_rotation(cfg):
    spec, shape, rho, beta, omega, seed = (cfg["spec"], cfg["shape"], cfg["rho"], cfg["beta"],
                                           cfg["omega"], cfg["seed"])
    n_steps, every = cfg["n_steps"], cfg["record_every"]
    lam, U, e, omega_mat = make_problem(seed, spec, shape)
    he0 = ((U * lam) @ U.T) @ e
    sig = np.sqrt(rho * float(e @ he0))
    rng = sample_stream(seed, spec, shape)
    sqrt_lam = np.sqrt(lam)
    w, v = np.linalg.eigh(1j * omega_mat)  # omega_mat = -1j * v diag(w) v^H
    n_burn = int(np.ceil(10.0 / (1.0 - beta)))
    f = np.zeros((D, D))

    def step(e_basis):
        x = (rng.standard_normal((BATCH, D)) * sqrt_lam) @ e_basis.T
        g = ((x @ e - sig * rng.standard_normal(BATCH)) @ x) / BATCH
        return beta * f + (1.0 - beta) * np.outer(g, g)

    for _ in range(n_burn):
        f = step(U)
    q_frozen = eigh_desc(f)
    q_e, q_p = q_frozen.copy(), q_frozen.copy()
    series = []
    for t in range(1, n_steps + 1):
        rot = ((v * np.exp(-1j * omega * t * w)) @ v.conj().T).real
        e_basis = rot @ U  # eigenvectors of H_t = R_t H R_t^T
        f = step(e_basis)
        if t % REFRESH == 0:
            q_e = eigh_desc(f)
            q_p, _ = np.linalg.qr(f @ q_p)
        if t % every == 0:
            rec = {"t": t}
            for name, q in (("frozen", q_frozen), ("eigh", q_e), ("pqr", q_p)):
                p, a, k = basis_metrics(q, e_basis, lam)
                rec["purity_" + name] = p
                rec["log10_kappa_" + name] = k
            series.append(rec)
    return dict(cfg, part="rotation", n_burn=n_burn, series=series)


RUNNERS = {"moment": run_moment, "baseline": run_baseline, "stationary": run_stationary,
           "rotation": run_rotation}


def run_one(cfg):
    t0 = time.time()
    try:
        out = RUNNERS[cfg["part"]](cfg)
        out["status"] = "ok"
    except Exception as exc:  # failed runs are kept in the record (rule 7)
        out = dict(cfg, status="failed", error=repr(exc))
    out["wall_seconds"] = round(time.time() - t0, 3)
    return out


def build_configs(args):
    seeds = list(range(args.seed_start, args.seed_start + args.n_seeds))
    cfgs = []
    for spec in ("S1", "S2"):
        for rho in (0.0, 1.0, 100.0):
            cfgs.append(dict(part="moment", spec=spec, rho=rho, seed=seeds[0], n_batches=args.moment_batches))
        cfgs.append(dict(part="baseline", spec=spec, seed=seeds[0], n=200))
    for spec in ("S1", "S2"):
        for shape in ("param_iso", "loss_iso"):
            for rho in args.rhos:
                for beta in args.betas:
                    for seed in seeds:
                        cfgs.append(dict(part="stationary", spec=spec, shape=shape, rho=rho, beta=beta,
                                         seed=seed, n_refresh=args.n_refresh))
            for rho in args.rot_rhos:
                for omega in args.omegas:
                    for seed in seeds:
                        cfgs.append(dict(part="rotation", spec=spec, shape=shape, rho=rho, beta=0.95,
                                         omega=omega, seed=seed, n_steps=args.rot_steps, record_every=100))
    return cfgs


def git_info(repo):
    def run(*cmd):
        try:
            return subprocess.run(cmd, cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
        except Exception as exc:
            return "unavailable: " + repr(exc)
    return {"commit": run("git", "rev-parse", "HEAD"), "dirty": run("git", "status", "--porcelain") != ""}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-start", type=int, default=100)  # pilot seeds are 100-199 (experiment plan 1)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0])
    ap.add_argument("--betas", type=float, nargs="+", default=[0.95, 0.99, 0.999])
    ap.add_argument("--n-refresh", type=int, default=100)
    ap.add_argument("--rot-rhos", type=float, nargs="+", default=[0.01, 1.0])
    ap.add_argument("--omegas", type=float, nargs="+", default=[0.0, 1e-4, 1e-3, 1e-2])
    ap.add_argument("--rot-steps", type=int, default=2400)
    ap.add_argument("--moment-batches", type=int, default=100000)
    ap.add_argument("--processes", type=int, default=os.cpu_count())
    ap.add_argument("--time-budget", type=float, default=None,
                    help="stop after this many seconds; run the same command again to resume")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cfgs = build_configs(args)
    cfg_hash = hashlib.sha256(json.dumps(cfgs, sort_keys=True).encode()).hexdigest()
    env_path = os.path.join(args.out, "env.json")
    res_path = os.path.join(args.out, "results.jsonl")
    env = {"config_hash": cfg_hash, "n_configs": len(cfgs), "sessions": []}
    n_done = 0
    if os.path.exists(env_path) and os.path.exists(res_path):
        with open(env_path) as fh:
            env = json.load(fh)
        if env["config_hash"] != cfg_hash:
            sys.exit("the configuration differs from the one already in --out; use a new --out")
        with open(res_path) as fh:
            n_done = sum(1 for line in fh if line.endswith("\n"))
    session = {"python": sys.version, "numpy": np.__version__, "platform": platform.platform(),
               "machine": platform.machine(), "cpu_count": os.cpu_count(), "processes": args.processes,
               "git": git_info(repo), "argv": sys.argv, "args": vars(args),
               "started_utc": datetime.now(timezone.utc).isoformat(), "n_done_before": n_done}
    t0 = time.time()
    n_new = 0
    if n_done < len(cfgs):
        with open(res_path, "a") as fh, Pool(args.processes) as pool:
            for out in pool.imap(run_one, cfgs[n_done:], chunksize=1):
                fh.write(json.dumps(out) + "\n")
                fh.flush()
                n_new += 1
                if args.time_budget is not None and time.time() - t0 > args.time_budget:
                    pool.terminate()
                    break
    session.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=round(time.time() - t0, 1),
                   n_done_after=n_done + n_new)
    env["sessions"].append(session)
    with open(env_path, "w") as fh:
        json.dump(env, fh, indent=2)
    print(f"{n_done + n_new}/{len(cfgs)} configs done ({n_new} in this session, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
