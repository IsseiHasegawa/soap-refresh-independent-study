"""The 1x64 linear-regression task and the branching trainer (docs/experiment_plan.md, section 3).

Task: x ~ N(0, H_t), y = w*^T x + xi, xi ~ N(0, sigma^2), loss 0.5 * mean((w x - y)^2), W in R^{1x64}, w_0 = 0.
H = U diag(lam) U^T with a random orthogonal U per seed. S1: lam = {1, 0.1, 0.01, 0.001} x 16.
S2: 64 log-spaced values from 1 to 0.001. w* is scaled so that the initial excess loss is 1.
Optional rotation (H3): for calls after rot_start, H_t = R_t H R_t^T with R_t = exp((t - rot_start) * omega * Omega),
Omega a random skew-symmetric matrix with spectral norm 1 (its fastest plane turns omega rad per call).

Time is counted in optimizer calls (1-based). The official SOAP makes no parameter update on its first call,
so after call c the optimizer has made c - 1 updates. A checkpoint "at tau updates" is taken after call tau + 1,
which is right after the basis refresh at update tau when tau is a multiple of the refresh period.
"""
import hashlib
import io
import math

import torch

from .optim import BranchSOAP

D = 64
BANDS = [list(range(16 * k, 16 * (k + 1))) for k in range(4)]


def spectrum(name, d=D):
    if name == "S1":
        return torch.tensor([1.0, 0.1, 0.01, 0.001], dtype=torch.float64).repeat_interleave(d // 4)
    if name == "S2":
        return torch.logspace(0.0, -3.0, d, dtype=torch.float64)
    raise ValueError(name)


class RegressionTask:
    def __init__(self, spectrum_name, seed, sigma=0.01, batch=32, omega=0.0, rot_start=0):
        self.spectrum_name, self.seed, self.sigma, self.batch = spectrum_name, seed, sigma, batch
        self.omega, self.rot_start = omega, rot_start
        g = torch.Generator().manual_seed(1000 * seed + 1)  # task stream: U, w*, Omega
        self.lam = spectrum(spectrum_name)
        self.sqrt_lam = self.lam.sqrt()
        q, r = torch.linalg.qr(torch.randn(D, D, generator=g, dtype=torch.float64))
        self.U = q * torch.sign(torch.diagonal(r))
        w = torch.randn(D, generator=g, dtype=torch.float64)
        c = self.U.T @ w
        self.w_star = w * math.sqrt(2.0 / float((self.lam * c * c).sum()))  # 0.5 w*^T H w* = 1
        a = torch.randn(D, D, generator=g, dtype=torch.float64)
        skew = a - a.T
        self.skew = skew / torch.linalg.matrix_norm(skew, ord=2)
        # skew = -1j * V diag(theta) V^H, so exp(t * skew) = Re(V diag(exp(-1j * t * theta)) V^H)
        self._theta, self._v = torch.linalg.eigh(1j * self.skew.to(torch.complex128))

    def eigvecs(self, call):
        """Eigenvectors (columns, descending eigenvalue) of the input covariance used by this call."""
        if self.omega == 0.0 or call <= self.rot_start:
            return self.U
        angle = (call - self.rot_start) * self.omega
        rot = ((self._v * torch.exp(-1j * angle * self._theta)) @ self._v.conj().T).real
        return rot @ self.U

    def sample(self, gen, call):
        z = torch.randn(self.batch, D, generator=gen)
        xi = torch.randn(self.batch, generator=gen)
        x = (z.double() * self.sqrt_lam) @ self.eigvecs(call).T
        y = x @ self.w_star + self.sigma * xi.double()
        return x.float(), y.float()

    def excess_loss(self, w, call, original=False):
        """Population excess loss 0.5 e^T H e in float64, under H at this call (or the unrotated H)."""
        e = w.detach().double().flatten() - self.w_star
        c = (self.U if original else self.eigvecs(call)).T @ e
        return 0.5 * float((self.lam * c * c).sum())


# ---------- basis diagnostics (same definitions as scripts/design_checks/factor_basis_sim.py) ----------
def best_match_overlap(qa, qb):
    return float(((qa.T @ qb) ** 2).max(dim=1).values.mean())


def band_purity(c):
    c2 = c ** 2
    per_band = torch.stack([c2[idx].sum(dim=0) for idx in BANDS])
    return float(per_band.max(dim=0).values.mean())


def log10_jacobi_kappa(c, lam):
    a = (c.T * lam) @ c
    dinv = 1.0 / torch.diagonal(a).sqrt()
    w = torch.linalg.eigvalsh(a * dinv[:, None] * dinv[None, :])
    return float(torch.log10(w[-1] / w[0]))


class Trainer:
    """One trajectory of BranchSOAP on the regression task, with exact checkpoint and restore."""

    def __init__(self, task, lr, n_calls=3000, soap_kwargs=None):
        self.task, self.base_lr, self.n_calls = task, lr, n_calls
        self.lr_mult = 1.0
        self.w = torch.nn.Parameter(torch.zeros(1, D))
        kw = dict(betas=(0.95, 0.95), shampoo_beta=-1, eps=1e-8, weight_decay=0.0, precondition_frequency=10)
        kw.update(soap_kwargs or {})
        self.opt = BranchSOAP([self.w], lr=lr, **kw)
        self.gen = torch.Generator().manual_seed(1000 * task.seed + 2)  # data stream
        self.calls = 0
        self.digest = b""  # chained SHA-256 of every batch seen so far
        self._prev_q = None
        self._overlaps = []

    def lr_at(self, call):
        return self.base_lr * self.lr_mult * 0.5 * (1.0 + math.cos(math.pi * (call - 1) / self.n_calls))

    @property
    def state(self):
        return self.opt.state[self.w]

    def step(self):
        call = self.calls + 1
        x, y = self.task.sample(self.gen, call)
        self.digest = hashlib.sha256(self.digest + x.numpy().tobytes() + y.numpy().tobytes()).digest()
        for group in self.opt.param_groups:
            group["lr"] = self.lr_at(call)
        self.opt.zero_grad(set_to_none=True)
        loss = 0.5 * (((x @ self.w.T).squeeze(1) - y) ** 2).mean()
        loss.backward()
        self.opt.step()
        self.calls = call
        st = self.state
        if st["step"] > 0 and st["step"] % st["precondition_frequency"] == 0:  # a refresh point
            q = st["Q"][1].double()
            if self._prev_q is not None:
                self._overlaps.append(best_match_overlap(self._prev_q, q))
            self._prev_q = q.clone()

    def diagnostics(self):
        """Excess loss and basis quality after the current call; refresh overlap since the last record."""
        call = self.calls
        q = self.state["Q"][1].double()
        c = self.task.eigvecs(call).T @ q
        rec = {"call": call, "excess": self.task.excess_loss(self.w, call),
               "purity": band_purity(c), "log10_kappa": log10_jacobi_kappa(c, self.task.lam),
               "refresh_overlap": (sum(self._overlaps) / len(self._overlaps)) if self._overlaps else None}
        if self.task.omega != 0.0:
            rec["excess_original"] = self.task.excess_loss(self.w, call, original=True)
        self._overlaps = []
        return rec

    def checkpoint(self):
        buf = io.BytesIO()
        torch.save({"calls": self.calls, "w": self.w.detach().clone(), "opt": self.opt.state_dict(),
                    "gen": self.gen.get_state(), "digest": self.digest, "prev_q": self._prev_q,
                    "overlaps": list(self._overlaps)}, buf)
        return buf.getvalue()

    def restore(self, blob):
        ck = torch.load(io.BytesIO(blob), weights_only=False)
        with torch.no_grad():
            self.w.copy_(ck["w"])
        self.opt.load_state_dict(ck["opt"])
        self.gen.set_state(ck["gen"])
        self.calls, self.digest, self._prev_q = ck["calls"], ck["digest"], ck["prev_q"]
        self._overlaps = list(ck["overlaps"])

    def run(self, until=None, record_every=50, on_call=None):
        """Advance to call `until` (default: the end). Returns the diagnostics on the recording grid."""
        until = self.n_calls if until is None else until
        series = []
        while self.calls < until:
            self.step()
            if self.calls % record_every == 0:
                series.append(self.diagnostics())
            if on_call is not None:
                on_call(self)
        return series


def area_metric(series, tau, n_calls=3000, grid=50):
    """M = log10 of the trapezoid integral of the excess loss from call tau + grid to n_calls."""
    pts = [(r["call"], r["excess"]) for r in series if r["call"] >= tau + grid]
    assert pts and pts[0][0] == tau + grid and pts[-1][0] == n_calls, "series does not cover the suffix"
    area = sum(0.5 * (pts[i][1] + pts[i + 1][1]) * (pts[i + 1][0] - pts[i][0]) for i in range(len(pts) - 1))
    return math.log10(area)


def diverged(series):
    """True if the excess loss became non-finite or ended above 100 times its initial value of 1.

    The flag is for reporting only. A lower threshold would also mark runs that are merely getting worse
    slowly (with a rotating input covariance the excess loss can end slightly above 1 without diverging).
    In the first pilot the final excess loss of every run was either below 13 or above 100.
    The confirmatory experiments R2 and R3 do not use this flag: scripts/regression/analyze_r2.py flags a run whose
    recorded excess loss is non-finite or above 100 anywhere along its trajectory (docs/prereg_regression.md, D9).
    """
    xs = [r["excess"] for r in series]
    return any(not math.isfinite(x) for x in xs) or xs[-1] > 100.0


def run_seed(spec, seed, lr, taus=(), branches=(), sigma=0.01, n_calls=3000, soap_kwargs=None):
    """Run the prefix trajectory (arm A) and the requested branches from its checkpoints.

    taus: branch points in updates (multiples of the recording grid).
    branches: dicts with keys tau, arm (one of srf.optim.ARMS), and optionally lr_mult (default 1.0),
              omega (rotation speed after the branch, default 0.0) and label (default the arm name).
    Returns a list of records, the prefix first.
    """
    torch.set_num_threads(1)
    task = RegressionTask(spec, seed, sigma=sigma)
    tr = Trainer(task, lr, n_calls=n_calls, soap_kwargs=soap_kwargs)
    blobs, series = {}, []
    for tau in sorted(taus):
        series += tr.run(until=tau + 1)
        blobs[tau] = tr.checkpoint()
    series += tr.run()
    out = [{"label": "A", "arm": "A", "tau": None, "lr_mult": 1.0, "omega": 0.0, "series": series,
            "final_excess": series[-1]["excess"], "diverged": diverged(series), "digest": tr.digest.hex(),
            "M": {str(tau): area_metric(series, tau, n_calls) for tau in taus},
            "M_full": area_metric(series, 0, n_calls)}]
    for br in branches:
        tau, arm = br["tau"], br["arm"]
        omega, lr_mult = br.get("omega", 0.0), br.get("lr_mult", 1.0)
        task_b = RegressionTask(spec, seed, sigma=sigma, omega=omega, rot_start=tau + 1)
        tb = Trainer(task_b, lr, n_calls=n_calls, soap_kwargs=soap_kwargs)
        tb.restore(blobs[tau])
        tb.opt.set_arm(arm, basis_seed=1000 * seed + 3)  # third random stream: the basis of arm B_rnd
        tb.lr_mult = lr_mult
        s = tb.run()
        out.append({"label": br.get("label", arm), "arm": arm, "tau": tau, "lr_mult": lr_mult, "omega": omega,
                    "series": s, "final_excess": s[-1]["excess"], "diverged": diverged(s), "digest": tb.digest.hex(),
                    "M": {str(tau): area_metric(s, tau, n_calls)}})
    return out
