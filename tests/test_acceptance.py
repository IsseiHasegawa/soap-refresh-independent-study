"""Acceptance tests (docs/experiment_plan.md, section 5). Performance comparisons are not interpreted
until all of these pass (research rule 5).

Run from the repository root:  python3 -m unittest discover -s tests -v
"""
import hashlib
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import torch  # noqa: E402

from srf.optim import BranchSOAP  # noqa: E402
from srf.regression import D, RegressionTask, Trainer, area_metric, diverged, run_seed  # noqa: E402
from third_party.soap.soap import SOAP  # noqa: E402

PINNED_SHA256 = "9e9021335ad02371584622fa256e73fe75f3eb74446a8d8a216e956534148f6b"  # third_party/soap/PINNED.md

torch.set_num_threads(1)


def state_tensors(opt, p):
    st = opt.state[p]
    out = [st["exp_avg"], st["exp_avg_sq"]]
    out += [m for m in st["GG"] if len(m) > 0]
    out += [m for m in st["Q"] if len(m) > 0]
    return out


def regression_run(opt_factory, n_calls, spec="S1", seed=3, lr=4e-3):
    """The Trainer loop written out again with an arbitrary optimizer class."""
    task = RegressionTask(spec, seed)
    w = torch.nn.Parameter(torch.zeros(1, D))
    opt = opt_factory([w], lr)
    gen = torch.Generator().manual_seed(1000 * seed + 2)
    for call in range(1, n_calls + 1):
        x, y = task.sample(gen, call)
        for group in opt.param_groups:
            group["lr"] = lr * 0.5 * (1.0 + math.cos(math.pi * (call - 1) / 3000))
        opt.zero_grad(set_to_none=True)
        (0.5 * (((x @ w.T).squeeze(1) - y) ** 2).mean()).backward()
        opt.step()
    return w, opt


def mlp_run(opt_factory, n_steps=300):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Tanh(), torch.nn.Linear(16, 4))
    opt = opt_factory(model.parameters(), 3e-3)
    gen = torch.Generator().manual_seed(1)
    for _ in range(n_steps):
        x = torch.randn(32, 8, generator=gen)
        y = torch.randn(32, 4, generator=gen)
        opt.zero_grad(set_to_none=True)
        ((model(x) - y) ** 2).mean().backward()
        opt.step()
    return [p.detach().clone() for p in model.parameters()]


KW = dict(betas=(0.95, 0.95), shampoo_beta=-1, eps=1e-8, weight_decay=0.0, precondition_frequency=10)


def official(params, lr, **kw):
    return SOAP(params, lr=lr, **{**KW, **kw})


def branch(params, lr, copied=False, **kw):
    opt = BranchSOAP(params, lr=lr, **{**KW, **kw})
    opt._force_copied_step = copied
    return opt


class TestPinnedReference(unittest.TestCase):
    def test_vendored_soap_is_unmodified(self):
        data = (ROOT / "third_party" / "soap" / "soap.py").read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), PINNED_SHA256)


class TestArmAEqualsOfficial(unittest.TestCase):
    """Test 1: with no intervention, BranchSOAP is bit-identical to the official SOAP."""

    def test_regression_task(self):
        w_ref, opt_ref = regression_run(official, 400)
        for copied in (False, True):
            w, opt = regression_run(lambda p, lr: branch(p, lr, copied=copied), 400)
            self.assertTrue(torch.equal(w, w_ref), f"weights differ (copied step = {copied})")
            for a, b in zip(state_tensors(opt, w), state_tensors(opt_ref, w_ref)):
                self.assertTrue(torch.equal(a, b), f"optimizer state differs (copied step = {copied})")
            self.assertEqual(opt.state[w]["step"], opt_ref.state[w_ref]["step"])

    def test_mlp_with_1d_parameters_and_weight_decay(self):
        ref = mlp_run(lambda p, lr: official(p, lr, weight_decay=0.01))
        for copied in (False, True):
            got = mlp_run(lambda p, lr: branch(p, lr, copied=copied, weight_decay=0.01))
            for a, b in zip(got, ref):
                self.assertTrue(torch.equal(a, b), f"parameters differ (copied step = {copied})")


class TestCheckpoint(unittest.TestCase):
    """Tests 2 and 5: a run restored from a checkpoint is bit-identical to the uninterrupted run."""

    def test_resume_is_exact(self):
        full = Trainer(RegressionTask("S1", 5), 4e-3)
        s_full = full.run(until=400)
        first = Trainer(RegressionTask("S1", 5), 4e-3)
        s_first = first.run(until=201)
        blob = first.checkpoint()
        resumed = Trainer(RegressionTask("S1", 5), 4e-3)
        resumed.restore(blob)
        s_resumed = resumed.run(until=400)
        self.assertTrue(torch.equal(resumed.w, full.w))
        for a, b in zip(state_tensors(resumed.opt, resumed.w), state_tensors(full.opt, full.w)):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(resumed.state["step"], full.state["step"])
        self.assertEqual(resumed.digest, full.digest)
        self.assertEqual(s_first + s_resumed, s_full)

    def test_null_pair_from_run_seed(self):
        out = run_seed("S2", 7, 4e-3, taus=[200], branches=[{"tau": 200, "arm": "A", "label": "A'"}], n_calls=600)
        a, a2 = out[0], out[1]
        self.assertEqual([r for r in a["series"] if r["call"] > 201], a2["series"])
        self.assertEqual(a["M"]["200"], a2["M"]["200"])
        self.assertEqual(a["digest"], a2["digest"])


class TestInterventions(unittest.TestCase):
    def setUp(self):
        base = Trainer(RegressionTask("S1", 11), 4e-3)
        base.run(until=201)  # 200 updates; the basis was refreshed at update 200
        self.blob = base.checkpoint()

    def branch(self, arm):
        tr = Trainer(RegressionTask("S1", 11), 4e-3)
        tr.restore(self.blob)
        tr.opt.set_arm(arm)
        before = {k: [m.clone() for m in v] if isinstance(v, list) else v.clone()
                  for k, v in tr.state.items() if k in ("Q", "GG", "exp_avg", "exp_avg_sq")}
        w_before = tr.w.detach().clone()
        tr.run(until=301)
        return tr, before, w_before

    def test_arm_b_freezes_only_the_basis(self):
        """Test 3."""
        tr, before, w_before = self.branch("B")
        self.assertTrue(torch.equal(tr.state["Q"][1], before["Q"][1]))
        self.assertFalse(torch.equal(tr.state["exp_avg_sq"], before["exp_avg_sq"]))
        self.assertFalse(torch.equal(tr.state["GG"][1], before["GG"][1]))
        self.assertFalse(torch.equal(tr.state["exp_avg"], before["exp_avg"]))
        self.assertFalse(torch.equal(tr.w, w_before))

    def test_arm_c_freezes_basis_and_denominator(self):
        """Test 4."""
        tr, before, w_before = self.branch("C")
        self.assertTrue(torch.equal(tr.state["Q"][1], before["Q"][1]))
        self.assertTrue(torch.equal(tr.state["exp_avg_sq"], before["exp_avg_sq"]))
        self.assertEqual(tr.state["denom_freeze_step"], 200)
        self.assertEqual(tr.state["step"], 300)
        self.assertFalse(torch.equal(tr.state["exp_avg"], before["exp_avg"]))
        self.assertFalse(torch.equal(tr.w, w_before))

    def test_arm_a_refreshes_the_basis(self):
        tr, before, _ = self.branch("A")
        self.assertFalse(torch.equal(tr.state["Q"][1], before["Q"][1]))

    def test_same_data_order_in_all_arms(self):
        """Test 8."""
        out = run_seed("S1", 11, 4e-3, taus=[200],
                       branches=[{"tau": 200, "arm": a} for a in ("A", "B", "C")], n_calls=400)
        self.assertEqual(len({r["digest"] for r in out}), 1)
        other = run_seed("S1", 12, 4e-3, n_calls=400)
        self.assertNotEqual(other[0]["digest"], out[0]["digest"])


class TestTask(unittest.TestCase):
    def test_initial_excess_loss_is_one(self):
        for spec in ("S1", "S2"):
            task = RegressionTask(spec, 2)
            self.assertAlmostEqual(task.excess_loss(torch.zeros(1, D), 1), 1.0, places=12)

    def test_gradient_second_moment_matches_formula(self):
        """Test 7: E[g g^T] = ((e^T H e + sigma^2)/b) H + (1 + 1/b) H e e^T H for the task's own sampler."""
        for spec, sigma in (("S1", 0.01), ("S2", 1.0)):
            task = RegressionTask(spec, 4, sigma=sigma)
            gen = torch.Generator().manual_seed(123)
            w = torch.randn(D, generator=gen, dtype=torch.float64) * 0.3
            e = w - task.w_star
            h = (task.U * task.lam) @ task.U.T
            he = h @ e
            b = task.batch
            m = ((float(e @ he) + sigma ** 2) / b) * h + (1 + 1 / b) * torch.outer(he, he)
            n = 20000
            acc = torch.zeros(D, D, dtype=torch.float64)
            for _ in range(n):
                x, y = task.sample(gen, 1)
                x, y = x.double(), y.double()
                g = ((x @ w - y) @ x) / b
                acc += torch.outer(g, g)
            fro = float(torch.linalg.matrix_norm(m))
            rel_err = float(torch.linalg.matrix_norm(acc / n - m)) / fro
            expected = math.sqrt((float(torch.trace(m)) ** 2 + fro ** 2) / n) / fro
            self.assertLess(rel_err, 1.5 * expected, f"{spec}: {rel_err:.4f} vs Monte Carlo level {expected:.4f}")

    def test_rotation_keeps_spectrum_and_changes_h(self):
        task = RegressionTask("S1", 6, omega=1e-3, rot_start=201)
        self.assertTrue(torch.equal(task.eigvecs(201), task.U))
        e = task.eigvecs(1201)
        self.assertLess(float((e.T @ e - torch.eye(D, dtype=torch.float64)).abs().max()), 1e-12)
        h0 = (task.U * task.lam) @ task.U.T
        h1 = (e * task.lam) @ e.T
        self.assertGreater(float(torch.linalg.matrix_norm(h1 - h0) / torch.linalg.matrix_norm(h0)), 0.1)
        self.assertAlmostEqual(float(torch.linalg.matrix_norm(task.skew, ord=2)), 1.0, places=12)
        ref = torch.linalg.matrix_exp(1000 * 1e-3 * task.skew) @ task.U
        self.assertLess(float((e - ref).abs().max()), 1e-12)

    def test_area_metric(self):
        series = [{"call": c, "excess": 2.0} for c in range(50, 3001, 50)]
        self.assertAlmostEqual(area_metric(series, 200), math.log10(2.0 * (3000 - 250)), places=12)


class TestIndependentReferences(unittest.TestCase):
    """Added after the independent review of 2026-11-18 (findings R-4 and R-14).

    The frozen arms are compared with update rules written out by hand in float64, starting from the
    state at the branch point. The branch point is early (20 updates), where the bias correction of
    the second moment is still far from 1, so that freezing it is visible.
    """

    TAU, N_CALLS, STEPS, LR = 20, 200, 30, 4e-3

    def trainer(self, arm, mult=1.0, seed=5, spec="S2"):
        tr = Trainer(RegressionTask(spec, seed), self.LR, n_calls=self.N_CALLS)
        tr.run(until=self.TAU + 1)
        before = [q.clone() if len(q) > 0 else q for q in tr.state["Q"]]
        tr.opt.set_arm(arm, basis_seed=1000 * seed + 3)
        tr.lr_mult = mult
        return tr, before

    def by_hand(self, tr, steps, freeze_v=False, freeze_bc2=False):
        """Weights after `steps` updates of a frozen-basis arm, computed directly from the current state."""
        st = tr.state
        s = st["Q"][0].double().item()  # the 1x1 basis of the output dimension
        q = st["Q"][1].double().clone()
        m, v = st["exp_avg"].double().clone(), st["exp_avg_sq"].double().clone()
        w = tr.w.detach().double().clone()
        step, step0, reset = st["step"], st["step"], st.get("moment_reset_step", 0)
        gen = torch.Generator()
        gen.set_state(tr.gen.get_state())
        b1 = b2 = 0.95
        for i in range(steps):
            call = tr.calls + 1 + i
            x, y = tr.task.sample(gen, call)
            x, y = x.double(), y.double()
            g = (((x @ w.T).squeeze(1) - y) @ x / x.shape[0]).unsqueeze(0)  # gradient of 0.5 * MSE
            gp = s * (g @ q)
            step += 1
            m = b1 * m + (1 - b1) * gp
            if not freeze_v:
                v = b2 * v + (1 - b2) * gp ** 2
            bc1 = 1 - b1 ** (step - reset)
            bc2 = 1 - b2 ** ((step0 if freeze_bc2 else step) - reset)
            w = w - tr.lr_at(call) * math.sqrt(bc2) / bc1 * s * ((m / (v.sqrt() + 1e-8)) @ q.T)
        return w

    def run_steps(self, tr, steps):
        for _ in range(steps):
            tr.step()
        return tr.w.detach().double()

    def gap(self, a, b):
        return float((a - b).abs().max()) / float(b.abs().max())

    def test_arm_b_matches_the_update_written_by_hand(self):
        tr, _ = self.trainer("B")
        ref = self.by_hand(tr, self.STEPS)
        self.assertLess(self.gap(self.run_steps(tr, self.STEPS), ref), 1e-4)

    def test_arm_c_uses_the_frozen_second_moment_and_its_frozen_bias_correction(self):
        tr, _ = self.trainer("C")
        ref = self.by_hand(tr, self.STEPS, freeze_v=True, freeze_bc2=True)
        running_bc2 = self.by_hand(tr, self.STEPS, freeze_v=True, freeze_bc2=False)
        w = self.run_steps(tr, self.STEPS)
        self.assertLess(self.gap(w, ref), 1e-4)
        self.assertGreater(self.gap(w, running_bc2), 100 * self.gap(w, ref))

    def test_reset_arms_restart_the_moments_and_keep_their_basis(self):
        eye = torch.eye(D)
        for arm in ("B_cal", "B_id", "B_rnd"):
            with self.subTest(arm=arm):
                tr, before = self.trainer(arm)
                st = tr.state
                self.assertEqual(float(st["exp_avg"].abs().max()), 0.0)
                self.assertEqual(float(st["exp_avg_sq"].abs().max()), 0.0)
                self.assertEqual(st["moment_reset_step"], st["step"])
                q0 = st["Q"][1].clone()
                if arm == "B_cal":
                    self.assertTrue(torch.equal(q0, before[1]))
                elif arm == "B_id":
                    self.assertTrue(torch.equal(q0, eye))
                else:
                    self.assertLess(float((q0.double().T @ q0.double() - eye.double()).abs().max()), 1e-5)
                    self.assertGreater(float((q0 - eye).abs().max()), 0.1)
                    self.assertGreater(float((q0 - before[1]).abs().max()), 0.1)  # not the learned basis
                    again, _ = self.trainer(arm)
                    self.assertTrue(torch.equal(again.state["Q"][1], q0))  # same seed, same random basis
                    other, _ = self.trainer(arm, seed=6)
                    self.assertGreater(float((other.state["Q"][1] - q0).abs().max()), 0.1)  # another seed, another basis
                gg = st["GG"][1].clone()
                ref = self.by_hand(tr, self.STEPS)
                self.assertLess(self.gap(self.run_steps(tr, self.STEPS), ref), 1e-4)
                self.assertTrue(torch.equal(tr.state["Q"][1], q0))  # the basis stays fixed
                self.assertFalse(torch.equal(tr.state["GG"][1], gg))  # the factors keep updating

    def test_arm_b_id_is_adam_restarted_at_the_branch_point(self):
        tr, _ = self.trainer("B_id")
        w_ref = torch.nn.Parameter(tr.w.detach().double().clone())
        adam = torch.optim.Adam([w_ref], lr=1.0, betas=(0.95, 0.95), eps=1e-8)
        gen = torch.Generator()
        gen.set_state(tr.gen.get_state())
        for i in range(self.STEPS):
            call = tr.calls + 1 + i
            x, y = tr.task.sample(gen, call)
            for group in adam.param_groups:
                group["lr"] = tr.lr_at(call)
            adam.zero_grad()
            (0.5 * (((x.double() @ w_ref.T).squeeze(1) - y.double()) ** 2).mean()).backward()
            adam.step()
        self.assertLess(self.gap(self.run_steps(tr, self.STEPS), w_ref.detach()), 1e-4)

    def test_multiplier_applies_from_the_first_call_after_the_branch_point(self):
        tr, _ = self.trainer("A", mult=2.0)
        tr.step()
        call = self.TAU + 2
        expect = self.LR * 2.0 * 0.5 * (1.0 + math.cos(math.pi * (call - 1) / self.N_CALLS))
        self.assertEqual(tr.opt.param_groups[0]["lr"], expect)

    def test_rotating_branches_share_the_data_order(self):
        branches = [dict(tau=50, arm=arm, omega=1e-2, lr_mult=mult) for arm, mult in (("A", 1.0), ("B", 1.0), ("B", 0.5))]
        out = run_seed("S1", 4, self.LR, taus=[50], branches=branches, n_calls=200)
        self.assertEqual(len({r["digest"] for r in out[1:]}), 1)
        self.assertNotEqual(out[1]["digest"], out[0]["digest"])  # the rotation changes the inputs after the branch

    def test_diverged_flag(self):
        self.assertFalse(diverged([{"excess": 1.0}, {"excess": 0.1}]))
        self.assertFalse(diverged([{"excess": 1.0}, {"excess": 2.0}]))  # worse than at the start, but not diverged
        self.assertFalse(diverged([{"excess": 1.0}, {"excess": 99.0}]))
        self.assertTrue(diverged([{"excess": 1.0}, {"excess": 101.0}]))
        self.assertTrue(diverged([{"excess": float("nan")}, {"excess": 0.1}]))


if __name__ == "__main__":
    unittest.main()
