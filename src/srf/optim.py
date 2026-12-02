"""SOAP with branch interventions.

The reference optimizer is the official implementation, pinned and unmodified, in
third_party/soap/soap.py (see third_party/soap/PINNED.md). BranchSOAP inherits from it and adds
switches that are turned on at a branch point:

  arm B  freeze_basis        the eigenbases Q stay as they are. The factors L, R (state['GG']), the first
                             moment and the second moment keep updating.
  arm C  freeze_denominator  as B, and the second moment (state['exp_avg_sq']) and its bias correction
                             stay at their values at the branch point. The first moment keeps updating.

  arms B_cal, B_id, B_rnd   the basis is frozen as in B, and the first and second moments are reset to
                             zero at the branch point, with their bias corrections counted from the reset.
                             B_cal keeps the learned basis, B_id replaces it by the identity, B_rnd by a
                             random orthogonal matrix (seeded). B_id minus B_cal measures what the learned
                             basis is worth with the reset held equal (docs/experiment_plan.md, 2.2 and 2.5).

With all switches off, step() calls the official SOAP.step unchanged (arms A and A').
"""
import torch

from third_party.soap.soap import SOAP

ARMS = ("A", "B", "C", "B_cal", "B_id", "B_rnd")
RESET_ARMS = ("B_cal", "B_id", "B_rnd")


def _random_orthogonal(like, gen):
    """Haar-distributed orthogonal matrix with the shape, dtype and device of `like`."""
    n = like.shape[0]
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    q = q * torch.sign(torch.diagonal(r))
    return q.to(dtype=like.dtype, device=like.device)


class BranchSOAP(SOAP):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)
        self.freeze_basis = False
        self.freeze_denominator = False
        self.reset_moments = False
        self._force_copied_step = False  # tests only: run the copied step with no intervention

    def set_arm(self, arm, basis_seed=None):
        """Turn the interventions of an arm on. Call this at the branch point, after restoring the state.

        basis_seed seeds the random basis of arm B_rnd (required for that arm only).
        """
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        if arm == "B_rnd" and basis_seed is None:
            raise ValueError("arm B_rnd needs basis_seed")
        self.freeze_basis = arm != "A"
        self.freeze_denominator = arm == "C"
        self.reset_moments = arm in RESET_ARMS
        gen = torch.Generator().manual_seed(basis_seed) if arm == "B_rnd" else None
        if not (self.freeze_denominator or self.reset_moments):
            return
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if "step" not in state:
                    raise RuntimeError(f"arm {arm} must be set after the optimizer has taken steps")
                if self.freeze_denominator:
                    state.setdefault("denom_freeze_step", state["step"])
                if self.reset_moments:
                    if arm == "B_id":
                        state["Q"] = [torch.eye(q.shape[0], dtype=q.dtype, device=q.device) if len(q) > 0 else q
                                      for q in state["Q"]]
                    elif arm == "B_rnd":
                        state["Q"] = [_random_orthogonal(q, gen) if len(q) > 0 else q for q in state["Q"]]
                    state["exp_avg"].zero_()
                    state["exp_avg_sq"].zero_()
                    state["moment_reset_step"] = state["step"]

    def get_orthogonal_matrix_QR(self, state, max_precond_dim=10000, merge_dims=False):
        if self.freeze_basis:
            # No refresh. The official method would re-sort the basis and permute exp_avg_sq with it.
            return state["Q"]
        return super().get_orthogonal_matrix_QR(state, max_precond_dim, merge_dims)

    @torch.no_grad()
    def step(self, closure=None):
        if self.freeze_denominator or self.reset_moments or self._force_copied_step:
            return self._copied_step(closure)
        return super().step(closure)

    def _copied_step(self, closure=None):
        """Copy of SOAP.step (pinned commit) with three changes, marked CHANGED, for arm C and the reset arms.

        tests/test_acceptance.py checks that this copy with the changes inactive is bit-identical
        to the official step.
        """
        if closure is None:
            loss = None
        else:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad

                state = self.state[p]

                if "step" not in state:
                    state["step"] = 0

                if "exp_avg" not in state:
                    state["exp_avg"] = torch.zeros_like(grad)
                    state["exp_avg_sq"] = torch.zeros_like(grad)

                if 'Q' not in state:
                    self.init_preconditioner(
                        grad,
                        state,
                        precondition_frequency=group['precondition_frequency'],
                        precondition_1d=group['precondition_1d'],
                        shampoo_beta=(group['shampoo_beta'] if group['shampoo_beta'] >= 0 else group["betas"][1]),
                        max_precond_dim=group['max_precond_dim'],
                        merge_dims=group["merge_dims"],
                    )
                    self.update_preconditioner(grad, state,
                                               max_precond_dim=group['max_precond_dim'],
                                               merge_dims=group["merge_dims"],
                                               precondition_1d=group["precondition_1d"])
                    continue

                grad_projected = self.project(grad, state, merge_dims=group["merge_dims"],
                                              max_precond_dim=group['max_precond_dim'])

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1

                exp_avg.mul_(beta1).add_(grad_projected, alpha=(1.0 - beta1))
                if not self.freeze_denominator:  # CHANGED: arm C leaves the second moment as it is
                    exp_avg_sq.mul_(beta2).add_(grad_projected.square(), alpha=(1.0 - beta2))

                denom = exp_avg_sq.sqrt().add_(group["eps"])

                exp_avg_projected = exp_avg

                step_size = group["lr"]
                if group["correct_bias"]:
                    # CHANGED: arms that reset the moments count the steps of the bias corrections from the reset
                    t = state["step"] - state["moment_reset_step"] if "moment_reset_step" in state else state["step"]
                    bias_correction1 = 1.0 - beta1 ** (t)
                    # CHANGED: arm C keeps the bias correction of the second moment at the branch point
                    step2 = state["denom_freeze_step"] if self.freeze_denominator else t
                    bias_correction2 = 1.0 - beta2 ** (step2)
                    step_size = step_size * (bias_correction2 ** .5) / bias_correction1

                norm_grad = self.project_back(exp_avg_projected / denom, state, merge_dims=group["merge_dims"],
                                              max_precond_dim=group['max_precond_dim'])

                if group["normalize_grads"]:
                    norm_grad = norm_grad / (1e-30+torch.mean(norm_grad**2)**0.5)

                p.add_(norm_grad, alpha=-step_size)

                if group["weight_decay"] > 0.0:
                    p.add_(p, alpha=(-group["lr"] * group["weight_decay"]))

                self.update_preconditioner(grad, state,
                                           max_precond_dim=group['max_precond_dim'],
                                           merge_dims=group["merge_dims"],
                                           precondition_1d=group["precondition_1d"])

        return loss
