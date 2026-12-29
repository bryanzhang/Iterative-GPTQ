# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Shared, undamped grouped step fit and exact linear replay MSE."""

import time

import numpy as np
import torch


def bound_solve(A, b, old, lo, hi):
    """Small convex quadratic with box constraints. Active-set fallback for boundary rows."""
    x = np.clip(old.copy(), lo, hi)
    active = np.zeros(len(x), np.int8)
    for _ in range(10 * len(x) + 10):
        free = active == 0
        y = x.copy()
        if free.any():
            rhs = b[free] - A[free][:, ~free] @ x[~free]
            y[free] = np.linalg.lstsq(A[free][:, free], rhs, rcond=None)[0]
        bad = (y < lo) | (y > hi)
        if bad.any():
            j = np.flatnonzero(bad)
            limits = np.where(y[j] < lo, lo, hi)
            alpha = (limits - x[j]) / (y[j] - x[j])
            k = int(j[alpha.argmin()])
            x = np.clip(x + max(0.0, alpha.min()) * (y - x), lo, hi)
            x[k] = lo if y[k] < lo else hi
            active[k] = -1 if y[k] < lo else 1
        else:
            x = y
            violation = (A @ x - b) * active
            if violation.max() <= 1e-11 * max(1e-16, abs(b).max()):
                return x
            active[violation.argmax()] = 0
    raise ArithmeticError("box active set did not converge")


def fit(codes, steps, t, gram, wg, bits, *, signed=False, profile=None):
    """B_g = signed group codes times t. Keep every cross-group term in B^T G B."""
    if profile is not None:
        if codes.is_cuda:
            torch.cuda.synchronize(codes.device)
        started = time.perf_counter()
    r, ng, d = codes.shape
    B = codes.double() * t.double().reshape(1, ng, d)
    rhs = (B * wg.reshape(r, ng, d)).sum(2)
    A = B.new_empty((r, ng, ng))
    for g in range(ng):
        prod = (B[:, g, :] @ gram[g * d : (g + 1) * d]).view(r, ng, d)
        A[:, g, :] = (prod * B).sum(2)
    A = (A + A.mT) * 0.5
    # An identically zero design column has arbitrary step. Preserve its old step.
    dead = A.diagonal(dim1=1, dim2=2) == 0
    A.diagonal(dim1=1, dim2=2)[dead] = 1.0
    rhs[dead] = steps.double()[dead]
    lo, hi = 2.0**-24, 65504.0 / (2 ** (bits - 1))
    if signed:
        lo = -hi
    x, info = torch.linalg.solve_ex(A, rhs.unsqueeze(-1))
    x = x.squeeze(-1)
    special = (info != 0) | ((x < lo) | (x > hi) | ~torch.isfinite(x)).any(1)
    rows = torch.nonzero(special).flatten().tolist()
    cpu = transfer = 0.0
    for i in rows:
        if profile is not None:
            start = time.perf_counter()
        a, b, old = A[i].cpu().numpy(), rhs[i].cpu().numpy(), steps[i].double().cpu().numpy()
        if profile is not None:
            host = time.perf_counter()
        solution = bound_solve(a, b, old, lo, hi)
        if profile is not None:
            end = time.perf_counter()
        x[i] = torch.from_numpy(solution).to(x.device)
        if profile is not None:
            cpu += end - host
            transfer += host - start + (time.perf_counter() - end)
    # KKT check on the continuous solution, prior to FP16 storage rounding.
    grad = torch.bmm(A, x.unsqueeze(-1)).squeeze(-1) - rhs
    err = torch.where(x <= lo, grad.clamp_max(0), torch.where(x >= hi, grad.clamp_min(0), grad))
    assert (err.abs().amax(1) <= 1.0e-8 * rhs.abs().amax(1).clamp_min(1.0e-14)).all()
    assert torch.isfinite(x).all() and (x >= lo).all() and (x <= hi).all()
    stored = x.half().float()
    if signed:
        # Avoid division by zero during re-encoding. Ties at exactly zero
        # retain the previous orientation. Acceptance uses the packed step.
        sign = torch.where(x == 0, steps.double(), x)
        stored = torch.copysign(stored.abs().clamp_min(2.0**-24), sign.float())
    if profile is not None:
        nneg, floor = int((stored < 0).sum()), int((stored.abs() == 2.0**-24).sum())
        profile.append(
            dict(
                rows=r,
                groups=ng,
                negative=nneg,
                at_floor=floor,
                fallback_rows=len(rows),
                cpu_solve_s=cpu,
                transfer_wall_s=transfer,
                fit_s=time.perf_counter() - started,
            )
        )
    return stored, len(rows)


def mse(Q, W, gram):
    e = Q.double() - W.double()
    loss = ((e @ gram) * e).sum(1)
    assert torch.isfinite(loss).all() and (loss >= 0).all()
    return loss
