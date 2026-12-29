"""Shared optimizer-state row operations for primitive remapping.

These helpers centralize the two operations used by both trainer-level pruning
and strategy-level relocation:

1) Remap a parameter object while preserving/slicing row-wise optimizer state.
2) Zero row-wise optimizer state for selected primitive indices.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn


OwnerEntry = Tuple[torch.optim.Optimizer, Dict[str, Any], int]


def build_param_owners(
    optimizers: Dict[str, torch.optim.Optimizer],
) -> Dict[nn.Parameter, List[OwnerEntry]]:
    """Map each parameter object to all optimizer/group/index owners."""
    owners: Dict[nn.Parameter, List[OwnerEntry]] = {}
    for opt in optimizers.values():
        for group in opt.param_groups:
            for idx, param in enumerate(group["params"]):
                owners.setdefault(param, []).append((opt, group, idx))
    return owners


def remap_param_with_sliced_state(
    owners: Dict[nn.Parameter, List[OwnerEntry]],
    old_param: nn.Parameter,
    new_param: nn.Parameter,
    keep_idx: torch.Tensor,
    n_old: int,
) -> None:
    """Swap optimizer ownership from old->new param and slice row states."""
    for opt, group, idx in owners.get(old_param, []):
        old_state = opt.state.pop(old_param, None)
        if old_state is not None:
            new_state: Dict[str, Any] = {}
            for key, value in old_state.items():
                if (
                    torch.is_tensor(value)
                    and value.ndim >= 1
                    and int(value.shape[0]) == n_old
                ):
                    new_state[key] = value[keep_idx].contiguous()
                else:
                    new_state[key] = value
            opt.state[new_param] = new_state
        group["params"][idx] = new_param


def export_param_state(
    optimizers: Dict[str, torch.optim.Optimizer],
    params: Dict[str, nn.Parameter],
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Adam moments per parameter name, copied to the CPU."""
    name_of = {id(p): name for name, p in params.items()}
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    for opt in optimizers.values():
        for group in opt.param_groups:
            for p in group["params"]:
                name = name_of.get(id(p))
                state = opt.state.get(p)
                if name is None or not state or "exp_avg" not in state:
                    continue
                out[name] = {
                    key: state[key].detach().to("cpu", copy=True)
                    for key in ("exp_avg", "exp_avg_sq")
                }
    return out


def load_param_state(
    optimizers: Dict[str, torch.optim.Optimizer],
    params: Dict[str, nn.Parameter],
    saved: Dict[str, Dict[str, torch.Tensor]],
    step: int,
) -> None:
    """Install exported Adam moments on matching parameters.

    ``step`` is the number of updates the moments have already absorbed; it
    sets Adam's bias correction (near 1 once a run is under way), so restored
    moments are used as-is instead of being re-amplified like a fresh start.
    """
    if not saved:
        return
    name_of = {id(p): name for name, p in params.items()}
    for opt in optimizers.values():
        for group in opt.param_groups:
            for p in group["params"]:
                entry = saved.get(name_of.get(id(p), ""))
                if entry is None or tuple(entry["exp_avg"].shape) != tuple(p.shape):
                    continue
                opt.state[p] = {
                    "step": torch.tensor(float(step)),
                    "exp_avg": entry["exp_avg"].to(p.device, p.dtype).clone(),
                    "exp_avg_sq": entry["exp_avg_sq"].to(p.device, p.dtype).clone(),
                }


def zero_param_state_rows(
    owners: Dict[nn.Parameter, List[OwnerEntry]],
    param: nn.Parameter,
    row_idx: torch.Tensor,
    n_rows: int,
) -> None:
    """Zero row-wise optimizer state tensors for selected primitive rows."""
    for opt, _, _ in owners.get(param, []):
        state = opt.state.get(param)
        if state is None:
            continue
        for value in state.values():
            if (
                torch.is_tensor(value)
                and value.ndim >= 1
                and int(value.shape[0]) == n_rows
            ):
                value[row_idx] = 0.0


@torch.no_grad()
def step_visited_rows(opt: torch.optim.Optimizer, rows: torch.Tensor, n_rows: int) -> None:
    """Adam step that moves only ``rows`` and leaves every other row and its moments untouched.

    Plain Adam also decays the moments of rows without a gradient. A primitive that is alive in few
    frames then has a small second moment when its turn comes, and each visit moves it about
    1/sqrt(share of steps it is visited in) times as far as a permanently visible one; between its
    visits only the regularizers act on it. Here a row's moments and its step count (kept per row in
    ``state["row_step"]``) advance only on its visits, so a step has the same size however long the
    sequence is. Row-wise state is sliced and zeroed by the helpers above like Adam's own.
    Parameters whose first dimension is not ``n_rows`` are not supported.
    """
    for group in opt.param_groups:
        beta1, beta2 = group["betas"]
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.ndim < 1 or int(p.shape[0]) != n_rows:
                raise ValueError(f"step_visited_rows needs row-wise parameters of {n_rows} rows, got {tuple(p.shape)}")
            state = opt.state[p]
            if "exp_avg" not in state:
                state["step"] = torch.tensor(0.0)
                state["exp_avg"] = torch.zeros_like(p.data)
                state["exp_avg_sq"] = torch.zeros_like(p.data)
            if "row_step" not in state:   # resumed moments: count what they have absorbed
                state["row_step"] = torch.full((n_rows,), float(state["step"]), dtype=torch.float32, device=p.device)
            state["step"] += 1
            if int(rows.numel()) == 0:
                continue
            grad = p.grad.index_select(0, rows)
            count = state["row_step"].index_select(0, rows) + 1.0
            state["row_step"].index_copy_(0, rows, count)
            avg = state["exp_avg"].index_select(0, rows).mul_(beta1).add_(grad, alpha=1.0 - beta1)
            avg_sq = state["exp_avg_sq"].index_select(0, rows).mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            state["exp_avg"].index_copy_(0, rows, avg)
            state["exp_avg_sq"].index_copy_(0, rows, avg_sq)
            shape = (-1,) + (1,) * (p.ndim - 1)
            bias1 = (1.0 - beta1 ** count).reshape(shape)
            bias2 = (1.0 - beta2 ** count).reshape(shape)
            update = (avg / bias1) / ((avg_sq / bias2).sqrt() + group["eps"]) * group["lr"]
            p.data.index_copy_(0, rows, p.data.index_select(0, rows) - update)
