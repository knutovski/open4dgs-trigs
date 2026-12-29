import pytest
import torch

from trigs.core.optimizer_state import build_param_owners, remap_param_with_sliced_state, step_visited_rows, zero_param_state_rows


def _adam(p, lr=1e-2):
    return torch.optim.Adam([p], lr=lr, betas=(0.9 ** 4, 0.999 ** 4), eps=1e-15 / 2)


def test_all_rows_equals_adam():
    torch.manual_seed(0)
    start = torch.randn(6, 3)
    a, b = torch.nn.Parameter(start.clone()), torch.nn.Parameter(start.clone())
    oa, ob = _adam(a), _adam(b)
    for _ in range(20):
        g = torch.randn(6, 3)
        a.grad, b.grad = g.clone(), g.clone()
        oa.step()
        step_visited_rows(ob, torch.arange(6), 6)
    assert torch.allclose(a, b, atol=1e-5)


def test_pauses_change_nothing():
    torch.manual_seed(1)
    grads = [torch.randn(1, 3) for _ in range(15)]
    dense, rare = torch.nn.Parameter(torch.zeros(1, 3)), torch.nn.Parameter(torch.zeros(4, 3))
    od, orr = _adam(dense), _adam(rare)
    for g in grads:
        dense.grad = g.clone()
        od.step()
        for row in (2, 0, 0, 3):          # row 2 gets the same gradients, with other steps in between
            rare.grad = torch.zeros(4, 3)
            rare.grad[2] = 1e-9           # a regulariser that also acts while the row is off screen
            if row == 2:
                rare.grad[2] = g[0]
            step_visited_rows(orr, torch.tensor([row]), 4)
    assert torch.allclose(dense[0], rare[2], atol=1e-5)
    assert torch.equal(rare[1].detach(), torch.zeros(3))
    assert orr.state[rare]["row_step"].tolist() == [30.0, 0.0, 15.0, 15.0]


def test_row_state_follows_remap_and_zero():
    p = torch.nn.Parameter(torch.zeros(5))
    opt = _adam(p)
    p.grad = torch.ones(5)
    step_visited_rows(opt, torch.tensor([1, 3, 4]), 5)
    owners = build_param_owners({"p": opt})
    zero_param_state_rows(owners, p, torch.tensor([3]), 5)
    assert opt.state[p]["row_step"].tolist() == [0.0, 1.0, 0.0, 0.0, 1.0]
    new = torch.nn.Parameter(p.data[[1, 4]].clone())
    remap_param_with_sliced_state(owners, p, new, torch.tensor([1, 4]), 5)
    new.grad = torch.ones(2)
    step_visited_rows(opt, torch.tensor([0]), 2)
    assert opt.state[new]["row_step"].tolist() == [2.0, 1.0]
    step_visited_rows(opt, torch.zeros(0, dtype=torch.long), 2)
    assert torch.isfinite(new).all()


def test_wrong_shape():
    p = torch.nn.Parameter(torch.zeros(3))
    p.grad = torch.ones(3)
    with pytest.raises(ValueError, match="row-wise"):
        step_visited_rows(_adam(p), torch.tensor([0]), 5)
