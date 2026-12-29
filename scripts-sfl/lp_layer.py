"""Differentiable day-ahead OPF cost: forward solves the LP, backward returns the nodal duals."""

import numpy as np
import torch


class CostLayer(torch.autograd.Function):
    """cost = OPF(net_batch); d cost / d net = balance duals (envelope theorem)."""

    @staticmethod
    def forward(ctx, net_batch, opf, true_duals=None, mix=0.0, quantity="cost"):
        """quantity "cost" (economic $) or "ue" (MWh); mix in (0, 1] blends in the duals at the true net load."""
        costs, duals = [], []
        for x in net_batch.detach().cpu().numpy():
            r = opf.solve(x)
            costs.append(r["ue"].sum() if quantity == "ue" else r["cost"])
            duals.append(r["duals"])
        g = torch.as_tensor(np.stack(duals), dtype=net_batch.dtype, device=net_batch.device)
        if mix > 0:
            g = (1 - mix) * g + mix * true_duals
        ctx.save_for_backward(g)
        return net_batch.new_tensor(costs)

    @staticmethod
    def backward(ctx, grad_output):
        (g,) = ctx.saved_tensors
        return grad_output[:, None, None] * g, None, None, None, None


def simulate(opf, net_batch):
    """Cost pieces and total UE for each (buses, T) net-load array; no gradients."""
    rows = []
    for x in np.asarray(net_batch):
        r = opf.solve(x)
        rows.append((r["cost"], r["gen_cost"], r["ue_cost"], r["ue"].sum()))
    return np.array(rows)   # columns: cost, gen_cost, ue_cost, total_ue
