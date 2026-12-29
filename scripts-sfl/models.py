"""Forecaster architectures: a flat MLP and a shared per-bus network."""

import torch
import torch.nn as nn


def mlp(n_in, n_out, hidden=512, layers=2):
    """ReLU MLP with `layers` hidden layers of width `hidden`."""
    mods, w = [], n_in
    for _ in range(layers):
        mods += [nn.Linear(w, hidden), nn.ReLU()]; w = hidden
    return nn.Sequential(*mods, nn.Linear(w, n_out))


def load_mlp(path, n_in, n_out):
    """Rebuild an MLP from a saved state dict, inferring width and depth from it."""
    sd = torch.load(path)
    ws = [v for k, v in sd.items() if k.endswith(".weight")]
    m = mlp(n_in, n_out, ws[0].shape[0], len(ws) - 1); m.load_state_dict(sd); m.eval()
    return m


class PerBusNet(nn.Module):
    """One network applied to every bus: local weather + bus constants + daily global context -> 24 h.

    Mirrors the data generator (a shared function of local weather times bus-level capacities).
    The global context (cross-bus mean and spread of each weather channel, the WTK wind
    channels, day of year) stands in for the regional component shared by all buses.
    """

    def __init__(self, layout, wtk_pos, consts, hidden=256):
        super().__init__()
        self.nb, self.nv, self.T = layout["nsrdb"]
        self.nw, self.nwv, _ = layout["wtk"]
        self.n0 = self.nb * self.nv * self.T
        self.n1 = self.n0 + self.nw * self.nwv * self.T
        self.register_buffer("wtk_pos", torch.tensor(wtk_pos, dtype=torch.long))
        self.register_buffer("consts", torch.as_tensor(consts, dtype=torch.float32))
        wind_ind = torch.zeros(self.nb, 1); wind_ind[self.wtk_pos] = 1.0
        self.register_buffer("wind_ind", wind_ind)
        n_local = self.nv * self.T + self.nwv * self.T + 1 + consts.shape[1]
        n_ctx = 2 * self.nv * self.T + self.nw * self.nwv * self.T + layout["doy"][0]
        self.net = mlp(n_local + n_ctx, self.T, hidden)

    def forward(self, x):
        B = x.shape[0]
        local = x[:, :self.n0].reshape(B, self.nb, self.nv * self.T)
        wtk = x[:, self.n0:self.n1].reshape(B, self.nw, self.nwv * self.T)
        doy = x[:, self.n1:]
        wind = x.new_zeros(B, self.nb, self.nwv * self.T)
        wind[:, self.wtk_pos] = wtk
        ctx = torch.cat([local.mean(dim=1), local.std(dim=1), wtk.reshape(B, -1), doy], dim=1)
        feats = torch.cat([local, wind, self.wind_ind.expand(B, -1, -1), self.consts.expand(B, -1, -1),
                           ctx[:, None, :].expand(-1, self.nb, -1)], dim=2)
        return self.net(feats).reshape(B, self.nb * self.T)
