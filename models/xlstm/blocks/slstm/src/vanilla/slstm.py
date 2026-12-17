# Copyright (c) NXAI GmbH and its affiliates 2023
# Korbininan Pöppel
# Modified 2026 by Aathira for MG-sLSTM: same cell as src/cuda/slstm_pointwise.cu
# (coupled forget gate, tanh output gate, running-max stabiliser).

import torch


def slstm_forward_pointwise(
    Wx: torch.Tensor,  # dim [B, 4*H]
    Ry: torch.Tensor,  # dim [B, 4*H]
    b: torch.Tensor,  # dim [1, 4*H]
    states: torch.Tensor,  # dim [4, B, H]
    constants: dict[str, float],
) -> tuple[
    torch.Tensor,
    torch.Tensor,
]:
    _ = constants
    raw = Wx + Ry + b
    y, c, n, m = torch.unbind(states.view(4, states.shape[1], -1), dim=0)
    iraw, _fraw_unused, zraw, oraw = torch.unbind(raw.view(raw.shape[0], 4, -1), dim=1)
    # running-max stabiliser, not differentiated (as in the CUDA kernel)
    mnew = torch.where(n == 0.0, iraw, torch.maximum(iraw, m)).detach()
    igate = torch.exp(iraw - mnew)  # in (0, 1]
    fgate = 1.0 - igate  # coupled forget gate
    zval = torch.tanh(zraw)
    ogate = torch.tanh(oraw)  # tanh output gate
    cnew = fgate * c + igate * zval
    nnew = fgate * n + igate
    ynew = ogate * cnew / nnew

    return torch.stack((ynew, cnew, nnew, mnew), dim=0), torch.stack(
        (igate, fgate, zval, ogate), dim=0
    )
