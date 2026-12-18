"""``add_layer(spectral_reuse=...)`` must agree with the regular eigendecomposition."""

import numpy as np
import pytest
import torch
from scipy.optimize import linear_sum_assignment

import solwa
from solwa import SpectralReuse
from solwa.eig_reuse import refine, reuse_eig

L = 500.0
SMOOTH = [520.0 + k for k in range(8)]
POLS = ["xx", "yx", "ss", "pp"]
# precision label -> (rcwa kwargs, tolerance against the regular solve)
PREC = {
    "c128": (dict(dtype=torch.complex128), 1e-10),
    "c64": (dict(dtype=torch.complex64), 1e-4),
    "auto": (dict(dtype=torch.complex128, auto_precision=True), 1e-4),
}


def _eps(lam):
    return 12.0 + 0.1j + 2e-3 * (600.0 - lam) * (1 + 0.1j)


def _fill(width, device):
    x = L * (torch.arange(64, dtype=torch.float64, device=device) + 0.5) / 64
    edge = torch.sigmoid((width / 2 - (x - L / 2).abs()) / (L / 64 / 2))
    return edge[:, None] * edge[None, :]


def _sim(lams, width, device, reuse, prec="c128", layers=1, **kw):
    lam = torch.as_tensor(lams, dtype=torch.float64, device=device)
    sim = solwa.rcwa(
        freq=1.0 / lam, order=[3, 3], L=[L, L], device=device, **PREC[prec][0], **kw
    )
    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=2.25)
    sim.set_incident_angle(inc_ang=0.0, azi_ang=0.0)
    eps = _eps(lam)[..., None, None] if lam.dim() else _eps(lam)
    fill = _fill(width, device)
    for k in range(layers):
        eps_k = 2.25 + (eps - 2.25) * fill
        reuse_k = "default" if reuse is True else reuse
        sim.add_layer(thickness=120.0 + 30.0 * k, eps=eps_k, spectral_reuse=reuse_k)
    sim.solve_global_smatrix()
    return sim


def _S(sim):
    return torch.stack([sim.S_parameters(orders=[0, 0], polarization=p) for p in POLS])


def _family(device, dtype=torch.complex128, B=6, n=40):
    gen = torch.Generator(device=device).manual_seed(3)
    A0 = torch.randn(n, n, dtype=torch.complex128, device=device, generator=gen)
    A1 = torch.randn(n, n, dtype=torch.complex128, device=device, generator=gen)
    t = torch.arange(B, dtype=torch.float64, device=device) * 1e-3
    return (A0 + t[:, None, None] * A1).to(dtype)


@pytest.mark.parametrize("dtype", [torch.complex128, torch.complex64])
def test_reuse_eig_on_non_normal_family(dtype, device):
    A = _family(device, dtype)
    mu, V, n_eig = reuse_eig(A)
    assert n_eig < A.shape[0]
    ref = torch.linalg.eigvals(A.to(torch.complex128))
    tol = 1e-10 if dtype == torch.complex128 else 1e-3
    for k in range(A.shape[0]):
        a, b = mu[k].cpu().numpy(), ref[k].cpu().numpy()
        row, col = linear_sum_assignment(np.abs(a[:, None] - b[None, :]))
        assert np.abs(a[row] - b[col]).max() < tol * np.abs(b).max()


def test_refine_rejects_a_wrong_inverse(device):
    A = _family(device, B=1)
    V = torch.linalg.eig(A)[1]
    cfg = SpectralReuse(max_iter=2).resolve(A.dtype)
    *_, ok = refine(A, V.clone(), torch.zeros_like(V), cfg)
    assert not bool(ok[0])


@pytest.mark.parametrize("prec", list(PREC))
def test_matches_regular_solve(prec, device):
    ref = _S(_sim(SMOOTH, 300.0, device, False, prec, layers=2))
    sim = _sim(SMOOTH, 300.0, device, True, prec, layers=2)
    assert (_S(sim) - ref).abs().max() < PREC[prec][1]
    assert all(n < len(SMOOTH) / 2 for n in sim.spectral_reuse_eigs)


def test_opt_in_per_layer_and_global_default(device):
    lam = torch.tensor(SMOOTH, dtype=torch.float64, device=device)
    sim = solwa.rcwa(
        freq=1 / lam,
        order=[2, 2],
        L=[L, L],
        device=device,
        dtype=torch.complex128,
        spectral_reuse="default",
    )
    sim.set_incident_angle(inc_ang=0.0, azi_ang=0.0)
    fill = _fill(300.0, device)
    sim.add_layer(thickness=100.0, eps=2.0)
    sim.add_layer(thickness=100.0, eps=1 + fill)
    sim.add_layer(thickness=100.0, eps=1 + fill, spectral_reuse=False)
    sim.add_layer(thickness=100.0, eps=1 + fill, spectral_reuse=SpectralReuse(chain=4))
    assert sim.spectral_reuse_eigs[0] is None and sim.spectral_reuse_eigs[2] is None
    assert sim.spectral_reuse_eigs[1] == 1 and sim.spectral_reuse_eigs[3] == 2


def test_large_steps_and_scalar_frequency(device):
    lams = [450.0, 800.0, 470.0, 900.0, 520.0]
    ref = _S(_sim(lams, 300.0, device, False))
    assert (_S(_sim(lams, 300.0, device, True)) - ref).abs().max() < 1e-10
    ref = _S(_sim(520.0, 300.0, device, False))
    assert torch.equal(_S(_sim(520.0, 300.0, device, True)), ref)


def test_fallback_raise(device):
    with pytest.raises(RuntimeError, match="refinement failed"):
        _sim(SMOOTH, 300.0, device, SpectralReuse(tol=0.0, fallback="raise"))
    for bad in (True, "yes"):
        with pytest.raises(TypeError):
            SpectralReuse.from_arg(bad)


@pytest.mark.parametrize("prec", ["c128", "c64"])
def test_gradient_matches_regular_backward(prec, device):
    grads = []
    for reuse in (False, True):
        width = torch.tensor(300.0, dtype=torch.float64, device=device)
        width.requires_grad_()
        S = _S(_sim(SMOOTH, width, device, reuse, prec))
        (S[:2].abs() ** 2).sum().backward()
        grads.append(width.grad.item())
    assert np.isfinite(grads).all()
    tol = 1e-8 if prec == "c128" else 1e-3
    assert abs(grads[1] - grads[0]) <= tol * abs(grads[0])
