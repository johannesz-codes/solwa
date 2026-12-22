"""Example structure for benchmarks/bench.py: a generic thin-film cell.

Copy this file as the template for your own structures. A structure file is a
plain Python module with:

PERIOD      (required) lattice constants (Lx, Ly), same length unit as the wavelengths.
build(sim, wavelengths, params)
            (required) add input/output media, incidence and all layers to ``sim``
            (a ready ``solwa.rcwa``). ``wavelengths`` is a tensor: 1-D with one entry
            per wavelength in batched mode, 0-D in loop mode. Take device and real
            dtype from it. Do not call ``sim.solve_global_smatrix()``.
NAME        (optional) label in the results, default: file name.
LAM0        (optional) default first wavelength, default 600.
parameters(dtype, device)
            (optional, needed for --grad on) dict of tensors the gradient is taken
            with respect to; bench.py passes them to build() as ``params``.
objective(sim)
            (optional) scalar to differentiate, default: zeroth-order R + T for
            x-polarized light, summed over wavelengths.

Layers: air | Si3N4 ARC | a-Si:H with SiO2 holes | a-Si:H | ITO with a-Si:H pillars |
ITO | Ag. Two patterned and three homogeneous layers.
"""

from pathlib import Path

import numpy as np
import torch

import solwa

NAME = "example-cell"
PERIOD = (400.0, 400.0)  # nm. Above the wavelengths -> no vacuum Rayleigh anomaly
LAM0 = 600.0
NGRID = 256

_NK = np.loadtxt(
    Path(__file__).resolve().parents[2] / "example" / "Materials_data" / "aSiH.txt"
)


def eps_asi(lam):
    """a-Si:H from the table in example/Materials_data, linear interpolation."""
    lam_np = lam.detach().cpu().numpy()
    nk = np.interp(lam_np, _NK[:, 0], _NK[:, 1]) + 1j * np.interp(
        lam_np, _NK[:, 0], _NK[:, 2]
    )
    return torch.as_tensor(nk**2, device=lam.device)


def eps_ag(lam):
    """Silver, Drude model."""
    ev = 1239.84193 / lam
    return 3.7 - 9.0**2 / (ev * (ev + 0.02j))


def parameters(dtype, device):
    return {
        "r_front": torch.tensor(110.0, dtype=dtype, device=device),
        "r_rear": torch.tensor(90.0, dtype=dtype, device=device),
    }


def build(sim, wavelengths, params):
    lam = wavelengths
    geo = solwa.geometry(
        *PERIOD, NGRID, NGRID, edge_sharpness=50.0, dtype=lam.dtype, device=lam.device
    )
    si = eps_asi(lam)[..., None, None]  # broadcasts over the grid in both modes
    ito, sio2, sin = 1.9**2, 1.45**2, 2.0**2
    holes = geo.circle(params.get("r_front", 110.0), PERIOD[0] / 2, PERIOD[1] / 2)
    pillars = geo.circle(params.get("r_rear", 90.0), PERIOD[0] / 2, PERIOD[1] / 2)

    sim.add_input_layer(eps=1.0)
    sim.add_output_layer(eps=eps_ag(lam))
    sim.set_incident_angle(inc_ang=0.0, azi_ang=0.0)
    sim.add_layer(thickness=70.0, eps=sin)
    sim.add_layer(thickness=120.0, eps=si + (sio2 - si) * holes)
    sim.add_layer(thickness=250.0, eps=si[..., 0, 0])
    sim.add_layer(thickness=80.0, eps=ito + (si - ito) * pillars)
    sim.add_layer(thickness=60.0, eps=ito)
