"""Compute the native-only equilibrium and its rare-invader growth rate."""

import csv

import numpy as np

from independent_verification import DT, N, ROOT, model_geometry


def resident_and_growth(native_loss):
    mode, eigenvalues, half_heat, habitat, state = model_geometry(N)

    def heat(values, factor):
        return mode @ ((mode.T @ values @ mode)*factor) @ mode.T

    def native_reaction(u):
        return u*(2*habitat*(1-u)-native_loss)

    laplace_modes = eigenvalues[:, None] + eigenvalues[None, :]
    shift = 2.0
    inverse = 1/(shift - .1*laplace_modes)
    native = np.full_like(state[0], .72)
    for _ in range(120):
        native = heat(shift*native + native_reaction(native), inverse)
    lap = heat(native, laplace_modes)
    residual = np.max(np.abs(.1*lap + native_reaction(native)))
    if residual > 1e-8:
        raise RuntimeError("Native-only equilibrium residual is too large")
    potential = 1.5*habitat*(1-native)-.3
    local_half = np.exp(DT/2*potential)
    field = np.ones_like(native)
    for _ in range(round(100/DT)):
        next_field = local_half*heat(local_half*field, half_heat**2)
        multiplier = next_field.mean()
        field = next_field/multiplier
    next_field = local_half*heat(local_half*field, half_heat**2)
    if np.max(np.abs(next_field - multiplier*field)) > 1e-10:
        raise ValueError("Positive mode normalization failed")
    growth = np.log(multiplier)/DT
    return native, residual, growth


def main():
    native, residual, growth = resident_and_growth(.5)
    lower_bound = .3/np.pi**2
    if growth <= lower_bound:
        raise ValueError("Numerical invasion rate disagrees with the analytic lower bound")
    with (ROOT/"post_control_mechanism.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("native_equilibrium_min", "native_equilibrium_max", "equilibrium_residual",
                         "rare_invader_principal_growth", "analytic_lower_bound"))
        writer.writerow((native.min(), native.max(), residual, growth, lower_bound))
    print("Native equilibrium range:", native.min(), native.max(), "residual:", residual)
    print("Rare-invader growth rate:", growth, "analytic lower bound:", lower_bound)


if __name__ == "__main__":
    main()
