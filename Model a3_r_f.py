import numpy as np
import matplotlib.pyplot as plt

lambda_B = 1550e-9
neff = 3.605
Lambda = lambda_B / (2 * neff)
N_ref = 50
Lg_ref = N_ref * Lambda
kappaLg = 3.0
kappa = kappaLg / Lg_ref
delta_n = kappa * lambda_B / 2
n1 = neff + delta_n / 2
n2 = neff - delta_n / 2
d1 = Lambda / 2
d2 = Lambda / 2
n_in = neff
n_out = neff
gL = 0.0

n_layers_real = []
d_layers = []

def add_grating_periods(N):
    for _ in range(N):
        n_layers_real.append(n1)
        d_layers.append(d1)
        n_layers_real.append(n2)
        d_layers.append(d2)

def add_defects(m):
    for _ in range(m):
        n_layers_real.append(neff)
        d_layers.append(Lambda / 2)

add_grating_periods(14)
add_defects(2)
add_grating_periods(2)
add_defects(2)
add_grating_periods(1)
add_defects(5)
add_grating_periods(1)
add_defects(2)
add_grating_periods(2)
add_defects(2)
add_grating_periods(4)
add_defects(3)
add_grating_periods(1)
add_defects(2)
add_grating_periods(1)
add_defects(2)
add_grating_periods(14)

n_layers_real = np.array(n_layers_real)
d_layers = np.array(d_layers)
Lg = np.sum(d_layers)
g_modal = gL / Lg

def tmm_R(lambda0, n_in, n_out, n_layers, d_layers):
    k0 = 2 * np.pi / lambda0
    n_all = np.concatenate(([n_in], n_layers, [n_out]))
    N = len(n_layers)
    M = np.eye(2, dtype=complex)
    for j in range(N):
        na = n_all[j]
        nb = n_all[j + 1]
        nc = n_all[j + 2]
        d = d_layers[j]
        S_bc = (1.0 / (2.0 * nb)) * np.array([[nb + nc, nb - nc],
                                              [nb - nc, nb + nc]], dtype=complex)
        theta_b = k0 * nb * d
        P_b = np.array([[np.exp(1j * theta_b), 0.0],
                        [0.0, np.exp(-1j * theta_b)]], dtype=complex)
        S_ab = (1.0 / (2.0 * na)) * np.array([[na + nb, na - nb],
                                              [na - nb, na + nb]], dtype=complex)
        M_layer = S_ab @ P_b @ S_bc
        M = M @ M_layer
    M11 = M[0, 0]
    M21 = M[1, 0]
    r = M21 / M11
    R = np.abs(r) ** 2
    return R

lambda_min = 0.9 * lambda_B
lambda_max = 1.1 * lambda_B
N_lambda = 2001
lambda_vec = np.linspace(lambda_min, lambda_max, N_lambda)
R_vec = np.zeros(N_lambda)
for i, lambda0 in enumerate(lambda_vec):
    n_layers = n_layers_real - 1j * g_modal * lambda0 / (4 * np.pi)
    n_in_c = n_in - 1j * g_modal * lambda0 / (4 * np.pi)
    n_out_c = n_out - 1j * g_modal * lambda0 / (4 * np.pi)
    R_vec[i] = tmm_R(lambda0, n_in_c, n_out_c, n_layers, d_layers)

plt.figure()
plt.plot(lambda_vec * 1e9, R_vec)
plt.xlabel("Wavelength (nm)")
plt.ylabel("Reflectivity R = |r|^2")
plt.title("Model a3: aperiodic lattice (gL = 0.0, κL_g = 3.0)")
plt.grid(True)
plt.show()