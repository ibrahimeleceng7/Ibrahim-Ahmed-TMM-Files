import numpy as np
import matplotlib.pyplot as plt

lambda_B = 1550e-9
neff = 3.605
Lambda = lambda_B / (2 * neff)
N_periods = 50
Lg = N_periods * Lambda
kappaLg = 3.0
kappa = kappaLg / Lg
delta_n = kappa * lambda_B / 2
n1 = neff + delta_n / 2
n2 = neff - delta_n / 2
d1 = Lambda / 2
d2 = Lambda / 2
n_in = neff
n_out = neff
gL = 0.0
g_modal = gL / Lg

num_layers = 2 * N_periods
n_layers_real = np.zeros(num_layers)
d_layers = np.zeros(num_layers)
for k in range(N_periods):
    idx = 2 * k
    n_layers_real[idx] = n1
    n_layers_real[idx + 1] = n2
    d_layers[idx] = d1
    d_layers[idx + 1] = d2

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
plt.title("Model a1: uniform DFB (gL = 0.0, κL_g = 3.0)")
plt.grid(True)
plt.show()
