import numpy as np
import matplotlib.pyplot as plt

lambda_B = 1550e-9
neff = 3.605
N_periods = 50
kappaL = 1.5
fmin = 0.92
fmax = 1.08
gmin = 0.0
gmax = 6.0
nf = 321
ng = 241
levels = [0.01, 0.1, 1, 10, 100, 1000, 10000]

Lambda = lambda_B / (2.0 * neff)
L_ref = N_periods * Lambda
kappa = kappaL / L_ref
delta_n = kappa * lambda_B / 2.0
n1 = neff + 0.5 * delta_n
n2 = neff - 0.5 * delta_n
half = 0.5 * Lambda

n_list = []

def add_periods(m):
    for _ in range(m):
        n_list.extend([n1, n2])

def add_defects(m):
    for _ in range(m):
        n_list.append(neff)

add_periods(14)
add_defects(2)
add_periods(2)
add_defects(2)
add_periods(1)
add_defects(5)
add_periods(1)
add_defects(2)
add_periods(2)
add_defects(2)
add_periods(4)
add_defects(3)
add_periods(1)
add_defects(2)
add_periods(1)
add_defects(2)
add_periods(14)

n_segments = np.array(n_list, dtype=float)
d_segments = np.full(n_segments.shape, half, dtype=float)
interfaces = [(1.0 / (2.0 * neff)) * np.array([[neff + n_segments[0], neff - n_segments[0]], [neff - n_segments[0], neff + n_segments[0]]], dtype=complex)]
for j in range(len(n_segments) - 1):
    na = n_segments[j]
    nb = n_segments[j + 1]
    interfaces.append((1.0 / (2.0 * na)) * np.array([[na + nb, na - nb], [na - nb, na + nb]], dtype=complex))
na = n_segments[-1]
nb = neff
interfaces.append((1.0 / (2.0 * na)) * np.array([[na + nb, na - nb], [na - nb, na + nb]], dtype=complex))


def reflectivity(fr, gL):
    lam = lambda_B / fr
    L = d_segments.sum()
    g = gL / L
    nprop = neff + 1j * g * lam / (4.0 * np.pi)
    phi = 2.0 * np.pi * nprop * half / lam
    P = np.array([[np.exp(1j * phi), 0.0], [0.0, np.exp(-1j * phi)]], dtype=complex)
    M = interfaces[0].copy()
    for j in range(len(n_segments)):
        M = M @ P @ interfaces[j + 1]
    r = M[0, 1] / M[0, 0]
    return np.abs(r) ** 2


f = np.linspace(fmin, fmax, nf)
gL = np.linspace(gmin, gmax, ng)
R = np.empty((ng, nf), dtype=float)
for iy, gy in enumerate(gL):
    for ix, fx in enumerate(f):
        R[iy, ix] = reflectivity(fx, gy)

fig, ax = plt.subplots(figsize=(5.2, 4.0))
ax.set_facecolor('0.85')
cs = ax.contour(f, gL, R, levels=levels, colors='k', linewidths=0.6)
ax.clabel(cs, inline=True, fontsize=9, fmt={v: f'{v:g}' for v in levels})
ax.set_xlim(fmin, fmax)
ax.set_ylim(gmin, gmax)
ax.set_xticks(np.arange(0.92, 1.081, 0.02))
ax.set_yticks(np.arange(0.0, 6.1, 1.0))
ax.set_xlabel(r'Frequency ($f/f_B$)')
ax.set_ylabel(r'Gain ($gL$)')
plt.tight_layout()
plt.show()
