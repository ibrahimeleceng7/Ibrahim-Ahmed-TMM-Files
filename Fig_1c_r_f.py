import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

lambda_B = 1550e-9
neff = 3.605

kappaLg = 8.0
gLg = 2.0

fmin, fmax = 0.95, 1.05
nf = 501

sequence = [
    1, 2, 1, 6, 5, 4, 3, 2, 4, 7, 2, 2, 3, 2, 2, 12, 3, 2, 1, 6,
    2, 1, 3, 2, 5, 3, 2, 2, 2, 5, 6, 3, 4, 2, 2, 9, 2, 1, 2, 2,
    2, 13, 2, 2, 1, 6, 8, 2, 6, 4, 0, 0, 1
]

Lambda = lambda_B / (2.0 * neff)
half = 0.5 * Lambda

cells = []
for i, m in enumerate(sequence):
    for _ in range(m):
        cells.extend([1, 0])
    if i < len(sequence) - 1:
        cells.append(1)

cells = np.array(cells, dtype=int)
N_half = len(cells)
Lg = N_half * half

f = np.linspace(fmin, fmax, nf)
lam = lambda_B / f


def interface_matrix(na, nb):
    return (1.0 / (2.0 * na)) * np.array(
        [[na + nb, na - nb],
         [na - nb, na + nb]],
        dtype=complex
    )


kappa = kappaLg / Lg
delta_n = kappa * lambda_B / 2.0

n_high = neff + 0.5 * delta_n
n_low = neff - 0.5 * delta_n
n_segments = np.where(cells == 1, n_high, n_low).astype(float)

interfaces = [interface_matrix(neff, n_segments[0])]
for j in range(len(n_segments) - 1):
    interfaces.append(interface_matrix(n_segments[j], n_segments[j + 1]))
interfaces.append(interface_matrix(n_segments[-1], neff))
interfaces = np.array(interfaces, dtype=complex)


def reflectivity_spectrum():
    g = gLg / Lg

    nprop = neff + 1j * g * lam / (4.0 * np.pi)
    phi = 2.0 * np.pi * nprop * half / lam

    ep = np.exp(1j * phi)
    em = np.exp(-1j * phi)

    M11 = np.full_like(f, interfaces[0, 0, 0], dtype=complex)
    M12 = np.full_like(f, interfaces[0, 0, 1], dtype=complex)
    M21 = np.full_like(f, interfaces[0, 1, 0], dtype=complex)
    M22 = np.full_like(f, interfaces[0, 1, 1], dtype=complex)

    for j in range(len(n_segments)):
        T11 = M11 * ep
        T12 = M12 * em
        T21 = M21 * ep
        T22 = M22 * em

        a = interfaces[j + 1, 0, 0]
        b = interfaces[j + 1, 0, 1]
        c = interfaces[j + 1, 1, 0]
        d = interfaces[j + 1, 1, 1]

        M11 = T11 * a + T12 * c
        M12 = T11 * b + T12 * d
        M21 = T21 * a + T22 * c
        M22 = T21 * b + T22 * d

    r = M21 / M11
    return np.abs(r) ** 2


R = reflectivity_spectrum()

fig, ax = plt.subplots(figsize=(7.0, 3.2))

ax.plot(f, R, color="k", linewidth=2.0, label=rf"$gL_g = {gLg:g}$")

ax.set_yscale("log")
ax.set_xlim(fmin, fmax)
ax.set_ylim(1, 150)

ax.set_xticks(np.arange(0.96, 1.041, 0.02))
ax.set_yticks([1, 10, 100])
ax.yaxis.set_major_formatter(ScalarFormatter())

ax.set_xlabel(r"Frequency ($f/f_B$)", fontsize=18)
ax.set_ylabel(r"$R(f_g)$", fontsize=18)

ax.legend(frameon=False, fontsize=16, loc="upper right")

ax.tick_params(axis="both", which="major", labelsize=14, width=1.8, length=6)
ax.tick_params(axis="both", which="minor", width=1.2, length=3)

for spine in ax.spines.values():
    spine.set_linewidth(1.8)

plt.tight_layout()
plt.show()