import numpy as np
import matplotlib.pyplot as plt

lambda_B = 1550e-9
neff = 3.605
gL = 2.0

fmin, fmax = 0.95, 1.05
nf = 401

kLmin, kLmax = 0.0, 20.0
nk = 241

levels = [1e-2, 1e-1, 1, 10, 100, 1000, 10000]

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
kL_values = np.linspace(kLmin, kLmax, nk)
lam = lambda_B / f


def interface_matrix(na, nb):
    return (1.0 / (2.0 * na)) * np.array(
        [[na + nb, na - nb],
         [na - nb, na + nb]], dtype=complex
    )


def reflectivity_row(kL_value):
    kappa = kL_value / Lg
    delta_n = kappa * lambda_B / 2.0

    n_high = neff + 0.5 * delta_n
    n_low = neff - 0.5 * delta_n
    n_segments = np.where(cells == 1, n_high, n_low).astype(float)

    interfaces = [interface_matrix(neff, n_segments[0])]
    for j in range(len(n_segments) - 1):
        interfaces.append(interface_matrix(n_segments[j], n_segments[j + 1]))
    interfaces.append(interface_matrix(n_segments[-1], neff))
    interfaces = np.array(interfaces, dtype=complex)

    g = gL / Lg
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


R = np.array([reflectivity_row(kL) for kL in kL_values])

fig, ax = plt.subplots(figsize=(10.8, 4.8))
ax.set_facecolor('0.85')
cs = ax.contour(
    f,
    kL_values,
    R,
    levels=levels,
    colors='k',
    linewidths=0.8,
)
ax.clabel(cs, inline=True, fontsize=8, fmt={v: f"{v:g}" for v in levels})

ax.set_xlim(fmin, fmax)
ax.set_ylim(kLmin, kLmax)
ax.set_xticks(np.arange(0.96, 1.051, 0.02))
ax.set_yticks(np.arange(0.0, 20.1, 2.0))
ax.set_xlabel(r"Frequency ($f/f_B$)", fontsize=14)
ax.set_ylabel(r"$\kappa L_g$", fontsize=14)
ax.text(
    0.952,
    9.0,
    rf"$gL_g = {gL:g}$",
    fontsize=18,
    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
)

plt.tight_layout()
plt.show()