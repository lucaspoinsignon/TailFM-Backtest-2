```bash

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

methods = ["quail", "sobol", "historical"]

# one row per probability: [p, Q_quail, Q_sobol, Q_hist, f_quail, f_sobol, f_hist]
data = np.array([
    # [0.001, ...],
    # ...
    [0.99,  876395.766377315, 858112.17351904,  903328.686098461, 2.39686469343146e-7, 1.79907385436381e-6, 4.31879112178335e-7],
    [0.999, 948514.534772199, 868476.839530051, 1020756.30517162, 1.82054370984275e-7, 2.70714050333677e-7, 1.8815224041236e-8],
])

p = data[:, 0]
t = np.log(p / (1 - p))                 # logit(p)
p_min = 1e-4                            # left-tail extrapolation down to p_min
p_zoom = 0.05                           # left-tail zoom: p <= p_zoom

T = np.log((1 - p_min) / p_min)
tt = np.linspace(-T, T, 4000)
u = 1 / (1 + np.exp(-tt))
inside = (tt >= t[0]) & (tt <= t[-1])   # within the data range
left = tt < t[0]                        # beyond the first probability
z = u <= p_zoom

fig, (ax, ax_zoom) = plt.subplots(1, 2, figsize=(12, 4.5))
lims = []
for i, m in enumerate(methods):
    Q, f = data[:, 1 + i], data[:, 4 + i]
    s = PchipInterpolator(t, Q)
    tc = np.clip(tt, t[0], t[-1])
    x = s(tc) + s(tc, 1) * (tt - tc)    # monotone spline in logit(p), linear beyond the data
    fx = u * (1 - u) / s(tc, 1)         # f(x) = p(1-p) / (dQ/dt)
    for a in (ax, ax_zoom):
        a.plot(x[inside], fx[inside], color=f"C{i}", label=m)
        a.plot(Q, f, "o", color=f"C{i}", ms=4)                        # reported PDFs
    ax_zoom.plot(x[left], fx[left], ":", color=f"C{i}")               # extrapolated left tail
    lims.append([x[z].min(), x[z].max(), fx[z].min(), fx[z].max()])

lims = np.array(lims)
ax.set_title("Density")
ax.legend()
ax_zoom.set_xlim(lims[:, 0].min(), lims[:, 1].max())
ax_zoom.set_ylim(lims[:, 2].min(), 2 * lims[:, 3].max())
ax_zoom.set_yscale("log")
ax_zoom.set_title(f"Left tail (p ≤ {p_zoom}), log scale")
for a in (ax, ax_zoom):
    a.set_xlabel("x")
    a.set_ylabel("f(x)")

plt.tight_layout()
plt.show()

```
