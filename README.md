```bash

import numpy as np
import matplotlib.pyplot as plt

methods = ["quail", "sobol", "historical"]

# one row per probability: [p, Q_quail, Q_sobol, Q_hist, f_quail, f_sobol, f_hist]
data = np.array([
    # [0.001, ...],
    # [0.01,  ...],
    # [0.05,  ...],
    # ...
    # [0.95,  Q_quail, Q_sobol, Q_hist, 4.47443657710028e-6, 6.01435869464828e-6, 2.37953060932274e-6],
    [0.99,  876395.766377315, 858112.17351904,  903328.686098461, 2.39686469343146e-7, 1.79907385436381e-6, 4.31879112178335e-7],
    [0.999, 948514.534772199, 868476.839530051, 1020756.30517162, 1.82054370984275e-7, 2.70714050333677e-7, 1.8815224041236e-8],
])

p = data[:, 0]
p_zoom = 0.05                     # zoom window: p <= p_zoom
tail = p <= p_zoom

fig, (ax, ax_zoom) = plt.subplots(1, 2, figsize=(12, 4.5))
for a in (ax, ax_zoom):
    for i, m in enumerate(methods):
        Q, f = data[:, 1 + i], data[:, 4 + i]
        a.plot(Q, f, "o-", color=f"C{i}", label=m)            # reported f(Q(p))
        a.plot(Q, np.gradient(p, Q), "--", color=f"C{i}")     # dp/dQ check
    a.set_yscale("log")
    a.set_xlabel("x = Q(p)")
    a.set_ylabel("f(x)")
ax.legend()
ax.set_title("Full range")

lo, hi = data[tail, 1:4].min(), data[tail, 1:4].max()
pad = 0.05 * (hi - lo)
ax_zoom.set_xlim(lo - pad, hi + pad)
ax_zoom.set_ylim(data[tail, 4:7].min() / 2, data[tail, 4:7].max() * 2)
ax_zoom.set_title(f"Left tail (p ≤ {p_zoom})")

plt.tight_layout()
plt.show()

```
