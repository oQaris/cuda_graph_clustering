# Численная проверка теоремы 7 (k = 2): перекос после синхронного раунда против оценки леммы 9, число устойчивых
# неправильных вершин против оценки леммы 7 и точное восстановление «раунд + наискорейший спуск».
import numpy as np

from sync_rounds import hybrid
from order_compare import planted

rng = np.random.default_rng(5)
for n, eps in [(2000, 0.2), (2000, 0.1), (2000, 0.05), (4000, 0.05), (4000, 0.03)]:
    adj, block = planted(n, 2, eps * np.sqrt(n), 300 + n)
    tau = np.where(block == 0, 1, -1)
    xi = tau[:, None] * tau[None, :] * (2 * adj - 1)
    np.fill_diagonal(xi, 0)
    zeta = xi - 2 * eps
    np.fill_diagonal(zeta, 0)
    znorm = np.abs(np.linalg.eigvalsh(zeta.astype(float))).max()
    exact, m1s, band_ok = 0, [], True
    for _ in range(10):
        s0 = rng.choice([-1, 1], n)
        m = xi @ s0
        s1 = np.where(m != 0, np.sign(m), s0)
        m1s.append(abs(s1.sum()) / max(1, abs(s0.sum())))
        # лемма 7 на s1: устойчивые неправильные
        sg = s1 if s1.sum() > 0 else -s1
        M = sg.sum()
        f = xi @ sg
        stable_wrong = int(np.sum((sg == -1) & (f <= 0)))
        unstable_right = int(np.sum((sg == 1) & (f < 0)))
        band_ok &= stable_wrong <= znorm ** 2 * n / (4 * eps ** 2 * M ** 2) + 1e-9
        band_ok &= unstable_right <= znorm ** 2 * n / (eps ** 2 * M ** 2) + 1e-9
        lab = hybrid(adj, 2, rng, 1)
        exact += int(np.all(lab == block) or np.all(lab == 1 - block))
    print(f"n={n} eps={eps}: ||Z||/sqrt(n)={znorm / np.sqrt(n):.2f}, |M1|/|M0| median {np.median(m1s):.1f} "
          f"(оценка порядка eps*sqrt(n)*1.6 = {1.6 * eps * np.sqrt(n):.1f}), лемма 7 соблюдена: {band_ok}, "
          f"точно восстановлено {exact}/10")
