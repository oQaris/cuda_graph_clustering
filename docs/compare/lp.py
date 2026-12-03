# ЛП-релаксация ЦЛП из рукописи с усилением. x_uv = 1, если u и v в разных кластерах. Ограничения ЦЛП: треугольники
# x_uw ≤ x_uv + x_vw и для любых k + 1 вершин Σ x ≤ C(k + 1, 2) − 1 (две из них в одном кластере). Это частный случай
# неравенства Σ_{пары в S} (1 − x) ≥ B_k(|S|) при |S| = k + 1; усиление добавляет его для S = V и для всех множеств U
# оценки через подмножество вершин (Peel в docs/compare/bounds.cpp), и тогда ЛП не слабее этой оценки. Ограничения
# добавляются лениво: треугольники как в docs/theory/lower_bounds.relax, (k + 1)-множества точным перебором, строки U
# проверкой всех n. Строки с запасом между раундами убираются. При застое, когда оценка не растёт STALL_ROUNDS раундов
# и нарушенных треугольников меньше cap, точка ЛП блуждает по большой грани оптимума: тогда в ЛП добавляются все
# треугольники, и строки больше не убираются.
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'theory'))
from lower_bounds import build, separate  # noqa: E402

SETS_LIMIT = 5_000_000  # пределы перебора (k + 1)-множеств: множеств на уровне, пар на последнем шаге, найденных
PAIRS_LIMIT = 500_000_000
FOUND_LIMIT = 1_000_000
CHUNK = 50_000
PAIR_CHUNK = 2_000_000
DEFICITS = (0.25, 0.5, 0.75, 1.0)  # пороги дефицита (k + 1)-множеств по возрастанию
STALL_ROUNDS = 3  # раундов без роста оценки до перехода к полному набору треугольников


def min_pairs(s, k):
    if s <= k:
        return 0
    q, r = divmod(s, k)
    return (k - r) * q * (q - 1) // 2 + r * (q + 1) * q // 2


def peel_order(a):
    # Порядок снятия вершин, как в Peel (docs/compare/bounds.cpp): из G[U] снимается вершина наибольшей степени, при
    # равенстве — с меньшим номером. U_i — вершины без первых i снятых.
    deg = a.sum(axis=1, dtype=np.int64)
    alive = np.ones(len(a), bool)
    order = np.empty(len(a), dtype=np.int64)
    for i in range(len(a)):
        v = int(np.argmax(np.where(alive, deg, -1)))
        order[i], alive[v] = v, False
        deg -= a[v]
    return order


def subset_rows(a, k):
    # Строки Σ_{пары в U_i} x ≤ C(|U_i|, 2) − B_k(|U_i|), i = 0 и все i с |U_i| > k, и значения B_k(|U_i|) − e(U_i).
    n = len(a)
    rank = np.empty(n, dtype=np.int64)
    rank[peel_order(a)] = np.arange(n)
    iu = np.triu_indices(n, 1)
    last = np.minimum(rank[iu[0]], rank[iu[1]])  # пара лежит в U_i при i ≤ last
    edge = a[iu] == 1
    rows, rhs, val = [], [], []
    for i in range(max(n - k, 1)):
        inside = last >= i
        s = n - i
        rows.append(np.nonzero(inside)[0])
        rhs.append(s * (s - 1) // 2 - min_pairs(s, k))
        val.append(min_pairs(s, k) - int((inside & edge).sum()))
    ri = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
    amat = sp.csr_matrix((np.ones(len(ri)), (ri, np.concatenate(rows))), shape=(len(rows), len(iu[0])))
    return amat, np.array(rhs, float), np.array(val)


def smallest_right(e, r):
    # Для каждого столбца v — сумма r наименьших e[:, w] по w > v (inf, если таких столбцов меньше r).
    if r == 0:
        return 0.0
    out = np.empty_like(e)
    best = np.full((len(e), r), np.inf)
    for v in range(e.shape[1] - 1, -1, -1):
        out[:, v] = best.sum(axis=1)
        col = e[:, v].copy()
        for j in range(r):  # вставка столбца в упорядоченные r наименьших
            low = np.minimum(best[:, j], col)
            col = np.maximum(best[:, j], col)
            best[:, j] = low
    return out


def gaps_to_all(gap, s):
    # e[i, w] = Σ_{u ∈ s[i]} (1 − x_uw) для w правее последней вершины s[i], иначе inf.
    e = gap[s[:, 0]].copy()
    for j in range(1, s.shape[1]):
        e += gap[s[:, j]]
    e[np.arange(len(gap))[None, :] <= s[:, -1:]] = np.inf
    return e


def violated_sets(xm, k, thr, limit=SETS_LIMIT):
    # (k + 1)-множества с дефицитом Σ_{пары} (1 − x) < thr, их дефициты по возрастанию и признак полноты: все, если их
    # не больше FOUND_LIMIT, иначе первые найденные; None, если перебор вышел за пределы раньше. Вершины добавляются по
    # возрастанию номера, и S + v отбрасывается, если его дефицит вместе с k − |S| наименьшими
    # e[w] = Σ_{u ∈ S} (1 − x_uw) по w > v не меньше thr. Множества из k − 1 вершин в случайном порядке дополняются
    # парой.
    n = len(xm)
    gap = np.clip(1.0 - xm, 0.0, None)
    np.fill_diagonal(gap, np.inf)
    flat = gap.ravel()
    sets, defs = np.arange(n)[:, None], np.zeros(n)
    for size in range(1, k - 1):
        out_s, out_d, total = [], [], 0
        for lo in range(0, len(sets), CHUNK):
            s = sets[lo:lo + CHUNK]
            e = gaps_to_all(gap, s)
            add = defs[lo:lo + CHUNK, None] + e
            r, v = np.nonzero(add + smallest_right(e, k - size) < thr)
            total += len(r)
            if total > limit:
                return None
            out_s.append(np.concatenate([s[r], v[:, None]], axis=1))
            out_d.append(add[r, v])
        sets = np.concatenate(out_s) if out_s else np.zeros((0, size + 1), dtype=np.int64)
        defs = np.concatenate(out_d) if out_d else np.zeros(0)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(sets))  # при неполном переборе найденные множества разбросаны по вершинам
    sets, defs = sets[order], defs[order]
    out_s, out_d, found, pairs, complete = [], [], 0, 0, True
    for lo in range(0, len(sets), CHUNK):
        if found > FOUND_LIMIT:
            break
        s, d = sets[lo:lo + CHUNK], defs[lo:lo + CHUNK]
        add = d[:, None] + gaps_to_all(gap, s)
        r, v = np.nonzero(add < thr)  # кандидаты S + v
        val = add[r, v]  # дефицит S + v
        order = np.lexsort((val, r))  # в строке по возрастанию дефицита
        r, v, val = r[order], v[order], val[order]
        # Пара v, w годна, только если D + e[v] + e[w] < thr. В строке, упорядоченной по e, такие w идут подряд сразу
        # за v; граница берётся с запасом 1e-9 на округление ключа, лишние пары отсеет точная проверка.
        key = 4.0 * r + val
        bound = np.searchsorted(key, 4.0 * r + (thr + d[r] - val) + 1e-9, side='left')
        after = np.maximum(bound - 1 - np.arange(len(r)), 0)
        pairs += int(after.sum())
        if pairs > PAIRS_LIMIT:
            if found:
                complete = False
                break
            return None
        ends = np.cumsum(after)
        start = 0
        while start < len(r) and found <= FOUND_LIMIT:
            stop = max(int(np.searchsorted(ends, ends[start] - after[start] + PAIR_CHUNK, side='right')), start + 1)
            cnt = after[start:stop]
            first = np.repeat(np.arange(start, stop), cnt)
            second = first + 1 + np.arange(len(first)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
            # дефицит S + v + w = (D + e[v]) + (D + e[w]) − D + (1 − x_vw)
            tot = val[first] + val[second] - d[r[first]] + flat[v[first] * n + v[second]]
            keep = tot < thr
            found += int(keep.sum())
            p, q = v[first[keep]], v[second[keep]]
            out_s.append(np.concatenate([s[r[first[keep]]], np.minimum(p, q)[:, None], np.maximum(p, q)[:, None]],
                                        axis=1))
            out_d.append(tot[keep])
            start = stop
    sets = np.concatenate(out_s) if out_s else np.zeros((0, k + 1), dtype=np.int64)
    defs = np.concatenate(out_d) if out_d else np.zeros(0)
    # Равные дефициты в случайном порядке, иначе первые cap множеств сосредоточены на вершинах с малыми номерами.
    order = np.lexsort((rng.random(len(defs)), defs))
    return sets[order], defs[order], complete and found <= FOUND_LIMIT


def most_violated(xm, k, tol, cap, start=0):
    # (результат violated_sets, номер порога): порог дефицита растёт по DEFICITS от номера start до 1 − tol, пока
    # найдено меньше cap нарушенных (k + 1)-множеств. None, если перебор вышел за пределы раньше, чем нашлось хоть одно.
    best = None
    for i in range(start, len(DEFICITS)):
        got = violated_sets(xm, k, min(DEFICITS[i], 1.0 - tol))
        if got is None:
            if best is None and start > 0:
                return most_violated(xm, k, tol, cap)
            return (best, i - 1) if best is not None and len(best[0]) else None
        best = got
        if len(got[0]) >= cap:
            return got, i
    return best, len(DEFICITS) - 1


def solve(c, amat, b, left):
    # Внутренняя точка с кроссовером; двойственный симплекс, только если она отказала не по лимиту времени.
    t0 = time.time()
    res = linprog(c, A_ub=amat, b_ub=b, bounds=(0, 1), method='highs-ipm', options={'time_limit': max(left, 1.0)})
    if res.status not in (0, 1) or (res.status == 0 and res.x is None):
        left -= time.time() - t0
        res = linprog(c, A_ub=amat, b_ub=b, bounds=(0, 1), method='highs-ds', options={'time_limit': max(left, 1.0)})
    return res


def dual_bound(c, amat, b, mu):
    # При Ax ≤ b, 0 ≤ x ≤ 1 и любых μ ≤ 0 верно c·x ≥ μ·b + Σ_j min(0, (c − Aᵀμ)_j), поэтому оценка не зависит от
    # точности решателя; при оптимальных μ она равна оптимуму ЛП.
    mu = np.minimum(mu, 0.0)
    return float(mu @ b + np.minimum(0.0, c - amat.T @ mu).sum())


def relax(a, k, strong, rounds=1000, cap=4000, time_limit=300, tol=1e-7):
    # (значение, статус, строк в последней решённой ЛП, секунд); значение — лучшая двойственная оценка решённых ЛП из
    # верных неравенств. При статусе ok в точке последней ЛП нет нарушенных треугольников, (k + 1)-множеств и (при
    # strong) строк U, и значение равно оптимуму полной релаксации; иначе time, rounds, solver (отказ решателя) или sep
    # (перебор вышел за пределы).
    n = len(a)
    iu = np.triu_indices(n, 1)
    pid = np.zeros((n, n), dtype=np.int64)
    pid[iu] = np.arange(len(iu[0]))
    pid = pid + pid.T
    edge = a[iu] == 1
    c = np.where(edge, 1.0, -1.0)
    const = int((~edge).sum())
    pairs = len(c)
    fixed_a, fixed_b, fixed = sp.csr_matrix((0, pairs)), np.zeros(0), set()
    if strong:
        # Строки V и U с наибольшей оценкой B_k(|U|) − e(U) не убираются: каждая решённая ЛП не слабее этой оценки.
        sub_a, sub_b, sub_val = subset_rows(a, k)
        fixed = {0, int(np.argmax(sub_val))}
        fixed_a, fixed_b = sub_a[sorted(fixed)], sub_b[sorted(fixed)]

    def rows_of(new):
        # Строки U берутся из sub_a, остальные строит build; ключи переставляются в порядок строк.
        other, sub = [r for r in new if r[0] != 'sub'], [r for r in new if r[0] == 'sub']
        more, more_b = build(other, pid, k)
        idx = [r[1] for r in sub]
        return other + sub, sp.vstack([more] + ([sub_a[idx]] if sub else [])), \
            np.concatenate([more_b] + ([sub_b[idx]] if sub else []))

    keys, amat, b = [], sp.csr_matrix((0, pairs)), np.zeros(0)
    # Строку, которую убрали и снова добавили, больше не убирают, и цикл конечен.
    active, dropped, sticky = set(), set(), set()
    stall, eager = 0, False  # раундов подряд без роста оценки; все ли треугольники уже в ЛП
    t0 = time.time()
    status, value, x, size, start = 'rounds', None, (~edge).astype(float), 0, 0
    for _ in range(rounds):
        if keys or strong:
            full_a, full_b = sp.vstack([amat, fixed_a]).tocsr(), np.concatenate([b, fixed_b])
            res = solve(c, full_a, full_b, time_limit - (time.time() - t0))
            if res.status != 0 or res.x is None:  # прервана — остаётся прежнее значение
                status = 'time' if res.status == 1 else 'solver'
                break
            x, size = res.x, full_a.shape[0]
            bound = const + dual_bound(c, full_a, full_b, res.ineqlin.marginals)
            stall = stall + 1 if value is not None and bound <= value + 1e-9 * max(1.0, abs(value)) else 0
            value = bound if value is None else max(value, bound)
        xm = np.zeros((n, n))
        xm[iu] = x
        xm = xm + xm.T
        new = separate(xm, k, tol, cap)
        if strong:  # строки U проверяются все
            new += [('sub', int(i)) for i in np.nonzero(sub_a @ x - sub_b > tol)[0] if i not in fixed]
        complete = not 3 <= k < n  # при k = 2 separate отделяет тройки точно
        # Пока нарушенных треугольников не меньше cap, (k + 1)-множества ищет жадный поиск из separate.
        if 3 <= k < n and sum(r[0] == 'tri' for r in new) < cap:
            got = most_violated(xm, k, tol, cap, start)
            if got is not None:  # следующий раунд начнёт с того же порога: ниже нарушенных обычно уже нет
                (sets, _, done), start = got
                complete = done and start == len(DEFICITS) - 1
                new = [r for r in new if r[0] != 'clq'] + [('clq',) + tuple(map(int, q)) for q in sets[:cap]]
            elif not new:
                status = 'sep'
                break
        if not eager and stall >= STALL_ROUNDS and sum(r[0] == 'tri' for r in new) < cap:
            eager = True
            seen = set(new)
            new += [r for r in (('tri', u, w, v) for u in range(n) for w in range(u + 1, n) for v in range(n)
                                if v != u and v != w) if r not in seen]
        new = [r for r in new if r not in active]
        if not new:
            status = 'ok' if complete else 'sep'
            break
        if keys and not eager:
            keep = (b - amat @ x <= 1e-6) | np.fromiter((r in sticky for r in keys), bool, len(keys))
            dropped.update(r for r, kp in zip(keys, keep) if not kp)
            active.difference_update(r for r, kp in zip(keys, keep) if not kp)
            keys = [r for r, kp in zip(keys, keep) if kp]
            amat, b = amat[keep], b[keep]
        sticky.update(r for r in new if r in dropped)
        new, more, more_b = rows_of(new)
        keys += new
        active.update(new)
        amat, b = sp.vstack([amat, more]).tocsr(), np.concatenate([b, more_b])
        if time.time() - t0 > time_limit:
            status = 'time'
            break
    # Без решённой ЛП (граф уже кластерный или решатель отказал на первом шаге) остаётся тривиальная оценка 0.
    return (value if value is not None else 0.0), status, size, time.time() - t0
