"""Numba kernel: Algorithm 1 of R. H. Taylor and S. Curtarolo,
"Derivative structure enumeration using toroidal necklaces" (2026).

Words have m letters (columns), each letter = the a entries of a column packed in base k.
SW = letterwise maps (track shifts x label exchanges), MU = reversal maps (inversion),
Rp = remaining point ops as site permutations, tested on finished words.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _rot_count(r, word, lab, m, a, k, Rp, SW, img, vsym, ISP, CM, LT, RW, SIG, FAST):
    """-1 if some reading of r.w is smaller than w, else how many readings equal w
    (= elements of r's coset that fix the structure)."""
    n = m * a
    if ISP[r]:
        # product form: column p -> CM[r, p], letter map LT[r]
        for p in range(m):
            vsym[CM[r, p]] = LT[r, word[p]]
    else:
        if FAST & 1:                     # no linked labels
            for f in range(n):
                img[Rp[r, f]] = lab[f]
        else:
            for f in range(n):
                img[Rp[r, f]] = SIG[r, lab[f]]
        for p in range(m):
            s = 0
            if FAST & 2:                 # every label allowed everywhere: letters in base k
                for t in range(a):
                    s = s * k + img[p * a + t]
            else:
                for t in range(a):
                    s += RW[t, img[p * a + t]]
            vsym[p] = s
    w0 = word[0]
    nsw = SW.shape[0]
    neq = 0
    for i in range(-1, nsw):  # -1 = identity map
        for p in range(m):
            x = vsym[p] if i < 0 else SW[i, vsym[p]]
            if x < w0:
                return -1
            if x == w0:
                eq = True
                for d in range(1, m):
                    y = vsym[(p + d) % m]
                    if i >= 0:
                        y = SW[i, y]
                    if y != word[d]:
                        if y < word[d]:
                            return -1
                        eq = False
                        break
                if eq:
                    neq += 1
    return neq


@njit(cache=True)
def torus_kernel(m, a, k, c, symcnt, SW, swtrans, Rp, cls_mask, counts,
                 store, out_words, out_cls, allowed, MU, ISP, CM, LT, gsz, degsum, want_deg, out_fix,
                 cls_ptr, cls_ops, DIG, RW, SIG, FAST):
    # MU: letter maps mu = pi o nu for the reversal-type operation (inversion),
    # shape (nmu, q); nmu = 0 disables reversal pruning.
    q = symcnt.shape[0]
    nmu = MU.shape[0]
    PEND = np.zeros(max(m * nmu, 1), dtype=np.int64)  # pending reversal starts, code = mu*(m+1)+j
    NP = np.zeros(m + 2, dtype=np.int64)
    n = m * a
    nsw = SW.shape[0]
    nr = Rp.shape[0]
    nc = cls_mask.shape[0]
    rem = c.copy()
    A = np.zeros(m + 1, dtype=np.int64)
    P = np.zeros(m + 2, dtype=np.int64)
    S = np.full(m + 2, -1, dtype=np.int64)
    W = max(nsw * m, 1)
    ACT = np.zeros((m + 1, W), dtype=np.int64)  # active (i, j) codes per depth
    NA = np.zeros(m + 1, dtype=np.int64)
    tmp = np.zeros(W, dtype=np.int64)
    word = np.empty(m, dtype=np.int64)
    lab = np.empty(n, dtype=np.int64)
    img = np.empty(n, dtype=np.int64)
    vsym = np.empty(m, dtype=np.int64)
    alive = np.zeros(nc, dtype=np.bool_)
    erow = np.zeros(max(nr, 1), dtype=np.int64)
    nstore = 0
    nodes = 0
    t = 1
    P[1] = 1
    while t >= 1:
        if t > m:
            if P[t] == m:  # Lyndon under C_m
                ok = True
                fix = 1
                for s_ in range(NA[m]):  # finish wrapped tails
                    code = ACT[m, s_]
                    i = code // m
                    j = code % m
                    res = 0
                    for s in range(1, j + 1):
                        x = SW[i, A[s]]
                        y = A[m - j + s]
                        if x != y:
                            res = -1 if x < y else 1
                            break
                    if res < 0 or (res == 0 and swtrans[i]):
                        ok = False
                        break
                    if res == 0:
                        fix += 1
                if ok:
                    for s_ in range(NP[m]):
                        code = PEND[s_]
                        mu = code // (m + 1)
                        j = code % (m + 1)
                        eqr = True
                        for ii in range(j + 1, m + 1):
                            x = MU[mu, A[m - (ii - j - 1)]]
                            y = A[ii]
                            if x != y:
                                eqr = False
                                if x < y:
                                    ok = False
                                break
                        if not ok:
                            break
                        if eqr:
                            fix += 1
                if ok:
                    for p in range(m):
                        word[p] = A[p + 1]
                        if FAST & 2:
                            s = A[p + 1]
                            for tt in range(a - 1, -1, -1):
                                lab[p * a + tt] = s % k
                                s //= k
                        else:
                            for tt in range(a):
                                lab[p * a + tt] = DIG[A[p + 1], tt]
                    for cl in range(nc):
                        alive[cl] = True
                    nalive = nc
                    for r in range(nr):
                        need = False
                        for cl in range(nc):
                            if alive[cl] and cls_mask[cl, r]:
                                need = True
                                break
                        if not need:
                            continue
                        e = _rot_count(r, word, lab, m, a, k, Rp, SW, img, vsym, ISP, CM, LT, RW, SIG, FAST)
                        if e >= 0:
                            erow[r] = e
                        else:
                            for cl in range(nc):
                                if cls_mask[cl, r] and alive[cl]:
                                    alive[cl] = False
                                    nalive -= 1
                            if nalive == 0:
                                break
                    for cl in range(nc):
                        if alive[cl]:
                            counts[cl] += 1
                            if want_deg or store:
                                f = fix
                                for jj in range(cls_ptr[cl], cls_ptr[cl + 1]):
                                    f += erow[cls_ops[jj]]
                                if want_deg:
                                    degsum[cl] += gsz[cl] // f
                            if store and nstore < out_words.shape[0]:
                                for p in range(m):
                                    out_words[nstore, p] = word[p]
                                out_cls[nstore] = cl
                                out_fix[nstore] = f
                                nstore += 1
            t -= 1
            continue
        nodes += 1
        lo = A[t - P[t]]
        if S[t] == -1:
            cand = lo
        else:
            for l in range(k):
                rem[l] += symcnt[S[t], l]
            cand = S[t] + 1
        chosen = -1
        na = 0
        while cand < q:
            ok = allowed[cand]  # site restrictions: letter must be allowed
            for l in range(k):
                if not ok:
                    break
                if symcnt[cand, l] > rem[l]:
                    ok = False
                    break
            if ok:
                na = 0
                # carried-over comparisons, then the ones starting at j = t-1
                for s_ in range(NA[t - 1] + nsw):
                    if s_ < NA[t - 1]:
                        code = ACT[t - 1, s_]
                    else:
                        code = (s_ - NA[t - 1]) * m + (t - 1)
                    i = code // m
                    j = code % m
                    x = SW[i, cand]
                    y = cand if j == 0 else A[t - j]
                    if x < y:
                        ok = False
                        break
                    if x == y:
                        tmp[na] = code
                        na += 1
            if ok and nmu > 0:
                npend = NP[t - 1]
                for mu in range(nmu):
                    tie = True
                    for ii in range(1, t + 1):
                        src = t - ii + 1
                        xl = cand if src == t else A[src]
                        x = MU[mu, xl]
                        y = cand if ii == t else A[ii]
                        if x != y:
                            tie = False
                            if x < y:
                                ok = False
                            break
                    if not ok:
                        break
                    if tie:
                        PEND[npend] = mu * (m + 1) + t
                        npend += 1
                if ok:
                    NP[t] = npend
            elif ok:
                NP[t] = NP[t - 1]
            if ok:
                chosen = cand
                break
            cand += 1
        if chosen == -1:
            S[t] = -1
            t -= 1
            continue
        S[t] = chosen
        A[t] = chosen
        for l in range(k):
            rem[l] -= symcnt[chosen, l]
        for s_ in range(na):
            ACT[t, s_] = tmp[s_]
        NA[t] = na
        P[t + 1] = P[t] if chosen == lo else t
        t += 1
        if t <= m:
            S[t] = -1
    return nstore, nodes


@njit(cache=True)
def torus_kernel_resume(m, a, k, c, symcnt, SW, swtrans, Rp, cls_mask, counts,
                        out_words, out_cls, allowed, MU, ISP, CM, LT, out_fix,
                        cls_ptr, cls_ops, DIG, RW, SIG, FAST, rem, A, P, S, ACT, NA, PEND, NP, ST):
    """Resumable version of torus_kernel for listing. Stops when out_words is full. Call again to
    continue. State is kept in rem, A, P, S, ACT, NA, PEND, NP and ST = (depth, nodes, phase),
    phase 0/1/2 = not started/paused/done. Returns (stored this call, nodes, done).
    out_words needs >= cls_mask.shape[0] rows."""
    # MU: letter maps mu = pi o nu for the reversal-type operation (inversion),
    # shape (nmu, q); nmu = 0 disables reversal pruning.
    q = symcnt.shape[0]
    nmu = MU.shape[0]
    n = m * a
    nsw = SW.shape[0]
    nr = Rp.shape[0]
    nc = cls_mask.shape[0]
    W = max(nsw * m, 1)
    tmp = np.zeros(W, dtype=np.int64)
    word = np.empty(m, dtype=np.int64)
    lab = np.empty(n, dtype=np.int64)
    img = np.empty(n, dtype=np.int64)
    vsym = np.empty(m, dtype=np.int64)
    alive = np.zeros(nc, dtype=np.bool_)
    erow = np.zeros(max(nr, 1), dtype=np.int64)
    if ST[2] == 2:
        return 0, ST[1], True
    if ST[2] == 0:
        for l in range(k):
            rem[l] = c[l]
        A[:] = 0
        P[:] = 0
        S[:] = -1
        NA[:] = 0
        NP[:] = 0
        P[1] = 1
        ST[0] = 1
        ST[1] = 0
        ST[2] = 1
    nstore = 0
    nodes = ST[1]
    t = ST[0]
    cap = out_words.shape[0]
    while t >= 1:
        if t > m:
            if nstore + nc > cap:  # buffer full: pause before this word
                ST[0] = t
                ST[1] = nodes
                return nstore, nodes, False
            if P[t] == m:  # Lyndon under C_m
                ok = True
                fix = 1
                for s_ in range(NA[m]):  # finish wrapped tails
                    code = ACT[m, s_]
                    i = code // m
                    j = code % m
                    res = 0
                    for s in range(1, j + 1):
                        x = SW[i, A[s]]
                        y = A[m - j + s]
                        if x != y:
                            res = -1 if x < y else 1
                            break
                    if res < 0 or (res == 0 and swtrans[i]):
                        ok = False
                        break
                    if res == 0:
                        fix += 1
                if ok:
                    for s_ in range(NP[m]):
                        code = PEND[s_]
                        mu = code // (m + 1)
                        j = code % (m + 1)
                        eqr = True
                        for ii in range(j + 1, m + 1):
                            x = MU[mu, A[m - (ii - j - 1)]]
                            y = A[ii]
                            if x != y:
                                eqr = False
                                if x < y:
                                    ok = False
                                break
                        if not ok:
                            break
                        if eqr:
                            fix += 1
                if ok:
                    for p in range(m):
                        word[p] = A[p + 1]
                        if FAST & 2:
                            s = A[p + 1]
                            for tt in range(a - 1, -1, -1):
                                lab[p * a + tt] = s % k
                                s //= k
                        else:
                            for tt in range(a):
                                lab[p * a + tt] = DIG[A[p + 1], tt]
                    for cl in range(nc):
                        alive[cl] = True
                    nalive = nc
                    for r in range(nr):
                        need = False
                        for cl in range(nc):
                            if alive[cl] and cls_mask[cl, r]:
                                need = True
                                break
                        if not need:
                            continue
                        e = _rot_count(r, word, lab, m, a, k, Rp, SW, img, vsym, ISP, CM, LT, RW, SIG, FAST)
                        if e >= 0:
                            erow[r] = e
                        else:
                            for cl in range(nc):
                                if cls_mask[cl, r] and alive[cl]:
                                    alive[cl] = False
                                    nalive -= 1
                            if nalive == 0:
                                break
                    for cl in range(nc):
                        if alive[cl]:
                            counts[cl] += 1
                            f = fix
                            for jj in range(cls_ptr[cl], cls_ptr[cl + 1]):
                                f += erow[cls_ops[jj]]
                            for p in range(m):
                                out_words[nstore, p] = word[p]
                            out_cls[nstore] = cl
                            out_fix[nstore] = f
                            nstore += 1
            t -= 1
            continue
        nodes += 1
        lo = A[t - P[t]]
        if S[t] == -1:
            cand = lo
        else:
            for l in range(k):
                rem[l] += symcnt[S[t], l]
            cand = S[t] + 1
        chosen = -1
        na = 0
        while cand < q:
            ok = allowed[cand]  # site restrictions: letter must be allowed
            for l in range(k):
                if not ok:
                    break
                if symcnt[cand, l] > rem[l]:
                    ok = False
                    break
            if ok:
                na = 0
                # carried-over comparisons, then the ones starting at j = t-1
                for s_ in range(NA[t - 1] + nsw):
                    if s_ < NA[t - 1]:
                        code = ACT[t - 1, s_]
                    else:
                        code = (s_ - NA[t - 1]) * m + (t - 1)
                    i = code // m
                    j = code % m
                    x = SW[i, cand]
                    y = cand if j == 0 else A[t - j]
                    if x < y:
                        ok = False
                        break
                    if x == y:
                        tmp[na] = code
                        na += 1
            if ok and nmu > 0:
                npend = NP[t - 1]
                for mu in range(nmu):
                    tie = True
                    for ii in range(1, t + 1):
                        src = t - ii + 1
                        xl = cand if src == t else A[src]
                        x = MU[mu, xl]
                        y = cand if ii == t else A[ii]
                        if x != y:
                            tie = False
                            if x < y:
                                ok = False
                            break
                    if not ok:
                        break
                    if tie:
                        PEND[npend] = mu * (m + 1) + t
                        npend += 1
                if ok:
                    NP[t] = npend
            elif ok:
                NP[t] = NP[t - 1]
            if ok:
                chosen = cand
                break
            cand += 1
        if chosen == -1:
            S[t] = -1
            t -= 1
            continue
        S[t] = chosen
        A[t] = chosen
        for l in range(k):
            rem[l] -= symcnt[chosen, l]
        for s_ in range(na):
            ACT[t, s_] = tmp[s_]
        NA[t] = na
        P[t + 1] = P[t] if chosen == lo else t
        t += 1
        if t <= m:
            S[t] = -1
    ST[0] = 0
    ST[1] = nodes
    ST[2] = 2
    return nstore, nodes, True


def split_reversal(uni, members, m, a):
    """Find an operation acting on words as reversal followed by a letterwise
    track permutation nu (p -> -p, track t -> nu[t]) that every superlattice of
    the SNF has. Returns (nu or None, uni', members') with it removed."""
    if not uni:
        return None, uni, members
    common = frozenset.intersection(*members) if members else frozenset()
    cols = ((-np.arange(m)) % m) * a
    for r in sorted(common):
        pc = uni[r]
        nu = pc[:a]
        if (nu >= a).any():
            continue
        if (pc.reshape(m, a) == cols[:, None] + nu[None, :]).all():
            keep = [i for i in range(len(uni)) if i != r]
            remap = {old: new for new, old in enumerate(keep)}
            uni2 = [uni[i] for i in keep]
            mem2 = [frozenset(remap[i] for i in mem if i != r) for mem in members]
            return nu.copy(), uni2, mem2
    return None, uni, members


def letter_tables(allowed_at):
    """Letters = columns of labels, numbered in lexicographic order over the labels allowed at
    each position only (mixed radix), not over all k^A label combinations.
    allowed_at[t] = sorted labels allowed at column position t.
    Returns (digits, RW): digits[s] = labels of letter s; RW[t, l] = (rank of label l at t) x
    (radix weight of t), so letter number = sum_t RW[t, label_t]; RW = -2^62 for labels not
    allowed at t."""
    A = len(allowed_at)
    sizes = [len(x) for x in allowed_at]
    k = max(max(x) for x in allowed_at) + 1
    W = np.ones(A, dtype=np.int64)
    for t in range(A - 2, -1, -1):
        W[t] = W[t + 1] * sizes[t + 1]
    RW = np.full((A, k), -(1 << 62), dtype=np.int64)
    for t, labs in enumerate(allowed_at):
        for r, l in enumerate(labs):
            RW[t, l] = r * W[t]
    grids = np.meshgrid(*[np.array(x, dtype=np.int64) for x in allowed_at], indexing="ij")
    digits = np.stack([g.ravel() for g in grids], axis=1) if A else np.zeros((1, 0), np.int64)
    return digits, RW


def encode_letters(rows, RW):
    """Letter numbers of label columns (rows of labels), via RW from letter_tables."""
    v = RW[np.arange(rows.shape[1])[None, :], rows].sum(axis=1)
    if (v < 0).any():
        raise ValueError("a letter map leaves the allowed labels")
    return v


def product_tables(Rp, m, a, digits, weights, SIG=None):
    """For each rotation permutation of the form (p,t) -> (CM[p], tm[t]),
    return ISP=True, the column map CM and the letter table LT."""
    nr = Rp.shape[0]
    q_alpha = digits.shape[0]
    ISP = np.zeros(nr, dtype=np.bool_)
    CM = np.zeros((max(nr, 1), m), dtype=np.int64)
    LT = np.zeros((max(nr, 1), q_alpha), dtype=np.int64)
    for r in range(nr):
        P = Rp[r].reshape(m, a)
        cols = P // a
        tr = P % a
        if (cols == cols[:, :1]).all() and (tr == tr[:1]).all():
            ISP[r] = True
            CM[r] = cols[:, 0]
            newd = np.empty_like(digits)
            newd[:, tr[0]] = digits if SIG is None else SIG[r][digits]
            LT[r] = encode_letters(newd, weights)
    return ISP, CM, LT


def reversal_maps(nu, digits, weights, SW, sig=None):
    """Letter tables for mu = nu and mu = pi o nu over all letterwise maps pi."""
    q_alpha = digits.shape[0]
    if nu is None:
        return np.zeros((0, q_alpha), dtype=np.int64)
    newd = np.empty_like(digits)
    newd[:, nu] = digits if sig is None else sig[digits]
    NU = encode_letters(newd, weights)
    rows = [NU] + [SW[i][NU] for i in range(SW.shape[0])]
    return np.array(rows, dtype=np.int64)
