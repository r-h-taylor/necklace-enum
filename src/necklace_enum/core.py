"""Enumerating derivative structures as canonical words."""
from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .kernel import (product_tables, reversal_maps, split_reversal, torus_kernel, torus_kernel_resume,
                     letter_tables, encode_letters)
from .lattice import Quotient, stabilizer, unique_superlattices
from .parent import Parent

LIST_BATCH = 1 << 16  # words per batch when listing; memory stays fixed at about this size


# results
@dataclass(slots=True)
class Structure:
    """A derivative structure. Do NOT modify.

    hnf: superlattice in HNF (columns = supercell vectors, lattice coords)
    labels[i*n + g]: species on basis site i at quotient element g (SNF mixed-radix order)
    """
    parent: Parent
    hnf: np.ndarray
    labels: tuple
    degeneracy: int | None = None
    """labelings of this superlattice equivalent to this one (enumlib's labdegn)"""
    superlattice_degeneracy: int | None = None
    """equivalent HNFs of the same size (enumlib's Hdegn)"""

    @property
    def total_degeneracy(self):
        """degeneracy * superlattice_degeneracy (enumlib's Totdegn). This is the weight g."""
        if self.degeneracy is None or self.superlattice_degeneracy is None:
            return None
        return self.degeneracy * self.superlattice_degeneracy

    @property
    def size(self):
        return int(round(abs(np.linalg.det(self.hnf))))

    @property
    def cell(self):
        """supercell vectors (rows, Cartesian)"""
        return (self.parent.A @ self.hnf).T

    def sites(self):
        """positions (Cartesian, wrapped into the cell) and species"""
        q = Quotient(self.hnf)
        A, n = self.parent.A, q.n
        z = q.elems @ q.Linv.T  # lattice point with g(z) = g
        pos, spc = [], []
        for i, b in enumerate(self.parent.basis):
            for g in range(n):
                pos.append(A @ z[g] + b)
                spc.append(self.parent.species[self.labels[i * n + g]])
        pos = np.array(pos)
        frac = np.linalg.solve(self.cell.T, pos.T).T
        frac -= np.floor(frac + 1e-9)
        return frac @ self.cell, spc

    def to_ase(self):
        from ase import Atoms
        pos, spc = self.sites()
        atoms = Atoms(symbols=[str(s) for s in spc], positions=pos, cell=self.cell, pbc=True)
        if self.degeneracy is not None:  # kept in extended XYZ and other ASE formats
            atoms.info["degeneracy"] = self.degeneracy
            atoms.info["superlattice_degeneracy"] = self.superlattice_degeneracy
            atoms.info["total_degeneracy"] = self.total_degeneracy
        return atoms

    def to_pymatgen(self):
        from pymatgen.core import Lattice, Structure as PmgStructure
        pos, spc = self.sites()
        return PmgStructure(Lattice(self.cell), [str(s) for s in spc], pos, coords_are_cartesian=True)


# setup helpers
def _site_perm(P: Parent, q: Quotient, op):
    M, tau, pi, v = op
    n, d = q.n, P.d
    T = q.L @ M @ q.Linv
    perm = np.empty(n * d, dtype=np.int64)
    for i in range(d):
        img = q.index(q.elems @ T.T + q.L @ v[i])
        perm[i * n:(i + 1) * n] = pi[i] * n + img
    return perm


def _stabilizer_ops(P: Parent, H):
    Hi = np.linalg.inv(H)
    out = []
    for op in P.ops:
        X = Hi @ op[0] @ H
        if np.allclose(X, np.round(X), atol=1e-8):
            out.append(op)
    return out


def _column_major(q: Quotient, d):
    """phi[site] = word position: column g3, then site kind, then track."""
    phi1, a, m = q.column_major()
    n = q.n
    phi = np.empty(n * d, dtype=np.int64)
    g3, tr = phi1 // a, phi1 % a
    for i in range(d):
        phi[i * n:(i + 1) * n] = g3 * (d * a) + i * a + tr
    return phi, a * d, m


def _label_group(P: Parent, label_exchange):
    if not label_exchange:
        return [np.arange(P.k, dtype=np.int64)]
    return [np.array(p, dtype=np.int64) for p in itertools.permutations(range(P.k))
            if all(frozenset(p[l] for l in s) == s for s in P.allowed)]


def _compositions(P: Parent, N, LG, conc, include_incomplete):
    k = P.k
    if conc is not None:
        c = np.array(conc, dtype=np.int64)
        return [(c, [p for p in LG if all(c[p[l]] == c[l] for l in range(k))])]
    out = []
    cuts = (itertools.combinations_with_replacement(range(0, N + 1), k - 1) if include_incomplete
            else itertools.combinations(range(1, N), k - 1))
    for cut in cuts:
        c = np.diff((0,) + cut + (N,)).astype(np.int64)
        if not include_incomplete and c.min() == 0:
            continue
        imgs = []
        for p in LG:
            cc = np.empty(k, dtype=np.int64)
            cc[p] = c
            imgs.append(tuple(cc))
        if tuple(c) != max(imgs):
            continue
        out.append((c, [p for p in LG if all(c[p[l]] == c[l] for l in range(k))]))
    return out


def _composition_vector(P: Parent, composition, N):
    if composition is None:
        return None
    if isinstance(composition, dict):
        c = np.zeros(P.k, dtype=np.int64)
        for s, x in composition.items():
            c[P._index(s)] = x
    else:
        c = np.array(composition, dtype=np.int64)
    if len(c) != P.k or c.min() < 0:
        raise ValueError("composition needs one non-negative count per species")
    return c if c.sum() == N else None


# driver
def _run(P: Parent, n, store, label_exchange, composition, include_incomplete, stats, want_deg=False):
    """Do one index n.
    store=True: yield (hnf, labels) per structure
    store="batch": yield (hnfs, labels array) per class of superlattices sharing words
    store=False: just count (returned via StopIteration)"""
    k, d = P.k, P.d
    N = n * d
    conc = _composition_vector(P, composition, N)
    if composition is not None and conc is None:
        return 0
    LG = _label_group(P, label_exchange)
    comps = _compositions(P, N, LG, conc, include_incomplete)
    by_snf = defaultdict(list)
    for H in unique_superlattices(n, P.rots):
        q = Quotient(H)
        by_snf[q.d].append(q)
    total = 0
    for qs in by_snf.values():
        q0 = qs[0]
        phi, A_, m = _column_major(q0, d)
        ident = np.arange(N)

        def conj(p):
            pc = np.empty(N, dtype=np.int64)
            pc[phi] = phi[p]
            return pc
        tp = q0.translation_perms()
        track_perms = []
        for t in range(1, q0.n):
            if q0.elems[t, 2] == 0:
                full = np.concatenate([i * q0.n + tp[t] for i in range(d)])
                track_perms.append(conj(full)[:A_].copy())
        uni, index, members, sig_of = [], {}, [], {}
        for q in qs:
            mem = set()
            for op in _stabilizer_ops(P, q.H):
                pc = conj(_site_perm(P, q, op))
                if (pc == ident).all():
                    continue
                key = pc.tobytes()
                if key not in index:
                    index[key] = len(uni)
                    uni.append(pc)
                    sig_of[key] = P.label_perm(op)       # labels carried along by the operation
                mem.add(index[key])
            members.append(frozenset(mem))
        before = [pc.tobytes() for pc in uni]
        nu, uni, members = split_reversal(uni, members, m, A_)
        after = {pc.tobytes() for pc in uni}
        gone = [key for key in before if key not in after]
        sig_nu = sig_of[gone[0]] if nu is not None else None
        Rp = np.array(uni, dtype=np.int64) if uni else np.zeros((0, N), dtype=np.int64)
        SIG = (np.array([sig_of[pc.tobytes()] for pc in uni], dtype=np.int64) if uni
               else np.zeros((0, k), dtype=np.int64))
        sigs = list(SIG) + ([sig_nu] if sig_nu is not None else [])
        if any((sg != np.arange(k)).any() for sg in sigs):   # linked labels (Parent.label_species)
            if label_exchange:
                raise ValueError("label_exchange cannot be combined with linked labels (label_species)")
            if conc is None or any((conc[sg] != conc).any() for sg in sigs):
                raise ValueError("with linked labels (label_species) the composition must be given and "
                                 "equal on symmetry-equivalent sites")
        classes = defaultdict(list)
        for q, mem in zip(qs, members):
            classes[mem].append(q)
        keys = list(classes)
        mask = np.zeros((len(keys), max(len(uni), 1)), dtype=np.bool_)
        for ci, key in enumerate(keys):
            mask[ci, list(key)] = True
        # |R| per class = identity + reversal (if split off) + the rest
        npoint = 1 + (nu is not None) + mask.sum(axis=1).astype(np.int64)
        cls_ptr = np.zeros(len(keys) + 1, dtype=np.int64)  # operations of each class, CSR
        cls_ptr[1:] = np.cumsum(mask.sum(axis=1))
        cls_ops = np.nonzero(mask)[1].astype(np.int64)
        want = want_deg or (stats is not None)  # only if asked
        hdeg = ({ci: [superlattice_degeneracy(P, q.H) for q in classes[key]] for ci, key in enumerate(keys)}
                if want else None)
        a = A_ // d
        allowed_at = [sorted(P.allowed[t // a]) for t in range(A_)]   # labels allowed at each position
        q_alpha = int(np.prod([len(x) for x in allowed_at], dtype=object))
        if q_alpha * max(1, len(LG) * (len(track_perms) + 1)) > 4_000_000:
            raise MemoryError(f"letter table too large for Smith normal form {q0.d} ({q_alpha} letters)")
        digits, weights = letter_tables(allowed_at)                     # weights: the RW table
        symcnt = np.zeros((q_alpha, k), dtype=np.int64)
        for l in range(k):
            symcnt[:, l] = (digits == l).sum(1)
        allowed = np.ones(q_alpha, dtype=np.bool_)                       # every letter is allowed
        ISP, CM, LT = product_tables(Rp, m, A_, digits, weights, SIG)
        FAST = ((1 if all((sg == np.arange(k)).all() for sg in SIG) else 0)          # no linked labels
                | (2 if all(len(x) == k for x in allowed_at) else 0))               # letters = base k
        for c, lp in comps:
            sw, swt = [], []
            for tpr in [np.arange(A_)] + track_perms:
                for e in lp:
                    is_id_e = (e == np.arange(k)).all()
                    if is_id_e and (tpr == np.arange(A_)).all():
                        continue
                    newd = np.empty_like(digits)
                    newd[:, tpr] = e[digits]
                    sw.append(encode_letters(newd, weights))
                    swt.append(bool(is_id_e))
            SW = np.array(sw, dtype=np.int64) if sw else np.zeros((0, q_alpha), dtype=np.int64)
            swtrans = np.array(swt, dtype=np.bool_)
            MU = reversal_maps(nu, digits, weights, SW, sig_nu)
            counts = np.zeros(len(keys), dtype=np.int64)
            # group order per class. The kernel sees m rotations x (SW + id) letterwise maps per
            # point op; scale takes lp up to the full label group LG
            gsz = (m * (SW.shape[0] + 1)) * npoint
            scale = len(LG) // len(lp)
            degsum = np.zeros(len(keys), dtype=np.int64)
            if not store:
                ns, nodes = torus_kernel(m, A_, k, c, symcnt, SW, swtrans, Rp, mask, counts,
                                         False, np.zeros((0, m), dtype=np.int64), np.zeros(0, dtype=np.int64),
                                         allowed, MU, ISP, CM, LT, gsz, degsum, stats is not None,
                                         np.zeros(0, dtype=np.int64), cls_ptr, cls_ops, digits, weights, SIG, FAST)
            else:
                # kernel fills a fixed buffer, pauses, resumes
                cap = max(LIST_BATCH, len(keys))
                ow = np.zeros((cap, m), dtype=np.int64)
                oc = np.zeros(cap, dtype=np.int64)
                od = np.zeros(cap, dtype=np.int64)
                W_ = max(SW.shape[0] * m, 1)
                state = (np.zeros(k, dtype=np.int64), np.zeros(m + 1, dtype=np.int64),
                         np.zeros(m + 2, dtype=np.int64), np.full(m + 2, -1, dtype=np.int64),
                         np.zeros((m + 1, W_), dtype=np.int64), np.zeros(m + 1, dtype=np.int64),
                         np.zeros(max(m * MU.shape[0], 1), dtype=np.int64), np.zeros(m + 2, dtype=np.int64),
                         np.zeros(3, dtype=np.int64))
                done = False
                while not done:
                    ns, nodes, done = torus_kernel_resume(m, A_, k, c, symcnt, SW, swtrans, Rp, mask, counts,
                                                          ow, oc, allowed, MU, ISP, CM, LT, od,
                                                          cls_ptr, cls_ops, digits, weights, SIG, FAST, *state)
                    if ns == 0:
                        continue
                    # letters -> labels -> site labels
                    flat = digits[ow[:ns]].reshape(ns, m * A_)
                    labs = flat[:, phi]  # (ns, N), site order
                    cls = oc[:ns].copy()
                    if stats is not None:
                        np.add.at(degsum, cls, gsz[cls] // od[:ns])
                    if want_deg:
                        degs = gsz[cls] // od[:ns] * scale  # orbit = group order / stabilizer
                    if store == "batch":
                        for ci in np.unique(cls):
                            sel = cls == ci
                            yield ([q.H for q in classes[keys[ci]]], labs[sel],
                                   degs[sel] if want_deg else None, hdeg[ci] if want_deg else None)
                    elif want_deg:
                        for lab_row, ci, g in zip(labs, cls, degs.tolist()):
                            lab = tuple(int(x) for x in lab_row)
                            for q, h in zip(classes[keys[ci]], hdeg[ci]):
                                yield q.H, lab, g, h
                    else:
                        for lab_row, ci in zip(labs, cls):
                            lab = tuple(int(x) for x in lab_row)
                            for q in classes[keys[ci]]:
                                yield q.H, lab, None, None
            if stats is not None:
                stats["nodes"] = stats.get("nodes", 0) + int(nodes)
            for ci, key in enumerate(keys):
                total += int(counts[ci]) * len(classes[key])
                if stats is not None:
                    stats["weight"] = stats.get("weight", 0) + int(degsum[ci]) * scale * sum(hdeg[ci])
    return total


def superlattice_degeneracy(parent: Parent, hnf):
    """How many HNFs of this size are equivalent to hnf (enumlib's Hdegn)."""
    return len(parent.rots) // len(stabilizer(np.asarray(hnf), parent.rots))


def _sizes(sizes):
    if isinstance(sizes, (int, np.integer)):
        return [int(sizes)]
    return [int(s) for s in sizes]


def enumerate_structures(parent: Parent, sizes, composition=None, label_exchange=False,
                         include_incomplete=False, degeneracy=True):
    """Yield the symmetrically distinct derivative structures.

    sizes: n (number of primitive cells), int or iterable
    composition: atom counts, e.g. {"Cu": 6, "Au": 2} or (6, 2). Sizes that don't
        match are skipped. None = all compositions.
        label_exchange: treat structures that differ by swapping species as the same
        (Hart & Forcade's convention)
    include_incomplete: also give structures missing a species
    degeneracy: fill in the degeneracies. False leaves them None and is ~25% faster.
    """
    for n in _sizes(sizes):
        yield from (Structure(parent, H, lab, g, h) for H, lab, g, h in
                    _run(parent, n, True, label_exchange, composition, include_incomplete, None,
                         want_deg=degeneracy))


def enumerate_labelings(parent: Parent, sizes, composition=None, label_exchange=False,
                        include_incomplete=False, degeneracy=False, copy=False):
    """Like enumerate_structures but yields arrays instead of Structure objects (much faster).

    Yields (hnf, labels), labels of shape (rows, n*d), one structure per row, same site
    order as Structure.labels. At most LIST_BATCH rows at a time.

    Superlattices with the same SNF and point ops share their words. Default: the same
    read-only array comes back for each of them. copy=True gives each its own writable copy.
    Structure(parent, hnf, tuple(row)) rebuilds the object.

    degeneracy=True yields (hnf, labels, degeneracy) instead; multiply by
    superlattice_degeneracy(parent, hnf) for the total weight.
    """
    dt = np.int8 if parent.k <= 127 else np.int64
    for n in _sizes(sizes):
        for Hs, labs, degs, _ in _run(parent, n, "batch", label_exchange, composition, include_incomplete, None,
                                      want_deg=degeneracy):
            labs = np.ascontiguousarray(labs, dtype=dt)
            labs.flags.writeable = False
            if degeneracy:
                degs = np.ascontiguousarray(degs, dtype=np.int64)
                degs.flags.writeable = False
            for H in Hs:
                L = labs.copy() if copy else labs
                if degeneracy:
                    yield H, L, (degs.copy() if copy else degs)
                else:
                    yield H, L


def count_structures(parent: Parent, sizes, composition=None, label_exchange=False,
                     include_incomplete=False, stats=None):
    """Count structures for each size without listing them. Returns {n: count}.

    Pass a dict as stats to also get stats["weight"] (sum of total degeneracies) and
    stats["nodes"] (search nodes visited).
    """
    out = {}
    for n in _sizes(sizes):
        gen = _run(parent, n, False, label_exchange, composition, include_incomplete, stats)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            out[n] = stop.value
    return out
