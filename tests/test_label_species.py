"""Linked labels (Parent.label_species): atom counts fixed per site on symmetry-equivalent sites.

Reference: the same parent with one label per species, structures filtered to those with the
right counts on each site (the count condition holds for every labeling of a structure or none).
Compared per superlattice: number of structures and their degeneracies."""
from collections import Counter

import numpy as np
import pytest

import necklace_enum as te

HCP = te.hcp(2)
LAT = HCP.A.T
BASIS = [HCP.A @ (HCP.Ainv @ b) for b in HCP.basis]


def linked_parent():
    return te.Parent(LAT, BASIS, species=["A0", "B0", "A1", "B1"],
                     allowed=[{"A0", "B0"}, {"A1", "B1"}], label_species=["A", "B", "A", "B"])


@pytest.mark.parametrize("n,a", [(1, 1), (2, 1), (3, 1), (3, 2), (4, 1), (4, 2), (4, 3), (5, 2)])
def test_per_site_counts(n, a):
    """a atoms of A on each of the two hcp sites, n - a of B."""
    P = linked_parent()
    assert len(P.ops) == len(HCP.ops)
    got = Counter()
    for s in te.enumerate_structures(P, n, composition={"A0": a, "B0": n - a, "A1": a, "B1": n - a}):
        got[(tuple(s.hnf.ravel()), s.degeneracy)] += 1
    ref = Counter()
    for s in te.enumerate_structures(HCP, n, composition=(2 * a, 2 * (n - a))):
        lab = np.array(s.labels)
        if (lab[:n] == 0).sum() == a and (lab[n:] == 0).sum() == a:
            ref[(tuple(s.hnf.ravel()), s.degeneracy)] += 1
    assert got == ref


def test_unequal_counts_refused():
    with pytest.raises(ValueError):
        list(te.enumerate_structures(linked_parent(), 3, composition={"A0": 1, "B0": 2, "A1": 2, "B1": 1}))
