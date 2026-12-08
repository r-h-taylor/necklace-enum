# necklace-enum

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24330095.svg)](https://doi.org/10.5281/zenodo.24330095)

Enumerates derivative superstructures: the symmetrically distinct ways of putting several kinds of atoms on a parent
lattice. Structures are generated directly as canonical words, so nothing is stored and nothing is compared against
structures already found.

Project page: https://r-h-taylor.github.io/necklace-enum/ · Zenodo: https://doi.org/10.5281/zenodo.24330095

Reference implementation for

> R. H. Taylor and S. Curtarolo, *Derivative structure enumeration using toroidal necklaces* (2027).

The superlattices and Smith normal forms are those of Hart & Forcade
([Phys. Rev. B 77, 224115 (2008)](https://doi.org/10.1103/PhysRevB.77.224115)). Their duplicate removal is replaced:
reading the sites column by column along the longest cycle of the quotient group turns a labeling into a word, and
the canonical structures are Lyndon words, generated with an extended necklace recursion.

## Install

```bash
pip install necklace-enum            # numpy + numba
pip install "necklace-enum[ase]"     # to export ASE Atoms
```

For the tests and the benchmark scripts in `scripts/`, install from a clone:

```bash
pip install ".[test]"
pytest
```

## Use

```python
import necklace_enum as te

P = te.fcc(["Cu", "Au"])
te.count_structures(P, range(1, 13))                 # {n: count}, without listing

for s in te.enumerate_structures(P, 8, composition={"Cu": 6, "Au": 2}):
    atoms = s.to_ase()                               # or s.to_pymatgen(), or s.hnf / s.labels

hcp = te.hcp(["Li", "Vac", "Co"], allowed=[{"Li", "Vac"}, {"Co", "Vac"}])   # site restrictions
custom = te.Parent(lattice, basis, species=["A", "B", "C"])                 # any parent
```

```bash
necklace-enum count fcc Cu,Au 1-12
necklace-enum count fcc 2 2-23 --label-exchange          # Hart & Forcade, Table V
necklace-enum list hcp Mg,Cd 4 --composition 5,3 --format extxyz -o out.xyz
```

**Arrays.** `enumerate_labelings` takes the same arguments as `enumerate_structures` but returns batches of integer
arrays, one row per structure. It is several times faster. Use it when the structures go into NumPy code or a file.

```python
for H, labels in te.enumerate_labelings(P, 12):     # labels: (rows, sites), one structure per row
    ...                                              # te.Structure(P, H, tuple(row)) rebuilds an object
```

**Degeneracies.** Each structure carries
- `s.degeneracy`: equivalent labelings of its superlattice (enumlib's `labdegn`),
- `s.superlattice_degeneracy`: equivalent superlattices of the same size (`Hdegn`),
- `s.total_degeneracy`: their product (`Totdegn`), the weight g in a partition function.

They come from the same symmetry comparisons used to test each word, so no extra pass is needed, and they are exact
at fixed composition too. Summed over one cell size, the total degeneracies count every labeling once.
`enumerate_structures` computes them by default (`degeneracy=False` is about a quarter faster),
`enumerate_labelings` only with `degeneracy=True`.

```python
for s in te.enumerate_structures(P, 8, composition=(6, 2)):
    print(s.labels, s.degeneracy, s.superlattice_degeneracy, s.total_degeneracy)

for H, labels, g in te.enumerate_labelings(P, 12, composition=(9, 3), degeneracy=True):
    weights = g * te.superlattice_degeneracy(P, H)  # one weight per row

stats = {}
te.count_structures(P, 12, stats=stats)              # stats["weight"]: sum of total degeneracies
```

```bash
necklace-enum list fcc Cu,Au 8 --composition 6,2 --degeneracy
```

`to_ase()` puts the three numbers in `atoms.info`, so they survive in extended XYZ files.

**Counting only.** `count_structures_burnside` gives the same counts by Burnside's lemma, without generating
structures. Its cost grows with the number of superlattices, not structures (binary fcc at n = 32 in about a
second, n = 96 in under half a minute).

```python
te.count_structures_burnside(te.fcc(2), range(1, 61), label_exchange=True)
```

```bash
necklace-enum count fcc 2 1-60 --label-exchange --burnside
python scripts/oeis_counts.py --nmax 100 -o b_fcc_binary.txt     # OEIS b-file
```

**Conventions.**
- Species are distinct by default (A₃B and AB₃ differ). `label_exchange=True` identifies structures related by a
  permutation of species, as in Hart & Forcade's tables.
- Every species must be present unless `include_incomplete=True`.
- Structures periodic in a smaller cell are listed only at that smaller size.

## enumlib compatibility

necklace-enum reads enumlib's `struct_enum.in` and writes its `struct_enum.out`, so it can replace `enum.x`:

```bash
necklace-enum enumlib struct_enum.in                    # writes struct_enum.out
necklace-enum list fcc Cu,Au 1-12 --format enum -o struct_enum.out
```

```python
te.run_enumlib_input("struct_enum.in", "struct_enum.out")
te.write_struct_enum("struct_enum.out", P, range(1, 13))
header, rows = te.read_struct_enum("struct_enum.out")    # reads enumlib's own files too
```

enumlib's `makeStr.py` and `makestr.x` (used by pymatgen) turn the output into POSCAR files unchanged. As in
enumlib, a "partial" listing without concentration restrictions applies label exchange, and "full" listings and
fixed concentrations do not. The degeneracy columns are exact in every mode.
`scripts/compare_with_enumlib.py` runs both programs on one input and compares the results.

## Verification

```bash
python check_necklace_enum.py           # stand-alone check, under a minute
python check_necklace_enum.py --full    # more cases and larger cells, a few minutes
pytest                                  # about 15 s
pytest --slow                           # adds binary fcc up to n = 23
```

The tests check
- every structure against an independent brute-force code (fcc, bcc, simple cubic, hcp; site restrictions and fixed
  compositions),
- every count tabulated by Hart & Forcade,
- the structure lists against `tests/hart_forcade.py`, our own reimplementation of the 2008 algorithm, in 118
  cases (`tests/test_hart_forcade.py`),
- the degeneracies against a direct pass over each superlattice's group (`tests/test_degeneracy.py`),
- the Burnside counter against the generator,
- that exported crystals are primitive and pairwise inequivalent, and that enumlib-format output rebuilds every
  structure.

## Performance and limits

- Counting all 4,592,213,143 binary fcc structures with 32 sites (up to label exchange) takes about 194 s on one
  core of an Apple M2.
- Memory does not grow with the number of structures. Counting stays within 10 MB of the 85 MB start-up, and
  listing below 0.22 GB, up to 9.2 billion structures (logs in `scripts/*_M2.txt`).
- `enumerate_structures` builds one Python object per structure and is much slower than counting. For very large
  runs use `enumerate_labelings`, counts, or fixed compositions.
- Setting up each superlattice takes a few tenths of a second per size, which dominates for dilute fixed
  compositions.
- A letter holds `d * d1 * d2` sites. The letter tables have one entry per combination of the labels allowed on
  those sites. Many sites that allow several labels make the tables large, and a `MemoryError` names the Smith
  normal form involved.
- The first call compiles the kernels with Numba (a few seconds). Later calls use the on-disk cache.

## License and citation

MIT. If you use this code, please cite:

1. R. H. Taylor and S. Curtarolo, *Derivative structure enumeration using toroidal necklaces* (2027).
   Software: necklace-enum, Zenodo, [doi:10.5281/zenodo.24330095](https://doi.org/10.5281/zenodo.24330095).
2. G. L. W. Hart and R. W. Forcade, *Algorithm for generating derivative structures*,
   Phys. Rev. B **77**, 224115 (2008), [doi:10.1103/PhysRevB.77.224115](https://doi.org/10.1103/PhysRevB.77.224115).

```bibtex
@article{Taylor2027necklace,
  author = {Taylor, Richard H. and Curtarolo, Stefano},
  title  = {Derivative structure enumeration using toroidal necklaces},
  year   = {2027},
  note   = {Software: necklace-enum, doi:10.5281/zenodo.24330095}
}

@article{HartForcade2008,
  author  = {Hart, Gus L. W. and Forcade, Rodney W.},
  title   = {Algorithm for generating derivative structures},
  journal = {Phys. Rev. B},
  volume  = {77},
  pages   = {224115},
  year    = {2008},
  doi     = {10.1103/PhysRevB.77.224115}
}
```
