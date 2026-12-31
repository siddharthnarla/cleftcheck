"""Build a synthetic three-protomer complex for testing.

The receptor is placed in the cleft between protomers 2 and 0, deliberately
not 0 and 1. Any implementation that assumes the first two chains flank the
receptor gets the wrong answer on this structure, which is the point.
"""

from __future__ import annotations

import numpy as np
from Bio.PDB import PDBIO, Atom, Chain, Model, Residue, Structure

RESIDUE_ATOMS = [
    ("N", "N", np.array([-1.2, 0.3, 0.0])),
    ("CA", "C", np.array([0.0, 0.0, 0.0])),
    ("C", "C", np.array([1.2, 0.5, 0.0])),
    ("O", "O", np.array([1.3, 1.6, 0.4])),
    ("CB", "C", np.array([-0.2, -1.0, 1.1])),
]


def _rotation_z(degrees):
    t = np.radians(degrees)
    return np.array([
        [np.cos(t), -np.sin(t), 0.0],
        [np.sin(t), np.cos(t), 0.0],
        [0.0, 0.0, 1.0],
    ])


def _slab(n_residues, radius, angle_span, z0, angle_offset=0.0, rise=1.5):
    """Positions for a curved run of residues on a cylinder."""
    angles = np.linspace(
        angle_offset, angle_offset + angle_span, n_residues
    )
    zs = z0 + rise * np.arange(n_residues) % 24
    return np.stack([
        radius * np.cos(np.radians(angles)),
        radius * np.sin(np.radians(angles)),
        zs - zs.mean(),
    ], axis=1)


def _chain(chain_id, centres, resnames, start=1):
    chain = Chain.Chain(chain_id)
    for i, (centre, resname) in enumerate(zip(centres, resnames)):
        res = Residue.Residue((" ", start + i, " "), resname, "")
        for name, element, offset in RESIDUE_ATOMS:
            atom = Atom.Atom(
                name, centre + offset, 20.0, 1.0, " ",
                name.ljust(4), (i * 5 + 1), element,
            )
            res.add(atom)
        chain.add(res)
    return chain


def build(path, n_protomer=64, n_receptor=44, receptor_copies=1):
    """Write a synthetic receptor-trimer complex and return the path."""
    structure = Structure.Structure("synthetic")
    model = Model.Model(0)
    structure.add(model)

    base = _slab(n_protomer, radius=16.0, angle_span=70.0, z0=0.0,
                 angle_offset=-35.0)

    # Three protomers at 0, 120 and 240 degrees.
    for i, (chain_id, angle) in enumerate(zip("ABC", (0.0, 120.0, 240.0))):
        coords = base @ _rotation_z(angle).T
        names = ["ALA"] * n_protomer
        # A couple of aromatics so interface composition is not uniform.
        for j in range(0, n_protomer, 11):
            names[j] = "PHE"
        model.add(_chain(chain_id, coords, names))

    # Receptor in the cleft between protomer C (240 deg) and protomer A
    # (0 deg) — that gap is centred at 300 degrees.
    # Cysteine-rich, as TNF-receptor-superfamily ectodomains are, so the
    # automatic receptor detection has something to find.
    rec_names = ["ALA"] * n_receptor
    for j in range(0, n_receptor, 4):
        rec_names[j] = "CYS"

    # Biological assemblies often hold one receptor copy per cleft. The
    # extra copies must not be mistaken for protomers.
    for copy_index in range(receptor_copies):
        rec = _slab(n_receptor, radius=18.0, angle_span=64.0, z0=0.0,
                    angle_offset=268.0 + 120.0 * copy_index)
        model.add(_chain(chr(68 + copy_index), rec, rec_names))

    io = PDBIO()
    io.set_structure(structure)
    io.save(str(path))
    return str(path)


def build_binder(path, reference_path, n_binder=40):
    """A 'designed binder' occupying the same cleft as the receptor."""
    from Bio.PDB import PDBParser

    structure = Structure.Structure("design")
    model = Model.Model(0)
    structure.add(model)

    ref = PDBParser(QUIET=True).get_structure("r", reference_path)[0]
    for chain_id in "ABC":
        copied = Chain.Chain(chain_id)
        for res in ref[chain_id]:
            copied.add(res.copy())
        model.add(copied)

    # Sits in the same groove, slightly shallower than the receptor.
    coords = _slab(n_binder, radius=18.5, angle_span=58.0, z0=0.0,
                   angle_offset=271.0)
    names = ["LEU" if i % 3 == 0 else "GLU" for i in range(n_binder)]
    model.add(_chain("D", coords, names))

    io = PDBIO()
    io.set_structure(structure)
    io.save(str(path))
    return str(path)


if __name__ == "__main__":
    build("synthetic_reference.pdb")
    build_binder("synthetic_design.pdb", "synthetic_reference.pdb")
    print("wrote synthetic_reference.pdb and synthetic_design.pdb")


def build_multimodel(path, n_protomer=64, n_receptor=44):
    """Mimic a PDB biological assembly split across MODEL records.

    3K51 is stored this way: three models, each holding one TL1A protomer
    (chain A) and one DcR3 copy (chain B). Merging the models gives the
    real assembly, but it also gives three receptor copies and repeated
    chain ids, so neither "take the first two chains" nor "--target-chains A"
    picks out the trimer.
    """
    base = _slab(n_protomer, radius=16.0, angle_span=70.0, z0=0.0,
                 angle_offset=-35.0)
    prot_names = ["ALA"] * n_protomer
    for j in range(0, n_protomer, 11):
        prot_names[j] = "PHE"
    rec_names = ["ALA"] * n_receptor
    for j in range(0, n_receptor, 4):
        rec_names[j] = "CYS"

    structure = Structure.Structure("assembly")
    for i, angle in enumerate((0.0, 120.0, 240.0)):
        model = Model.Model(i)
        structure.add(model)
        model.add(_chain("A", base @ _rotation_z(angle).T, prot_names))
        rec = _slab(n_receptor, radius=18.0, angle_span=64.0, z0=0.0,
                    angle_offset=268.0 + 120.0 * i)
        model.add(_chain("B", rec, rec_names))

    io = PDBIO()
    io.set_structure(structure)
    io.save(str(path))
    return str(path)
