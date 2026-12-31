"""Build a scoring reference from an experimental receptor-multimer complex.

The reference answers three questions that have to be settled before any
designed binder can be scored:

1. Which pair of protomers does the receptor actually sit between?
2. Which receptor residues form the epitope, and how much surface do they bury?
3. Which residues on each protomer line the two walls of that cleft?

Question 1 is the one that silently goes wrong on a symmetric target. The
protomers are identical in sequence, so chain order in a PDB file carries no
information about which pair the receptor flanks. Assuming chains 0 and 1 is a
coin flip that happens to be wrong for many structures.

Question 3 goes wrong a different way. Wall residues recorded as author
residue numbers stop matching the moment a model is renumbered, which
contig-based design pipelines do routinely. Recording them as positional
indices into each protomer removes the failure.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
from Bio.PDB import (Chain, Model, NeighborSearch, PDBParser, ShrakeRupley,
                     Structure)

AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
}

_SASA = ShrakeRupley()


def residues(chain):
    """Standard amino-acid residues of a chain, in order."""
    return [r for r in chain if r.id[0] == " " and r.resname in AA3]


def assemble(chain_residue_lists):
    """Build a scratch Structure from lists of residues, chains named A, B, C..."""
    structure = Structure.Structure("s")
    model = Model.Model(0)
    structure.add(model)
    for i, res_list in enumerate(chain_residue_lists):
        chain = Chain.Chain(chr(65 + i))
        for r in res_list:
            if r.id[0] == " " and r.resname in AA3:
                copied = copy.deepcopy(r)
                copied.parent = None
                chain.add(copied)
        model.add(chain)
    return structure


def _cysteine_fraction(chain):
    res = residues(chain)
    return sum(r.resname == "CYS" for r in res) / len(res) if res else 0.0


def sequence_of(chain):
    """One-letter sequence of a chain, for grouping identical copies."""
    code = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
        "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
        "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
        "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    }
    return "".join(code[r.resname] for r in residues(chain))


_AA_ORDER = sorted(AA3)


def _composition(chain):
    """Normalised amino-acid composition vector of a chain."""
    res = residues(chain)
    counts = np.zeros(len(_AA_ORDER))
    for r in res:
        counts[_AA_ORDER.index(r.resname)] += 1
    total = counts.sum()
    return counts / total if total else counts


def _receptor_like(chain, receptor, min_ratio=0.5):
    """True if a chain has receptor-like cysteine content.

    A second, independent signal for spotting extra copies of the receptor
    in a biological assembly. Composition similarity alone is fragile when
    copies differ in which residues are ordered, but cysteine content
    separates the families cleanly here: in 3K51 the DcR3 ectodomain is
    18 of 161 residues (11%) against 0 of 143 for a TL1A protomer, which is
    typical of TNF-receptor-superfamily ectodomains versus their ligands.
    """
    rec_cys = _cysteine_fraction(receptor)
    if rec_cys < 0.04:
        return False          # receptor is not cysteine-rich; signal unusable
    return _cysteine_fraction(chain) >= min_ratio * rec_cys


def _same_entity(chain_a, chain_b, min_similarity=0.95,
                 min_length_ratio=0.5):
    """True if two chains are copies of the same molecule.

    Compared by amino-acid composition rather than by aligning sequences.
    Copies in a crystal structure routinely differ in which terminal and
    loop residues are ordered, so a position-by-position comparison
    misaligns and reports two copies of the same protein as different
    molecules. Composition is unaffected by where the gaps fall.
    """
    len_a, len_b = len(residues(chain_a)), len(residues(chain_b))
    if not len_a or not len_b:
        return False
    if min(len_a, len_b) / max(len_a, len_b) < min_length_ratio:
        return False
    va, vb = _composition(chain_a), _composition(chain_b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return False
    return float(np.dot(va, vb) / denom) >= min_similarity


@dataclass
class Reference:
    """Everything needed to score a model against one receptor-bound cleft."""

    protomers: list = field(repr=False)
    receptor: list = field(repr=False)
    cleft: tuple = ()
    free_protomer: int = -1
    epitope: set = field(default_factory=set, repr=False)
    native_buried_area: float = 0.0
    walls: dict = field(default_factory=dict, repr=False)
    receptor_apo_sasa: dict = field(default_factory=dict, repr=False)
    receptor_holo_sasa: dict = field(default_factory=dict, repr=False)
    contacts_per_protomer: list = field(default_factory=list)

    @property
    def wall_sizes(self):
        a, b = self.cleft
        return len(self.walls[a]), len(self.walls[b])

    @classmethod
    def from_pdb(cls, path, receptor_chain=None, target_chains=None,
                 contact_cutoff=5.0, sasa_delta=1.0):
        """Build a reference from a receptor-multimer complex.

        Parameters
        ----------
        path : str
            PDB file. Use a biological assembly, not the asymmetric unit.
        receptor_chain : str, optional
            Chain id of the receptor. If omitted, the chain with the highest
            cysteine content is used, which identifies the receptor in
            cysteine-rich receptor families such as the TNF receptor
            superfamily. Pass the id explicitly for anything else.
        target_chains : list of str, optional
            Chain ids of the multimer protomers. Defaults to every other
            protein chain.
        contact_cutoff : float
            Heavy-atom distance, in angstroms, counted as a contact.
        sasa_delta : float
            Minimum buried area, in square angstroms, for a residue to count
            as part of an interface.
        """
        structure = PDBParser(QUIET=True).get_structure("ref", path)
        protein_chains = [
            ch for model in structure for ch in model if residues(ch)
        ]
        if len(protein_chains) < 3:
            raise ValueError(
                f"{path}: found {len(protein_chains)} protein chains, need at "
                "least 3 (a receptor plus two or more protomers). This is "
                "usually an asymmetric unit — download the biological assembly."
            )

        by_id = {ch.id: ch for ch in protein_chains}
        if receptor_chain is not None:
            if receptor_chain not in by_id:
                raise ValueError(
                    f"chain {receptor_chain!r} not in {path} "
                    f"(have {sorted(by_id)})"
                )
            rec_chain = by_id[receptor_chain]
        else:
            rec_chain = max(protein_chains, key=_cysteine_fraction)

        if target_chains is not None:
            missing = [c for c in target_chains if c not in by_id]
            if missing:
                raise ValueError(f"chains {missing} not in {path}")
            # A biological assembly may repeat a chain id across MODEL
            # records, so take every chain carrying a requested id.
            wanted = set(target_chains)
            tgt_chains = [
                ch for ch in protein_chains
                if ch.id in wanted and ch is not rec_chain
            ]
        else:
            # A biological assembly often holds several copies of the
            # receptor. Only one is scored against, but the others are not
            # protomers either: leaving them in the target list inflates the
            # permutation search and lets a receptor copy be picked as the
            # "free protomer" for the clash check.
            tgt_chains = [
                ch for ch in protein_chains
                if ch is not rec_chain
                and not _same_entity(ch, rec_chain)
                and not _receptor_like(ch, rec_chain)
            ]
            dropped = (
                len(protein_chains) - 1 - len(tgt_chains)
            )
            if dropped:
                ref_copies = dropped + 1
                print(
                    f"note: {ref_copies} copies of the receptor in this "
                    f"assembly; scoring against chain {rec_chain.id} and "
                    f"excluding the other {dropped} from the protomer list"
                )
        if len(tgt_chains) < 2:
            raise ValueError(
                f"{path}: only {len(tgt_chains)} protomer chains left after "
                "removing receptor copies. Pass --target-chains explicitly."
            )

        receptor = residues(rec_chain)
        protomers = [residues(ch) for ch in tgt_chains]

        ref = cls(protomers=protomers, receptor=receptor)
        ref._find_cleft(contact_cutoff)
        ref._measure_epitope(sasa_delta)
        ref._find_walls(sasa_delta)
        return ref

    def _find_cleft(self, cutoff):
        """Which two protomers does the receptor actually touch?

        Counted, not assumed. On a homomultimer the chain order in the file
        says nothing about which pair the receptor sits between.
        """
        search = NeighborSearch([a for r in self.receptor for a in r])
        self.contacts_per_protomer = [
            sum(1 for r in p for a in r if search.search(a.coord, cutoff))
            for p in self.protomers
        ]
        ranked = sorted(
            range(len(self.protomers)),
            key=lambda i: -self.contacts_per_protomer[i],
        )
        first, second = ranked[0], ranked[1]
        if self.contacts_per_protomer[second] == 0:
            raise ValueError(
                "the receptor contacts only one protomer, so there is no "
                "inter-protomer cleft to score. This tool is for binders "
                "that span two subunits; use a single-chain interface scorer "
                "instead."
            )
        self.cleft = (first, second)
        remaining = [
            i for i in range(len(self.protomers)) if i not in self.cleft
        ]
        self.free_protomer = remaining[0] if remaining else -1

    def _measure_epitope(self, delta):
        """Receptor residues buried by the cleft, and how much area."""
        apo = assemble([self.receptor])
        _SASA.compute(apo, level="R")
        self.receptor_apo_sasa = {r.id[1]: r.sasa for r in apo[0]["A"]}

        a, b = self.cleft
        holo = assemble([self.receptor, self.protomers[a], self.protomers[b]])
        _SASA.compute(holo, level="R")
        self.receptor_holo_sasa = {r.id[1]: r.sasa for r in holo[0]["A"]}

        self.epitope = {
            i for i in self.receptor_apo_sasa
            if self.receptor_apo_sasa[i]
            - self.receptor_holo_sasa.get(i, self.receptor_apo_sasa[i]) > delta
        }
        self.native_buried_area = sum(
            self.receptor_apo_sasa[i] - self.receptor_holo_sasa[i]
            for i in self.epitope
        )

    def _find_walls(self, delta):
        """Protomer residues the receptor buries, stored as positional indices.

        Positional, not by residue number: a renumbered model still lines up.
        """
        a, b = self.cleft
        apo = assemble([self.protomers[a], self.protomers[b]])
        _SASA.compute(apo, level="R")
        holo = assemble([self.protomers[a], self.protomers[b], self.receptor])
        _SASA.compute(holo, level="R")

        apo_sasa = {(ch.id, r.id[1]): r.sasa for ch in apo[0] for r in ch}
        holo_sasa = {(ch.id, r.id[1]): r.sasa for ch in holo[0] for r in ch}
        numbering = {
            "A": [r.id[1] for r in self.protomers[a]],
            "B": [r.id[1] for r in self.protomers[b]],
        }

        self.walls = {i: set() for i in range(len(self.protomers))}
        for key, apo_area in apo_sasa.items():
            chain_id, resnum = key
            if chain_id not in numbering:
                continue
            if apo_area - holo_sasa.get(key, apo_area) > delta:
                protomer = a if chain_id == "A" else b
                self.walls[protomer].add(numbering[chain_id].index(resnum))

    def summary(self):
        a, b = self.cleft
        wa, wb = self.wall_sizes
        return (
            f"protomers: {len(self.protomers)}  "
            f"receptor contacts: {self.contacts_per_protomer}\n"
            f"cleft: protomers {a} and {b}"
            + (f"  free protomer: {self.free_protomer}"
               if self.free_protomer >= 0 else "")
            + "\n"
            f"epitope: {len(self.epitope)} receptor residues, "
            f"{self.native_buried_area:.0f} A^2 buried\n"
            f"walls: {wa} residues on protomer {a}, {wb} on protomer {b}"
        )
