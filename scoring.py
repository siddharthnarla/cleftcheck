"""Score a predicted binder-target complex against a Reference cleft."""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np
from Bio.PDB import NeighborSearch, PDBParser, ShrakeRupley, Superimposer

from .reference import AA3, assemble

_SASA = ShrakeRupley()

HYDROPHOBIC = {
    "ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR",
}

#: A fit worse than this means the predictor built the target itself wrong,
#: so the model says nothing about the binder. Such rows are excluded rather
#: than scored.
MAX_VALID_RMSD = 3.0

#: Minimum fraction of the native epitope a binder must bury to count as
#: blocking rather than merely touching.
MIN_OCCLUSION_PCT = 30.0

#: Heavy-atom separation below which two atoms are treated as clashing.
CLASH_DISTANCE = 3.0

#: Clashes with the uninvolved protomer above this count mean the binder
#: cannot coexist with the intact multimer.
MAX_CLASHES = 20


@dataclass
class Result:
    design: str
    n_target_chains: int = 0
    binder_length: int = 0
    rmsd: float = float("nan")
    partial_alignment: bool = False
    wall_a: str = ""
    wall_b: str = ""
    wall_a_n: int = 0
    wall_b_n: int = 0
    bridges: bool = False
    occlusion_pct: float = float("nan")
    clashes_free_protomer: int = 0
    interface_hydrophobic_pct: float = float("nan")
    iptm: float = None
    interface_pae: float = None
    binder_plddt: float = None
    verdict: str = ""
    error: str = ""

    def as_dict(self):
        return asdict(self)


def _verdict(r: Result) -> str:
    if r.error:
        return "ERROR"
    if not np.isfinite(r.rmsd) or r.rmsd > MAX_VALID_RMSD:
        return "INVALID (target misbuilt)"
    if not r.bridges:
        return "no bridge"
    if r.occlusion_pct < MIN_OCCLUSION_PCT:
        return "bridges, weak block"
    if r.clashes_free_protomer > MAX_CLASHES:
        return "multimer clash"
    if r.interface_pae is not None and r.interface_pae > 10:
        return "PASS geometry, low confidence"
    return "PASS"


def _load_confidence(pdb_path, n_target_residues, n_binder_residues):
    """Read ColabFold scores JSON sitting next to the PDB, if present."""
    candidate = pdb_path.replace("unrelaxed", "scores").replace(".pdb", ".json")
    if not os.path.exists(candidate):
        return {}
    try:
        data = json.load(open(candidate))
        pae = np.asarray(data["pae"])
        plddt = np.asarray(data["plddt"])
    except Exception:
        return {}
    total = n_target_residues + n_binder_residues
    if len(plddt) < total or pae.shape[0] < total:
        return {}
    nt = n_target_residues
    cross = (pae[:nt, nt:].mean() + pae[nt:, :nt].mean()) / 2
    return {
        "iptm": data.get("iptm"),
        "interface_pae": round(float(cross), 2),
        "binder_plddt": round(float(plddt[nt:].mean()), 1),
    }


def score(pdb_path, reference, label=None, binder_chain=None,
          contact_cutoff=5.0):
    """Score one predicted complex.

    The smallest chain is taken as the binder unless ``binder_chain`` names
    one. Every ordered assignment of model target chains to reference
    protomers is tried and the lowest-RMSD assignment wins, which is what
    makes the result independent of chain order in the file.
    """
    name = label or os.path.basename(pdb_path)[:40]
    result = Result(design=name)

    try:
        model = PDBParser(QUIET=True).get_structure("m", pdb_path)[0]
    except Exception as exc:
        result.error = f"parse: {exc}"
        result.verdict = "ERROR"
        return result

    chains = {
        c.id: [r for r in c if r.id[0] == " " and r.resname in AA3]
        for c in model
    }
    chains = {k: v for k, v in chains.items() if v}
    if len(chains) < 2:
        result.error = "need at least 2 chains"
        result.verdict = "ERROR"
        return result

    binder_id = (
        binder_chain if binder_chain in chains
        else min(chains, key=lambda k: len(chains[k]))
    )
    target_ids = [k for k in chains if k != binder_id]
    result.n_target_chains = len(target_ids)
    result.binder_length = len(chains[binder_id])

    protomers = reference.protomers
    best = None
    for perm in itertools.permutations(range(len(protomers)), len(target_ids)):
        fixed, moving, usable = [], [], True
        for chain_id, p_index in zip(target_ids, perm):
            n = min(len(protomers[p_index]), len(chains[chain_id]))
            if n < 30:
                usable = False
                break
            fixed += [r["CA"] for r in protomers[p_index][:n] if "CA" in r]
            moving += [r["CA"] for r in chains[chain_id][:n] if "CA" in r]
        if not usable or not fixed or len(fixed) != len(moving):
            continue
        sup = Superimposer()
        sup.set_atoms(fixed, moving)
        if best is None or sup.rms < best[0].rms:
            best = (sup, perm)

    if best is None:
        result.error = "no usable alignment to the reference"
        result.verdict = "ERROR"
        return result

    sup, perm = best
    sup.apply(list(model.get_atoms()))
    result.rmsd = round(sup.rms, 2)
    result.partial_alignment = any(
        len(protomers[p]) != len(chains[c]) for c, p in zip(target_ids, perm)
    )

    binder_atoms = [
        a for r in chains[binder_id] for a in r if a.element != "H"
    ]
    binder_search = NeighborSearch(binder_atoms)

    # Wall contacts, matched by position rather than residue number.
    hits = {}
    for chain_id, p_index in zip(target_ids, perm):
        n = min(len(protomers[p_index]), len(chains[chain_id]))
        wall = reference.walls[p_index]
        hits[p_index] = sum(
            1 for i in range(n)
            if i in wall
            and any(
                binder_search.search(a.coord, contact_cutoff)
                for a in chains[chain_id][i]
            )
        )

    a, b = reference.cleft
    size_a, size_b = reference.wall_sizes
    result.wall_a_n = hits.get(a, 0)
    result.wall_b_n = hits.get(b, 0)
    result.wall_a = f"{result.wall_a_n}/{size_a}"
    result.wall_b = f"{result.wall_b_n}/{size_b}"
    result.bridges = bool(result.wall_a_n and result.wall_b_n)

    # Occlusion of the native epitope, bounded by what the real receptor buries
    # so a binder sitting deeper than the receptor cannot report above 100%.
    pair = assemble([reference.receptor, list(chains[binder_id])])
    _SASA.compute(pair, level="R")
    with_binder = {r.id[1]: r.sasa for r in pair[0]["A"]}
    apo = reference.receptor_apo_sasa
    holo = reference.receptor_holo_sasa
    buried = sum(
        min(apo[i] - with_binder.get(i, apo[i]), apo[i] - holo[i])
        for i in reference.epitope
        if apo[i] - with_binder.get(i, apo[i]) > 0
    )
    result.occlusion_pct = round(
        100 * buried / reference.native_buried_area, 1
    )

    # Does the binder collide with a protomer it is not supposed to touch?
    free = reference.free_protomer
    if free >= 0 and free not in perm:
        free_search = NeighborSearch(
            [a for r in protomers[free] for a in r if a.element != "H"]
        )
        result.clashes_free_protomer = sum(
            1 for a in binder_atoms
            if free_search.search(a.coord, CLASH_DISTANCE)
        )

    target_search = NeighborSearch(
        [a for k in target_ids for r in chains[k] for a in r]
    )
    interface = [
        r for r in chains[binder_id]
        if any(target_search.search(a.coord, contact_cutoff) for a in r)
    ]
    result.interface_hydrophobic_pct = round(
        100 * sum(r.resname in HYDROPHOBIC for r in interface)
        / max(len(interface), 1)
    )

    n_target_res = sum(len(chains[k]) for k in target_ids)
    for key, value in _load_confidence(
        pdb_path, n_target_res, len(chains[binder_id])
    ).items():
        setattr(result, key, value)

    result.verdict = _verdict(result)
    return result


def score_all(pdb_paths, reference, **kwargs):
    """Score many models. Returns a list of Result."""
    return [score(p, reference, **kwargs) for p in pdb_paths]
