"""Controls that calibrate the scorer in both directions.

A geometric scorer can be wrong in two ways, and each needs its own check.

The positive control feeds the native receptor back through the scorer as
though it were a candidate binder. It has to pass. If the real receptor does
not score as binding its own site, the measurement is broken and nothing else
the scorer reports means anything.

The negative control moves a real binder away from the cleft and leaves
everything else alone. It has to fail.

A note on what does not work as a negative control: permuting the binder's own
residues among their existing positions. It is tempting because it destroys
the sequence-structure relationship while holding composition fixed, but the
chain still occupies the groove, so a geometric scorer correctly reports that
it blocks the site. A scrambled control that passes is not evidence the
scorer is broken; it is evidence the control was measuring the wrong thing.
Displacement is the control that tests what this scorer actually claims.
"""

from __future__ import annotations

import copy

import numpy as np
from Bio.PDB import PDBIO, PDBParser

from .reference import AA3, assemble, residues
from .scoring import score

DEFAULT_OFFSET = 25.0


def _write(chain_residue_lists, path):
    io = PDBIO()
    io.set_structure(assemble(chain_residue_lists))
    io.save(path)
    return path


def positive_control(reference, workdir=".", **score_kwargs):
    """Native receptor, scored as if it were a designed binder. Must pass."""
    protomer_lists = [list(p) for p in reference.protomers]
    chains = protomer_lists + [list(reference.receptor)]
    path = f"{workdir}/control_positive.pdb"
    _write(chains, path)

    # The receptor is often larger than a protomer, so the smallest-chain
    # heuristic would pick the wrong chain here. Name it explicitly.
    binder_chain = chr(65 + len(protomer_lists))
    result = score(
        path, reference, label="control: native receptor",
        binder_chain=binder_chain, **score_kwargs
    )
    return result


def offsite_control(pdb_path, reference, offset=DEFAULT_OFFSET,
                    workdir=".", binder_chain=None, **score_kwargs):
    """A real binder translated out of the cleft. Must fail.

    The binder is moved ``offset`` angstroms along the axis running from the
    cleft midpoint through the binder's own centre of mass, which is the
    direction that takes it straight out of the groove.
    """
    model = PDBParser(QUIET=True).get_structure("m", pdb_path)[0]
    chains = {
        c.id: [r for r in c if r.id[0] == " " and r.resname in AA3]
        for c in model
    }
    chains = {k: v for k, v in chains.items() if v}
    binder_id = (
        binder_chain if binder_chain in chains
        else min(chains, key=lambda k: len(chains[k]))
    )
    target_ids = [k for k in chains if k != binder_id]

    binder_centre = np.mean(
        [a.coord for r in chains[binder_id] for a in r], axis=0
    )
    target_centre = np.mean(
        [a.coord for k in target_ids for r in chains[k] for a in r], axis=0
    )
    direction = binder_centre - target_centre
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        direction = np.array([1.0, 0.0, 0.0])
        norm = 1.0
    shift = (direction / norm) * offset

    moved = []
    for r in chains[binder_id]:
        copied = copy.deepcopy(r)
        copied.parent = None
        for atom in copied:
            atom.set_coord(atom.coord + shift)
        moved.append(copied)

    path = f"{workdir}/control_offsite.pdb"
    _write([chains[k] for k in target_ids] + [moved], path)
    displaced_chain = chr(65 + len(target_ids))
    return score(
        path, reference, label=f"control: off-site (+{offset:.0f} A)",
        binder_chain=displaced_chain, **score_kwargs
    )


def run_controls(reference, design_pdb=None, offset=DEFAULT_OFFSET,
                 workdir=".", binder_chain=None, **score_kwargs):
    """Both controls. Returns (results, ok) where ok is True if both behaved.

    ``binder_chain`` names the binder inside ``design_pdb``. The controls
    choose their own binder chain in the structures they write, so it is not
    forwarded to scoring.
    """
    results = [positive_control(reference, workdir=workdir, **score_kwargs)]
    if design_pdb:
        results.append(
            offsite_control(design_pdb, reference, offset=offset,
                            workdir=workdir, binder_chain=binder_chain,
                            **score_kwargs)
        )

    ok = results[0].verdict.startswith("PASS")
    if len(results) > 1:
        ok = ok and not results[1].bridges
    return results, ok
