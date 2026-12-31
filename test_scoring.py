"""Tests run against a synthetic complex, so no network or PDB download."""

import pytest

from cleftcheck import Reference, run_controls, score

from .make_synthetic import build, build_binder


@pytest.fixture(scope="module")
def paths(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic")
    ref = build(d / "reference.pdb")
    design = build_binder(d / "design.pdb", ref)
    return {"dir": d, "reference": ref, "design": design}


@pytest.fixture(scope="module")
def reference(paths):
    return Reference.from_pdb(paths["reference"])


def test_receptor_detected_without_being_told(reference):
    """The cysteine-rich chain is identified as the receptor."""
    assert len(reference.receptor) == 44


def test_cleft_is_found_not_assumed(reference):
    """The receptor flanks protomers 0 and 2, not the first two chains.

    This is the failure that motivated the package. An implementation that
    takes the first two target chains gets protomer 1 — which touches the
    receptor nowhere — and reports zero occlusion for a binder that is in
    fact sitting in the groove.
    """
    assert set(reference.cleft) == {0, 2}
    assert reference.free_protomer == 1
    assert reference.contacts_per_protomer[1] == 0


def test_explicit_receptor_chain_matches_autodetection(paths):
    auto = Reference.from_pdb(paths["reference"])
    named = Reference.from_pdb(paths["reference"], receptor_chain="D")
    assert auto.cleft == named.cleft
    assert auto.epitope == named.epitope


def test_epitope_and_walls_are_non_empty(reference):
    assert len(reference.epitope) > 10
    assert reference.native_buried_area > 100
    wall_a, wall_b = reference.wall_sizes
    assert wall_a > 5 and wall_b > 5


def test_walls_are_positional_indices(reference):
    """Wall residues are indices into each protomer, so renumbering is safe."""
    for indices in reference.walls.values():
        for i in indices:
            assert isinstance(i, int)
            assert 0 <= i < len(reference.protomers[0])


def test_design_in_the_groove_bridges(paths, reference):
    result = score(paths["design"], reference)
    assert not result.error
    assert result.rmsd < 3.0
    assert result.bridges
    assert result.wall_a_n > 0 and result.wall_b_n > 0
    assert result.occlusion_pct > 30
    assert result.verdict == "PASS"


def test_occlusion_cannot_exceed_one_hundred(paths, reference):
    """Bounded by what the native receptor buries.

    An unbounded ratio reports above 100% for a binder that sits deeper than
    the receptor, which reads as an error rather than as a good result.
    """
    result = score(paths["design"], reference)
    assert 0 <= result.occlusion_pct <= 100


def test_positive_control_passes(reference, paths):
    rows, ok = run_controls(reference, workdir=str(paths["dir"]))
    native = rows[0]
    assert native.rmsd == pytest.approx(0.0, abs=1e-6)
    assert native.bridges
    assert native.verdict.startswith("PASS")
    assert ok


def test_offsite_control_fails(reference, paths):
    rows, ok = run_controls(
        reference, design_pdb=paths["design"], workdir=str(paths["dir"])
    )
    displaced = rows[1]
    assert not displaced.bridges
    assert displaced.occlusion_pct < 15
    assert ok, "positive must pass and negative must not bridge"


def test_scrambled_in_place_is_not_a_valid_negative_control(paths, reference):
    """Permuting residues in place leaves the chain in the groove.

    Documented as a test because it is an easy mistake: the control looks
    rigorous, passes anyway, and the natural conclusion is that the scorer is
    broken. The scorer is right — a chain occupying the groove does occlude
    the epitope, whatever order its residues are in.
    """
    import copy
    import random

    import numpy as np
    from Bio.PDB import PDBParser

    from cleftcheck.controls import _write
    from cleftcheck.reference import AA3, residues

    model = PDBParser(QUIET=True).get_structure("m", paths["design"])[0]
    chains = {c.id: residues(c) for c in model}
    binder_id = min(chains, key=lambda k: len(chains[k]))

    scrambled = [copy.deepcopy(r) for r in chains[binder_id]]
    centres = [
        np.mean([a.coord for a in r], axis=0) for r in scrambled
    ]
    random.Random(0).shuffle(centres)
    for res, target in zip(scrambled, centres):
        shift = target - np.mean([a.coord for a in res], axis=0)
        for atom in res:
            atom.set_coord(atom.coord + shift)
        res.parent = None

    out = paths["dir"] / "scrambled.pdb"
    _write(
        [chains[k] for k in chains if k != binder_id] + [scrambled], str(out)
    )
    result = score(
        str(out), reference, binder_chain=chr(65 + len(chains) - 1)
    )
    assert result.occlusion_pct > 30, (
        "a scrambled-in-place chain still fills the groove; if this ever "
        "fails, the occlusion measurement has changed meaning"
    )


def test_chain_order_does_not_change_the_result(paths, reference, tmp_path):
    """Scores are invariant to how the predictor happened to order chains."""
    from Bio.PDB import PDBParser

    from cleftcheck.controls import _write
    from cleftcheck.reference import residues

    model = PDBParser(QUIET=True).get_structure("m", paths["design"])[0]
    chains = {c.id: residues(c) for c in model}
    binder_id = min(chains, key=lambda k: len(chains[k]))
    targets = [k for k in chains if k != binder_id]

    shuffled = tmp_path / "shuffled.pdb"
    _write(
        [chains[k] for k in reversed(targets)] + [chains[binder_id]],
        str(shuffled),
    )

    original = score(paths["design"], reference)
    reordered = score(str(shuffled), reference, binder_chain="D")
    assert reordered.bridges == original.bridges
    assert reordered.occlusion_pct == pytest.approx(
        original.occlusion_pct, abs=0.5
    )


def test_single_chain_target_is_rejected(tmp_path, paths):
    """A receptor touching one subunit is not this tool's problem."""
    from Bio.PDB import PDBParser

    from cleftcheck.controls import _write
    from cleftcheck.reference import residues

    model = PDBParser(QUIET=True).get_structure("r", paths["reference"])[0]
    chains = {c.id: residues(c) for c in model}
    # Protomer B never touches the receptor; pair it with another copy of
    # itself so the receptor has only one real partner.
    out = tmp_path / "single.pdb"
    _write([chains["B"], chains["B"], chains["D"]], str(out))
    with pytest.raises(ValueError, match="only one protomer"):
        Reference.from_pdb(str(out), receptor_chain="C")


def test_too_few_chains_is_rejected(tmp_path, paths):
    from Bio.PDB import PDBParser

    from cleftcheck.controls import _write
    from cleftcheck.reference import residues

    model = PDBParser(QUIET=True).get_structure("r", paths["reference"])[0]
    chains = {c.id: residues(c) for c in model}
    out = tmp_path / "two.pdb"
    _write([chains["A"], chains["D"]], str(out))
    with pytest.raises(ValueError, match="at least 3"):
        Reference.from_pdb(str(out))


def test_extra_receptor_copies_are_not_counted_as_protomers(tmp_path):
    """A biological assembly with one receptor per cleft still gives 3 protomers.

    PDB 3K51 has three copies of DcR3 around the TL1A trimer. Treating the
    two unscored copies as protomers inflates the permutation search sixfold
    and lets a receptor copy be chosen as the 'free protomer' whose clashes
    are checked, which measures nothing.
    """
    from .make_synthetic import build

    path = build(tmp_path / "three_receptors.pdb", receptor_copies=3)
    ref = Reference.from_pdb(path)

    assert len(ref.protomers) == 3, (
        f"expected 3 protomers, got {len(ref.protomers)} — receptor copies "
        "are leaking into the target list"
    )
    assert ref.free_protomer in (0, 1, 2)
    # Exactly one protomer is untouched by the scored receptor copy.
    assert ref.contacts_per_protomer.count(0) == 1


def test_assembly_split_across_models(tmp_path):
    """Three MODEL records, each with one protomer and one receptor copy.

    This is how PDB 3K51 ships. Merging the models is correct — it is the
    only way to get all three protomers — but it also pulls in three copies
    of the receptor under repeated chain ids. Cysteine content separates
    them: the receptor ectodomain is cysteine-rich, the ligand is not.
    """
    from .make_synthetic import build_multimodel

    path = build_multimodel(tmp_path / "assembly.pdb")
    ref = Reference.from_pdb(path)

    assert len(ref.protomers) == 3, (
        f"expected 3 protomers, got {len(ref.protomers)}"
    )
    assert ref.contacts_per_protomer.count(0) == 1
    assert ref.free_protomer in (0, 1, 2)
    wall_a, wall_b = ref.wall_sizes
    assert wall_a > 5 and wall_b > 5
