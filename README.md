# cleftcheck

Score designed protein binders against an inter-protomer cleft of a symmetric multimer.

Many cytokine and ligand targets are obligate homotrimers — TNF-α, TL1A, TRAIL, CD40L, RANKL — and their receptors bind in the groove between two adjacent subunits rather than on any single subunit. A binder aimed at that site has to span both walls. Confirming that it does is harder than it looks, and two of the ways it goes wrong are silent.

This package handles those two cases. It does not try to be a general binder-validation suite; [binderqc](https://pypi.org/project/binderqc/), [binderscope](https://github.com/jufercar/binderscope) and Rosetta's InterfaceAnalyzer already cover interface quality, developability and ranking, and they do it better. Use this alongside them when your target is symmetric.

## The problem

**The protomers are identical, so chain order tells you nothing.**

In a reference complex of a receptor bound to a homotrimer, the receptor sits between one specific pair of subunits. Nothing in the PDB file marks which pair. Taking the first two chains is a guess, and on PDB 3K51 — the DcR3–TL1A complex this package was written against — it is the wrong guess: the receptor flanks protomers 2 and 0, and protomer 1 touches it nowhere.

The consequence is not an error message. Occlusion is computed against a groove the receptor never occupied, so a binder correctly sitting in the real cleft reports near-zero burial. The design looks like a failure. In the project this came from, that cost four months and seven design strategies that were all working.

**Residue numbers drift; positions do not.**

Epitope residues recorded as author residue numbers stop matching as soon as a model is renumbered, which contig-based design pipelines do by default. The comparison still runs. It just silently finds nothing, and one wall of the cleft reports zero contacts while the other looks fine.

Here, cleft membership is determined by counting heavy-atom contacts, and wall residues are stored as positional indices into each protomer.

## Install

```bash
pip install cleftcheck
```

Depends on Biopython and NumPy. No PyRosetta, no GPU.

## Use

```bash
cleftcheck --reference 3K51.pdb --controls model_*.pdb -o scores.csv
```

```
protomers: 3  receptor contacts: [50, 0, 76]
cleft: protomers 2 and 0  free protomer: 1
epitope: 30 receptor residues, 1029 A^2 buried
walls: 18 residues on protomer 2, 11 on protomer 0

controls: calibrated
```

```python
from cleftcheck import Reference, score, run_controls

reference = Reference.from_pdb("3K51.pdb")       # biological assembly
print(reference.summary())

rows, calibrated = run_controls(reference, design_pdb="model_001.pdb")
assert calibrated

result = score("model_001.pdb", reference)
print(result.bridges, result.occlusion_pct, result.verdict)
```

The receptor is identified as the most cysteine-rich chain, which works for TNF-receptor-superfamily ectodomains. For anything else pass `--receptor-chain`.

## What it reports

| field | meaning |
|---|---|
| `rmsd` | fit of the model's target chains onto the reference, after trying every chain assignment. Above 3 Å means the predictor built the target itself wrong, so the model says nothing about the binder — those rows are excluded, not scored |
| `wall_a`, `wall_b` | native epitope residues contacted on each wall |
| `bridges` | both walls engaged |
| `occlusion_pct` | fraction of the receptor's own footprint buried, bounded by what the receptor itself buries |
| `clashes_free_protomer` | binder atoms colliding with the subunit it should not touch |
| `interface_pae` | from a ColabFold scores JSON sitting next to the PDB, if present |

`rmsd` deserves a note. In a homotrimer the predictor may build a non-native arrangement of the target subunits themselves. The binder can then appear to bridge a groove that does not exist in the real protein. Excluding those models is not cosmetic — in the original project, folding against two protomers gave 2 of 10 bridging, and the eight failures were all misbuilt targets. Refolding with all three protomers present gave 10 of 10.

## Controls

Run them. `--controls` does both.

**Positive** — the native receptor pushed back through the scorer as if it were a candidate. It must pass. If the real receptor does not score as binding its own site, the measurement is broken and nothing else means anything.

**Negative** — a real binder translated 25 Å out of the groove. It must fail.

One control that does *not* work, documented here because it is a tempting mistake: permuting the binder's residues among their own positions. It destroys the sequence-structure relationship while holding composition fixed, which sounds like a good negative control. But the chain still fills the groove, so it scores as blocking — correctly. A scrambled-in-place control that passes is not evidence the scorer is broken. There is a test in this repo asserting it still passes, so that nobody re-derives the wrong conclusion later.

## Limitations

- Geometry only. It says where a binder sits, not whether it binds. Affinity needs energy terms or experiment.
- Needs an experimental reference complex. Without a structure of something bound to the cleft, there is no footprint to compare against.
- Occlusion uses Shrake-Rupley on static structures. No flexibility, no solvation.
- Tested on TNF-superfamily trimers. Other symmetries should work but have not been checked.
- Receptor copies are spotted by cysteine content, which works for TNF-receptor-superfamily ectodomains against their ligands. For a target whose receptor is not cysteine-rich, pass `--receptor-chain` and `--target-chains` explicitly.

## Biological assemblies split across models

Some assemblies, PDB 3K51 among them, store each protomer-receptor pair as a separate `MODEL` record with repeated chain ids. Reading only the first model gives one protomer and no cleft; reading all of them gives the real trimer plus two extra copies of the receptor under chain ids that collide. This package merges the models and then removes the extra receptor copies, so the protomer count comes out at three either way.

## Origin

Written for a de novo binder design project targeting TL1A for Crohn's disease, after the original validation code reported seven consecutive failures that turned out to be two bugs in the scorer rather than seven bad designs.

## License

MIT
