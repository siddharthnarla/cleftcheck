"""Command line entry point."""

from __future__ import annotations

import argparse
import csv
import sys

from .controls import run_controls
from .reference import Reference
from .scoring import MAX_VALID_RMSD, score_all

COLUMNS = [
    "design", "n_target_chains", "binder_length", "rmsd", "wall_a", "wall_b",
    "bridges", "occlusion_pct", "clashes_free_protomer",
    "interface_hydrophobic_pct", "iptm", "interface_pae", "binder_plddt",
    "verdict", "error",
]


def _table(rows):
    header = [c for c in COLUMNS]
    data = [[("" if getattr(r, c) is None else str(getattr(r, c)))
             for c in header] for r in rows]
    widths = [
        max(len(header[i]), *(len(d[i]) for d in data)) if data
        else len(header[i])
        for i in range(len(header))
    ]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths))]
    lines.append("  ".join("-" * w for w in widths))
    for d in data:
        lines.append("  ".join(v.ljust(w) for v, w in zip(d, widths)))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="cleftcheck",
        description=(
            "Score designed binders against an inter-protomer cleft of a "
            "symmetric multimer."
        ),
    )
    parser.add_argument("models", nargs="*", help="predicted complex PDB files")
    parser.add_argument(
        "-r", "--reference", required=True,
        help="experimental receptor-multimer complex (biological assembly)",
    )
    parser.add_argument(
        "--receptor-chain", default=None,
        help="chain id of the receptor; default picks the most cysteine-rich "
             "chain, which suits TNF-receptor-superfamily structures",
    )
    parser.add_argument(
        "--target-chains", default=None,
        help="comma-separated chain ids of the multimer protomers",
    )
    parser.add_argument(
        "--binder-chain", default=None,
        help="chain id of the binder in each model; default is the shortest",
    )
    parser.add_argument("-o", "--out", default=None, help="write results CSV")
    parser.add_argument(
        "--controls", action="store_true",
        help="run the positive and negative controls and report whether the "
             "scorer is calibrated",
    )
    parser.add_argument(
        "--offset", type=float, default=25.0,
        help="displacement for the off-site negative control, in angstroms",
    )
    parser.add_argument(
        "--workdir", default=".", help="where control PDBs are written",
    )
    args = parser.parse_args(argv)

    targets = args.target_chains.split(",") if args.target_chains else None
    reference = Reference.from_pdb(
        args.reference,
        receptor_chain=args.receptor_chain,
        target_chains=targets,
    )
    print(reference.summary(), file=sys.stderr)
    print(file=sys.stderr)

    rows = []
    if args.controls:
        control_rows, ok = run_controls(
            reference,
            design_pdb=args.models[0] if args.models else None,
            offset=args.offset,
            workdir=args.workdir,
            binder_chain=args.binder_chain,
        )
        rows += control_rows
        verdict = "calibrated" if ok else "NOT CALIBRATED"
        print(f"controls: {verdict}", file=sys.stderr)
        if not ok:
            print(
                "the positive control must pass and the negative control must "
                "not bridge; do not trust the scores below",
                file=sys.stderr,
            )

    if args.models:
        rows += score_all(
            args.models, reference, binder_chain=args.binder_chain
        )

    if not rows:
        parser.error("nothing to score: pass model PDBs, --controls, or both")

    print(_table(rows))

    scored = [r for r in rows if not r.design.startswith("control")]
    valid = [r for r in scored if r.rmsd == r.rmsd and r.rmsd <= MAX_VALID_RMSD]
    if scored:
        bridging = sum(1 for r in valid if r.bridges)
        print(
            f"\n{bridging}/{len(valid)} valid models bridge the cleft "
            f"({len(scored) - len(valid)} excluded: target misbuilt)"
        )

    if args.out:
        with open(args.out, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].as_dict()))
            writer.writeheader()
            for r in rows:
                writer.writerow(r.as_dict())
        print(f"wrote {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
