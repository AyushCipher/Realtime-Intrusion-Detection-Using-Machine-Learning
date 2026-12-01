"""Build the deployment training file (site_train_combined.csv) from cleaned,
canonical-form datasets.

For each dataset: a seeded sample of at most --benign-cap BENIGN flows, and at
most --attack-cap flows per raw attack label (rare labels are kept whole). A
`dataset` column records the source. The benign cap is keyed on
attack_category, not the raw label, because datasets spell it differently
(LYCOS-IDS2017 writes "benign"). With the defaults and the three cleaned
datasets below it produces the 353,238-flow file the deployed model is trained
on (60,000 benign per dataset, 15 attack families).

Usage:
    python ml/scripts/build_site_train.py --out C:/nids_data/site_train_combined.csv \\
        cse=C:/nids_data/real_cicids2018_dedup.csv \\
        unsw=C:/nids_data/unsw_canonical_dedup.csv \\
        lycos=C:/nids_data/lycos2017_dedup_300k.csv
"""

from __future__ import annotations

import argparse

import pandas as pd


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("datasets", nargs="+", help="name=path pairs of canonical-form CSVs")
    p.add_argument("--out", required=True)
    p.add_argument("--benign-cap", type=int, default=60000)
    p.add_argument("--attack-cap", type=int, default=15000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    parts = []
    for spec in args.datasets:
        name, path = spec.split("=", 1)
        d = pd.read_csv(path)
        benign = d[d["attack_category"] == "BENIGN"]
        attacks = d[d["attack_category"] != "BENIGN"]
        benign = benign.sample(min(len(benign), args.benign_cap), random_state=args.seed)
        attacks = attacks.groupby("label", group_keys=False).apply(
            lambda g: g.sample(min(len(g), args.attack_cap), random_state=args.seed)
        )
        part = pd.concat([benign, attacks])
        part["dataset"] = name
        parts.append(part)
        print(f"{name}: {len(benign)} benign + {len(attacks)} attack flows")
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(df)} flows, {df['attack_category'].nunique() - 1} attack families")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
