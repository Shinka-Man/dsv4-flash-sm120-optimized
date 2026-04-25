#!/usr/bin/env python3
"""Merge multiple Lna-Lab autotune JSONs into one combined config.

Each input JSON has shape {"batch_size_str": {<config>}}.
Merge by union; later inputs override earlier on key collision.

Usage:
    python3 merge_autotune_jsons.py output.json input1.json input2.json [...]

For Phase 1 + Phase 2 + ... merge:
    python3 merge_autotune_jsons.py /tmp/dsv4_merged_tune/E=256,N=512,...,fp8_w8a8,block_shape=[128, 128].json \\
        /tmp/dsv4_parallel_tune_out/E=256,N=512*.json \\
        /tmp/dsv4_phase2_tune_out/E=256,N=512*.json
"""
import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    out_path = Path(sys.argv[1])
    in_paths = [Path(p) for p in sys.argv[2:]]

    merged = {}
    src_for_key = {}
    for p in in_paths:
        if not p.exists():
            print(f"WARN: {p} does not exist, skipping", file=sys.stderr)
            continue
        with p.open() as f:
            data = json.load(f)
        for k, v in data.items():
            if k in merged:
                print(f"NOTE: batch_size {k} overridden by {p} (was from {src_for_key[k]})")
            merged[k] = v
            src_for_key[k] = p.name

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_merged = {k: merged[k] for k in sorted(merged.keys(), key=lambda x: int(x))}
    with out_path.open("w") as f:
        json.dump(sorted_merged, f, indent=4)
        f.write("\n")
    print(f"Wrote {len(sorted_merged)} batch configs to {out_path}")
    print(f"  batch_sizes: {sorted(int(k) for k in sorted_merged)}")


if __name__ == "__main__":
    main()
