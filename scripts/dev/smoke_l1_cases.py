#!/usr/bin/env python

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run representative L1 smoke cases against bundled sample data."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".tmp/dev-smoke"),
        help="Directory where temporary smoke outputs will be written.",
    )
    parser.add_argument(
        "--keep-output",
        action="store_true",
        help="Keep generated smoke outputs instead of deleting them at the end.",
    )
    return parser


def main() -> None:
    from pysadcp.process_codas_dbs_L1 import RunParams, loop_proc_dbs, save_lut

    parser = build_parser()
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    sample_db_dir = repo_root / "data" / "codas_dbs"
    sample_db = sample_db_dir / "02549" / "02549"
    sample_nc = sample_db_dir / "02549" / "02549_long.nc"
    output_dir = args.output_dir.resolve()
    tmp_root = repo_root / ".tmp"

    if output_dir.exists():
        try:
            output_dir.relative_to(tmp_root)
        except ValueError:
            raise ValueError(
                f"Refusing to delete output directory outside of {tmp_root}: {output_dir}"
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    cases = [
        {
            "name": "single-db-default",
            "source": str(sample_db),
            "params": {},
        },
        {
            "name": "directory-discovery",
            "source": str(sample_db_dir) + "/",
            "params": {},
        },
        {
            "name": "single-db-strict",
            "source": str(sample_db),
            "params": {"mas": 4.0, "tst": 1.0, "mtl": 100.0, "lts": 8.0, "rts": 0.1},
        },
        {
            "name": "netcdf-input",
            "source": str(sample_nc),
            "params": {"in_nc": True, "out_nc": False},
        },
    ]

    for case in cases:
        case_out = output_dir / case["name"]
        configs = RunParams(case["source"], str(case_out), out_fname=case["name"], **case["params"])
        lut, ts_lut = loop_proc_dbs(
            configs.dbslist,
            configs.mas,
            configs.tst,
            configs.mtl,
            configs.lts,
            configs.rts,
            configs.st_spd,
        )
        save_lut(configs.output_files_ids[0], lut)
        save_lut(configs.output_files_ids[1], ts_lut)
        print(f"{case['name']}: transects={len(lut)} stations={len(ts_lut)}")

    if not args.keep_output:
        try:
            output_dir.relative_to(tmp_root)
        except ValueError:
            raise ValueError(
                f"Refusing to delete output directory outside of {tmp_root}: {output_dir}"
            )
        shutil.rmtree(output_dir)


if __name__ == "__main__":
    main()
