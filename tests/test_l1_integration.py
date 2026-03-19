from pathlib import Path

import pytest


pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("source_kind", "source_factory", "run_kwargs"),
    [
        ("single-db", lambda sample_db, sample_db_dir, sample_long_nc: str(sample_db), {}),
        ("directory", lambda sample_db, sample_db_dir, sample_long_nc: str(sample_db_dir) + "/", {}),
        ("long-nc", lambda sample_db, sample_db_dir, sample_long_nc: str(sample_long_nc), {"in_nc": True, "out_nc": False}),
    ],
)
def test_run_params_discovers_inputs(
    source_kind,
    source_factory,
    run_kwargs,
    sample_db: Path,
    sample_db_dir: Path,
    sample_long_nc: Path,
    tmp_path: Path,
):
    pytest.importorskip("pycurrents.codas")
    from pysadcp.process_codas_dbs_L1 import RunParams

    source = source_factory(sample_db, sample_db_dir, sample_long_nc)
    params = RunParams(source, str(tmp_path / source_kind), out_fname=source_kind, **run_kwargs)

    assert len(params.dbslist) >= 1
    assert params.output_files_ids[0].endswith(".npz")


def test_loop_proc_dbs_smoke_runs_on_sample_database(sample_db: Path):
    pytest.importorskip("pycurrents.codas")
    from pysadcp.process_codas_dbs_L1 import loop_proc_dbs

    lut, ts_lut = loop_proc_dbs([str(sample_db)], 3.0, 2.0, 50.0, 6.0, 0.2, 0.5)

    assert lut.dtype.names is not None
    assert ts_lut.dtype.names is not None
    assert "seg_data" in lut.dtype.names
    assert "ts_data" in ts_lut.dtype.names
    assert len(lut) + len(ts_lut) > 0


def test_loop_proc_dbs_handles_stricter_thresholds(sample_db: Path):
    pytest.importorskip("pycurrents.codas")
    from pysadcp.process_codas_dbs_L1 import loop_proc_dbs

    lut, ts_lut = loop_proc_dbs([str(sample_db)], 4.0, 1.0, 100.0, 8.0, 0.1, 0.4)

    assert lut.dtype.names is not None
    assert ts_lut.dtype.names is not None
