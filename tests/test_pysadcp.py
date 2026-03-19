#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_read_meta_from_bft_parses_sample_metadata(sample_bft: Path):
    pytest.importorskip("pycurrents")
    from pysadcp.pysadcp import read_meta_from_bft

    cruise_id, instru_id, vessel_id, sac_id = read_meta_from_bft(str(sample_bft))

    assert cruise_id == "SKQ201400L601"
    assert instru_id == "os150nb"
    assert vessel_id == "R/V Sikuliaq"
    assert sac_id == "02549"


def test_directory_crawl_finds_sample_db(sample_db_dir: Path, sample_db: Path):
    pytest.importorskip("pycurrents")
    from pysadcp.pysadcp import directory_crawl_to_dblist

    dbs = directory_crawl_to_dblist(str(sample_db_dir) + "/")

    assert str(sample_db) in dbs


def test_load_dbs_list_accepts_directory_and_array_inputs(sample_db_dir: Path, sample_db: Path):
    pytest.importorskip("pycurrents")
    import numpy as np
    from pysadcp.process_codas_dbs_L1 import load_dbs_list

    from_dir = load_dbs_list(str(sample_db_dir) + "/", in_nc=False)
    from_array = load_dbs_list(np.array([str(sample_db)]), in_nc=False)

    assert str(sample_db) in from_dir
    assert from_array == [str(sample_db)]


def test_prep_out_dir_creates_expected_npz_paths(tmp_path: Path):
    pytest.importorskip("pycurrents")
    from pysadcp.process_codas_dbs_L1 import prep_out_dir

    transects_path, stations_path = prep_out_dir(str(tmp_path), "smoke", out_nc=False)

    assert transects_path.endswith("transects_smoke.npz")
    assert stations_path.endswith("stations_smoke.npz")
    assert tmp_path.exists()


