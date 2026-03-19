from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_db(repo_root: Path) -> Path:
    db_path = repo_root / "data" / "codas_dbs" / "02549" / "02549"
    if not db_path.exists():
        pytest.skip(f"Sample CODAS database not available: {db_path}")
    return db_path


@pytest.fixture(scope="session")
def sample_db_dir(repo_root: Path) -> Path:
    db_dir = repo_root / "data" / "codas_dbs"
    if not db_dir.exists():
        pytest.skip(f"Sample CODAS database directory not available: {db_dir}")
    return db_dir


@pytest.fixture(scope="session")
def sample_bft(sample_db: Path) -> Path:
    bft_path = sample_db.with_suffix(".bft")
    if not bft_path.exists():
        pytest.skip(f"Sample BFT file not available: {bft_path}")
    return bft_path


@pytest.fixture(scope="session")
def sample_long_nc(sample_db: Path) -> Path:
    nc_path = sample_db.parent / "02549_long.nc"
    if not nc_path.exists():
        pytest.skip(f"Sample NetCDF file not available: {nc_path}")
    return nc_path
