from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_db(repo_root: Path) -> Path:
    return repo_root / "data" / "codas_dbs" / "02549" / "02549"


@pytest.fixture(scope="session")
def sample_db_dir(repo_root: Path) -> Path:
    return repo_root / "data" / "codas_dbs"


@pytest.fixture(scope="session")
def sample_bft(sample_db: Path) -> Path:
    return sample_db.with_suffix(".bft")


@pytest.fixture(scope="session")
def sample_long_nc(sample_db: Path) -> Path:
    return sample_db.parent / "02549_long.nc"
