Development Workflow
====================

This repository is easiest to work on with a conda environment, CODAS3
installed into that environment, and both pycurrents and pysadcp installed in
editable mode.

Quick start
-----------

From the repository root::

    ./scripts/dev/bootstrap_conda_env.sh

That script will:

1. create or update the conda environment defined in ``environment.dev.yml``;
2. build and install CODAS3 into that environment with ``--python_env``;
3. install pycurrents in editable mode (if available in this checkout);
4. install this repository in editable mode.

After that, changes under ``pysadcp/`` are picked up immediately by the active
environment because the package is installed with ``pip install -e .``.

Useful commands
---------------

Activate the environment::

    conda activate pysadcp-dev

Run the fast checks::

    ./scripts/dev/run_dev_checks.sh

Run only the fast unit tests::

    python -m pytest -m "not integration"

Run the integration smoke tests against the bundled sample database::

    python -m pytest -m integration

Run a few representative L1 processing cases manually::

    python scripts/dev/smoke_l1_cases.py

What gets exercised
-------------------

The workflow covers three levels of feedback:

1. pure helper behavior such as metadata parsing and database list discovery;
2. import and packaging behavior through editable installs;
3. an end-to-end smoke pass over the sample CODAS database in ``data/codas_dbs``.

Representative cases in the smoke script are:

1. reading a single CODAS block database path;
2. directory-based database discovery;
3. reading the bundled ``*_long.nc`` file path;
4. running the L1 processor with default settings;
5. running the L1 processor with stricter thresholds to exercise alternate paths.

Notes
-----

The development workflow assumes that CODAS3 and pycurrents are available in
the active conda environment. The bootstrap script installs them so code
changes in this repo can be tested without needing a separate external
checkout of those projects.

If you rebuild CODAS3 or pycurrents C extensions after changing their source,
rerun::

    ./scripts/dev/bootstrap_conda_env.sh
