import pytest

from src.config import load_config, repo_root


@pytest.fixture(scope="session")
def cfg():
    return load_config(repo_root() / "configs" / "pilot.json")
