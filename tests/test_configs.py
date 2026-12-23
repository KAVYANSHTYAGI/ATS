"""Every shipped config must load, with numbers where numbers are expected, and its loss must build."""
from pathlib import Path

import pytest

from atl.objectives import build
from atl.train.trainer import TrainConfig

CONFIGS = sorted(Path(__file__).resolve().parents[1].joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_loads(path):
    cfg = TrainConfig.from_yaml(path)
    assert isinstance(cfg.lr, float)
    build(**cfg.loss)


def test_test_sequences_match_benchmark_timestamps():
    from atl.data.dsec import TEST_SEQS
    csv = Path(__file__).resolve().parents[1] / "scripts" / "data" / "test_timestamps"
    assert sorted(TEST_SEQS) == sorted(p.stem for p in csv.glob("*.csv"))
