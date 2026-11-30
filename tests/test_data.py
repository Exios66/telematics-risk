import pytest

from telematics_risk import config as C
from telematics_risk import data


def test_cached_csv_is_rehashed(tmp_path):
    (tmp_path / C.DATA_FILE).write_text("tampered\n")
    with pytest.raises(ValueError, match="Checksum mismatch for cached"):
        data.download(tmp_path)


def test_doubling_step_matches_log_for_large_values_only():
    import numpy as np

    from telematics_risk.realdata import doubling_step

    assert doubling_step(20_000) == pytest.approx(np.log(2), abs=1e-4)
    assert doubling_step(1.0) == pytest.approx(np.log(3 / 2))
    assert doubling_step(0.1) < 0.1  # a doubling near zero barely moves log1p
