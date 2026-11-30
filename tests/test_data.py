import pytest

from telematics_risk import config as C
from telematics_risk import data


def test_cached_csv_is_rehashed(tmp_path):
    (tmp_path / C.DATA_FILE).write_text("tampered\n")
    with pytest.raises(ValueError, match="Checksum mismatch for cached"):
        data.download(tmp_path)
