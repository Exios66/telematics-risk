import numpy as np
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


def test_fetch_sends_a_named_user_agent(tmp_path, monkeypatch):
    import io

    seen = {}

    def fake_urlopen(req, timeout=None):
        seen["ua"] = req.get_header("User-agent")
        return io.BytesIO(b"payload")

    monkeypatch.setattr(data.urllib.request, "urlopen", fake_urlopen)
    data.fetch("https://example.org/file", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == b"payload"
    assert seen["ua"] == data.USER_AGENT and not seen["ua"].startswith("Python-urllib")


def test_load_parses_floats_exactly(tmp_path, raw):
    # pandas' default parser misses the nearest double on some decimals, and which ones varies
    # by version; the file's own digits must come back unchanged
    rng = np.random.default_rng(0)
    df = raw[C.EXPECTED_COLUMNS].copy()
    df["Pct.drive.rush am"] = rng.uniform(0, 1, len(df))
    df.to_csv(tmp_path / "x.csv", index=False, float_format="%.17g")
    got = data.load(tmp_path / "x.csv")["Pct.drive.rush am"].to_numpy()
    assert (got == df["Pct.drive.rush am"].to_numpy()).all()
