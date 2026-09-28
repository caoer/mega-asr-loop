import pytest

from mega_asr_loop import quality as Q
from synthaudio import empty, speechlike


@pytest.mark.parametrize("snr", [5, 15, 30])
def test_snr_within_1db_of_construction(tmp_path, snr):
    q = Q.measure(speechlike(tmp_path / f"s{snr}.wav", snr, noise_dbfs=-45))
    assert q["error"] is None and q["method"] == Q.METHOD
    assert abs(q["snr_db"] - snr) <= 1.0, q
    assert abs(q["noise_dbfs"] - -45) <= 1.0 and q["noise_method"] == "vad"
    assert 4.0 <= q["speech_s"] <= 5.5  # three 1.5 s bursts
    assert q["clip_n"] == 0 and q["clip_runs"] == 0
    assert q["srmr"] is not None and q["bw_edge_hz"] == 8000


def test_clipping_counted(tmp_path):
    q = Q.measure(speechlike(tmp_path / "c.wav", 20, clip=True))
    assert q["clip_n"] > 0 and q["clip_runs"] > 0


@pytest.mark.parametrize("make, reason", [
    (lambda d: empty(d / "zero.wav"), "too short: 0 samples"),
    (lambda d: (d / "junk.wav").write_bytes(b"RIFF\0\0\0\0WAVEjunk") and d / "junk.wav", "unreadable"),
    (lambda d: d / "missing.wav", "unreadable"),
    (lambda d: None, "no audio file"),
])
def test_bad_file_is_an_error_row_not_a_crash(tmp_path, make, reason):
    q = Q.measure(make(tmp_path))
    assert q["error"].startswith(reason)
    assert q["method"] == Q.METHOD and q["snr_db"] is None and set(q) == {*Q.KEYS, "method"}


def test_other_sample_rate_refused(tmp_path):
    import numpy as np
    import soundfile as sf
    p = tmp_path / "44k.wav"
    sf.write(p, np.zeros(44100, np.int16), 44100, subtype="PCM_16")
    assert Q.measure(p)["error"] == "sample rate 44100, need 16000"


def test_one_worker_and_eight_give_identical_rows(tmp_path):
    paths = [str(speechlike(tmp_path / f"w{i}.wav", 3 + 3 * i, seed=i, dur_s=6 + i)) for i in range(9)]
    paths.insert(4, str(empty(tmp_path / "zero.wav")))
    one = Q.measure_many(paths, workers=1)
    eight = Q.measure_many(paths, workers=8)
    assert one == eight
    assert [r["error"] is None for r in one] == [p != paths[4] for p in paths]
