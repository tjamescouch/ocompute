"""Video: the packed frame, the denoiser against ffmpeg's own, and whole files."""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest

import ocompute as oc
from ocompute import video
from ocompute.runtime import runtime

ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs ffmpeg")


def targets():
    metal = runtime().router.backends["metal"].probe().available
    return ["cpu", "oracle"] + (["(metal, strict=true)"] if metal else [])


def ff(*cmd, data=None):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *cmd], input=data, stdout=subprocess.PIPE, check=True).stdout


def frame(fmt, seed=0):
    """A smooth picture with noise on it."""
    rng, out = np.random.default_rng(seed), []
    for h, w in fmt.shapes:
        y, x = np.mgrid[:h, :w]
        a = 120 + 60 * np.sin(x / 9) + 40 * (y > h // 2) + rng.normal(0, 12, (h, w))
        out.append(np.clip(a, 0, 255) * 2 ** (fmt.depth - 8))
    return np.concatenate([a.astype(np.uint8 if fmt.depth == 8 else np.uint16).ravel() for a in out])


def words(a):
    b = a.tobytes()
    return np.frombuffer(b + b"\0" * (-len(b) % 4), np.uint32)


def compute(fn, fmt, a, via):
    g, made = video.frame_graph(fn, fmt)
    out = np.asarray(runtime().run(g, [words(a)], via).value).tobytes()[:made.nbytes]
    return np.frombuffer(out, a.dtype), made


@pytest.mark.parametrize("depth", [8, 10])
@pytest.mark.parametrize("via", targets())
def test_a_frame_survives_packing(via, depth):
    fmt = video.Format(((7, 5), (4, 3), (4, 3)), depth)  # 59 samples: the last word is part empty
    a = np.random.default_rng(1).integers(0, 2**depth, fmt.samples).astype(np.uint8 if depth == 8 else np.uint16)
    out, made = compute(lambda *p: p, fmt, a, via)
    assert made == fmt and np.array_equal(out, a)


def test_results_are_rounded_and_kept_in_range():
    fmt = video.Format(((1, 4),))
    out, _ = compute(lambda y: y * 2.0 - 100.4, fmt, np.array([0, 60, 100, 200], np.uint8), "cpu")
    assert out.tolist() == [0, 20, 100, 255]


@ffmpeg
@pytest.mark.parametrize("via", targets())
@pytest.mark.parametrize("strength,patch,research", [(6, 7, 15), (3, 5, 9), (3, 3, 5)])
def test_the_denoiser_gives_ffmpegs_answer(via, strength, patch, research):
    fmt = video.Format(((48, 64), (24, 32), (24, 32)))
    a = frame(fmt)
    out, _ = compute(video.nlmeans(strength, patch, research), fmt, a, via)
    raw = ("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "64x48")
    want = np.frombuffer(ff(*raw, "-i", "-", "-vf", f"nlmeans=s={strength}:p={patch}:r={research}", *raw[:4], "-", data=a.tobytes()), np.uint8)
    d = np.abs(out.astype(int) - want)
    assert d.max() <= 1 and (d > 0).mean() < 2e-3  # a tie in rounding may go either way
    assert (out != a).mean() > 0.1


def test_ten_bits_give_the_same_picture_as_eight():
    fmt = video.Format(((40, 40),))
    a = frame(fmt)
    eight, _ = compute(video.nlmeans(6), fmt, a, "cpu")
    ten, _ = compute(video.nlmeans(6), video.Format(fmt.shapes, 10), a.astype(np.uint16) * 4, "cpu")
    assert np.abs(ten / 4 - eight).max() <= 0.625


def test_settings_that_make_no_sense_are_refused():
    for bad in ({"patch": 4}, {"research": 1}, {"strength": 0}):
        with pytest.raises(ValueError):
            video.nlmeans(**bad)


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", path], capture_output=True, check=True)
    return {s["codec_type"]: s for s in json.loads(r.stdout)["streams"]}


@pytest.fixture
def clip(tmp_path):
    path = str(tmp_path / "in.mkv")
    ff("-f", "lavfi", "-i", "testsrc2=s=64x48:r=25,noise=alls=20:allf=t", "-f", "lavfi", "-i", "sine=440", "-t", "0.4", "-pix_fmt", "yuv420p",
       "-c:v", "ffv1", "-c:a", "pcm_s16le", path)
    return path


LOSSLESS = ["-c:v", "ffv1"]


@ffmpeg
def test_a_file_goes_through_whole(clip, tmp_path):
    out = str(tmp_path / "out.mkv")
    rep = video.apply(lambda y, u, v: (255.0 - y, u, v), clip, out, "cpu", encode=LOSSLESS)
    s = probe(out)
    assert rep.frames == int(s["video"]["nb_read_frames"]) == 10 and rep.targets == {"cpu": 10}
    assert s["audio"]["codec_name"] == "pcm_s16le" and s["video"]["avg_frame_rate"] == "25/1"
    a, b = (np.frombuffer(ff("-i", p, "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"), np.uint8).reshape(10, -1) for p in (clip, out))
    y = 64 * 48
    assert np.array_equal(b[:, :y], 255 - a[:, :y]) and np.array_equal(b[:, y:], a[:, y:])
    assert sorted(os.listdir(tmp_path)) == ["in.mkv", "out.mkv"]


@ffmpeg
def test_the_picture_may_change_size(clip, tmp_path):
    out = str(tmp_path / "small.mkv")
    video.apply(lambda *p: tuple(a[::2, ::2] for a in p), clip, out, "cpu", encode=LOSSLESS)
    assert (probe(out)["video"]["width"], probe(out)["video"]["height"]) == (32, 24)


@ffmpeg
def test_a_phone_video_on_its_side_comes_out_upright(clip, tmp_path):
    side, out = str(tmp_path / "side.mp4"), str(tmp_path / "out.mkv")
    ff("-i", clip, "-c:v", "mpeg4", "-an", str(tmp_path / "flat.mp4"))
    ff("-display_rotation", "90", "-i", str(tmp_path / "flat.mp4"), "-c", "copy", side)
    video.apply(lambda *p: p, side, out, "cpu", encode=LOSSLESS)
    assert (probe(out)["video"]["width"], probe(out)["video"]["height"]) == (48, 64)
    assert not probe(out)["video"].get("side_data_list")


@ffmpeg
def test_failures_are_explained_and_leave_nothing_behind(clip, tmp_path):
    out, text = str(tmp_path / "out.mkv"), tmp_path / "text.mp4"
    text.write_text("not a video")
    keep = sorted(os.listdir(tmp_path))
    same = lambda *p: p  # noqa: E731
    with pytest.raises(video.VideoError, match="no video"):
        video.apply(same, str(text), out, "cpu")
    with pytest.raises(video.VideoError, match="could not write"):
        video.apply(same, clip, out, "cpu", encode=["-c:v", "nosuch"])
    with pytest.raises(video.VideoError, match="replace the input"):
        video.apply(same, clip, clip, "cpu", overwrite=True)
    with pytest.raises(oc.IRError):
        video.apply(lambda y, u, v: (y > 1.0, u, v), clip, out, "cpu")
    assert sorted(os.listdir(tmp_path)) == keep
    shutil.copy(clip, out)
    with pytest.raises(video.VideoError, match="exists"):
        video.apply(same, clip, out, "cpu")


@ffmpeg
def test_the_command_line(clip, tmp_path, capsys):
    out = str(tmp_path / "out.mkv")
    assert video.main([clip, out, "--via", "cpu", "--frames", "3", "--research", "5", "--", *LOSSLESS]) == 0
    assert "3 frames of 64x48" in capsys.readouterr().out and probe(out)["video"]["nb_read_frames"] == "3"
    assert video.main([clip, out, "--via", "cpu"]) == 1 and "exists" in capsys.readouterr().err
