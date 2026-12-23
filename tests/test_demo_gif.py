"""Demo GIF assembly (the browser part needs the real app and is run by hand)."""

from PIL import Image

from regqa import demo_gif


def test_sample_keeps_first_and_last():
    assert demo_gif.sample(list(range(10)), 4) == [0, 3, 6, 9]
    assert demo_gif.sample([1, 2], 4) == [1, 2]
    assert demo_gif.sample([1, 2, 3], 1) == [3]


def test_build_gif_resizes_and_keeps_durations(tmp_path):
    frames = [(Image.new("RGB", (1280, 800), c), ms) for c, ms in (("white", 500), ("navy", 900))]
    path = demo_gif.build_gif(frames, tmp_path / "demo.gif")
    im = Image.open(path)
    assert im.size == (960, 600) and im.n_frames == 2
    im.seek(1)
    assert im.info["duration"] == 900
