"""README GIFs: built from the saved reports, animated, light enough for GitHub."""

import pandas as pd
from PIL import Image

from regqa import readme_gifs


def test_hit_curve_counts_ranks_up_to_k():
    per_q = pd.DataFrame({"first_relevant_rank": [1, 3, None, 10, 2]})
    assert list(readme_gifs.hit_curve(per_q, max_k=4)) == [1, 2, 3, 3]


def test_all_gifs_are_animated_and_small(tmp_path):
    paths = readme_gifs.make_all(tmp_path)
    assert {p.stem for p in paths} == set(readme_gifs.GIFS)
    for p in paths:
        im = Image.open(p)
        assert im.n_frames > 1 and im.size == (800, 420)
        assert p.stat().st_size < 400_000  # renders fast on GitHub
