import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from rank_weighted_distance import (
    COLUMNS,
    DISTANCE_QUANTILE,
    fit_reference,
    inclusion_count,
    rank_weight,
)


def songs(start, end, shift):
    rows = []
    for rank in range(start, end + 1):
        rows.append({
            "rank": rank,
            "vocals": 0.4 + shift,
            "drums": 0.2,
            "bass": 0.2,
            "spectral_centroid_mean": 1800 + shift * 100,
            "highlight_repeat": 0.8,
            "rms_std": 0.1,
            "tempo_bpm": 120,
            "zcr_mean": 0.07,
        })
    return pd.DataFrame(rows)


class RankWeightedDistanceTests(unittest.TestCase):
    def test_higher_rank_has_larger_weight(self):
        self.assertGreater(rank_weight(1), rank_weight(50))
        self.assertEqual(rank_weight(1), 50)
        self.assertEqual(rank_weight(50), 1)

    def test_threshold_uses_only_the_top_fifty(self):
        reference = songs(1, 50, 0)
        _, _, _, threshold = fit_reference(reference)
        self.assertAlmostEqual(threshold, 0.0, places=6)
        self.assertEqual(DISTANCE_QUANTILE, 0.9)

    def test_identical_songs_are_all_inside(self):
        values = np.ones((100, len(COLUMNS)))
        count = inclusion_count(values, np.arange(50), np.arange(50, 100))
        self.assertEqual(count, 50)


if __name__ == "__main__":
    unittest.main()
