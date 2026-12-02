import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from computer_similarity import kappa_against_human, measure


CUTS = {
    "centroid_low": 1000,
    "centroid_high": 2000,
    "repeat_min": 0.8,
    "rms_std_max": 0.1,
    "tempo_slow_max": 100,
    "tempo_max": 150,
    "zcr_max": 0.07,
}


def row(**overrides):
    base = {
        "vocals": 0.6, "drums": 0.1, "bass": 0.1, "other": 0.2,
        "spectral_centroid_mean": 1500,
        "highlight_repeat": 0.9,
        "rms_std": 0.05,
        "tempo_bpm": 90,
        "zcr_mean": 0.05,
    }
    base.update(overrides)
    return pd.DataFrame([base])


class ComputerSimilarityTests(unittest.TestCase):
    def test_all_six_conditions_are_similar(self):
        judged = measure(row(), CUTS).iloc[0]
        self.assertEqual(judged["컴퓨터 유사 여부"], "유사")
        self.assertEqual(int(judged["앞"]), 1)
        self.assertEqual(int(judged["높이"]), 2)
        self.assertEqual(int(judged["모양"]), 1)
        self.assertEqual(int(judged["크기"]), 1)
        self.assertEqual(int(judged["빠르기"]), 1)
        self.assertEqual(int(judged["색깔"]), 1)

    def test_one_miss_is_different(self):
        judged = measure(row(zcr_mean=0.2), CUTS).iloc[0]
        self.assertEqual(int(judged["색깔"]), 3)
        self.assertEqual(judged["컴퓨터 유사 여부"], "다름")

    def test_kappa_waits_until_every_human_label_exists(self):
        computer = pd.DataFrame({"순위": [51, 52], "컴퓨터 유사 여부": ["유사", "다름"]})
        human = pd.DataFrame({"순위": [51, 52], "유사 여부": ["유사", ""]})
        score, missing = kappa_against_human(computer, human)
        self.assertIsNone(score)
        self.assertEqual(missing, [52])

    def test_kappa_is_one_when_labels_match(self):
        computer = pd.DataFrame({"순위": [51, 52], "컴퓨터 유사 여부": ["유사", "다름"]})
        human = pd.DataFrame({"순위": [51, 52], "유사 여부": ["유사", "다름"]})
        score, missing = kappa_against_human(computer, human)
        self.assertEqual(missing, [])
        self.assertEqual(score, 1)
