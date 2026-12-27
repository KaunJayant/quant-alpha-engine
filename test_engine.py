import unittest
import pandas as pd
from engine import demo, features, label, prepare, splits, FEATURES


class ResearchTests(unittest.TestCase):
    def test_first_touch(self):
        def outcome(high, low):
            g = pd.DataFrame(dict(date=pd.date_range("2024-01-01", periods=3),
                                  atr=1., close=10., high=[10]+high, low=[10]+low))
            return label(g, horizon=2).target.iloc[0]
        self.assertEqual(outcome([12, 10], [10, 9]), 2)
        self.assertEqual(outcome([10, 12], [9, 10]), 0)
        self.assertEqual(outcome([11, 11], [10, 10]), 1)
        self.assertTrue(pd.isna(outcome([12, 11], [9, 10])))

    def test_no_incomplete_horizons(self):
        frame = label(features(next(demo())))
        self.assertTrue(frame.target.tail(10).isna().all())

    def test_future_prices_do_not_change_features(self):
        g = next(demo())
        pd.testing.assert_frame_equal(features(g)[FEATURES].iloc[:350],
                                      features(g.iloc[:350])[FEATURES])

    def test_sparse_calendar(self):
        a, b = list(demo())[:2]
        panel = prepare(pd.concat([a, b.iloc[::2]]))
        tested = set()
        for train, valid in splits(panel):
            self.assertLess(train.end.max(), valid.date.min())
            self.assertTrue(tested.isdisjoint(valid.date))
            self.assertEqual(len(valid), panel.date.isin(valid.date).sum())
            tested.update(valid.date)

    def test_duplicate_dates(self):
        a = next(demo())
        with self.assertRaises(ValueError):
            prepare(pd.concat([a, a]))


if __name__ == "__main__":
    unittest.main()
