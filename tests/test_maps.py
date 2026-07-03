import unittest

import numpy as np

from app.core.maps import circular_roi_stats, compute_adc_map, compute_t1_ir_map, compute_t2_map, roi_stats


class MapTests(unittest.TestCase):
    def test_t2_map_recovers_synthetic_decay(self):
        echo_times = [20.0, 40.0, 80.0, 120.0]
        true_t2 = np.array([[50.0, 80.0], [100.0, 140.0]])
        s0 = 1000.0
        stack = np.stack([s0 * np.exp(-te / true_t2) for te in echo_times])

        out = compute_t2_map(echo_times, stack)

        np.testing.assert_allclose(out, true_t2, rtol=1e-6)

    def test_adc_map_recovers_synthetic_decay(self):
        b_values = [0.0, 500.0, 1000.0]
        true_adc = np.array([[0.0008, 0.0011], [0.0015, 0.0020]])
        s0 = 1200.0
        stack = np.stack([s0 * np.exp(-b * true_adc) for b in b_values])

        out = compute_adc_map(b_values, stack)

        np.testing.assert_allclose(out, true_adc, rtol=1e-6)

    def test_t1_ir_map_recovers_synthetic_magnitude_ir(self):
        inversion_times = [50.0, 150.0, 400.0, 800.0, 1600.0, 3000.0]
        true_t1 = np.array([[500.0, 900.0], [1300.0, 2200.0]])
        m0 = 1000.0
        stack = np.stack([np.abs(m0 * (1.0 - 2.0 * np.exp(-ti / true_t1))) for ti in inversion_times])

        out = compute_t1_ir_map(inversion_times, stack, samples=600)

        np.testing.assert_allclose(out, true_t1, rtol=0.015)

    def test_roi_stats_ignores_nan(self):
        image = np.array([[1.0, 2.0], [np.nan, 4.0]])
        stats = roi_stats(image, 0, 0, 2, 2)
        self.assertEqual(stats["count"], 3)
        self.assertAlmostEqual(stats["mean"], 7.0 / 3.0)

    def test_circular_roi_stats_uses_ellipse_mask(self):
        image = np.arange(25, dtype=float).reshape(5, 5)
        stats = circular_roi_stats(image, 0, 0, 5, 5)
        self.assertEqual(stats["count"], 21)
        self.assertAlmostEqual(stats["mean"], 12.0)


if __name__ == "__main__":
    unittest.main()
