# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2027 Jiyong Youn (hletrd), Xylolabs Inc.
"""CPU regression tests for the two-plane scales in the full text exporter."""

import unittest

import numpy as np

from device_core_qwen3vl_full import PLANE_K, choose_inv, down_scales


class ActivationScales(unittest.TestCase):
    def test_norm_calibration_peak_fits_high_plane(self):
        for peak in (0.0, 1.0, 256.0, 460.0, 16384.0):
            self.assertGreater(choose_inv(peak), 0.0)
            self.assertLessEqual(choose_inv(peak) * peak, 64.0)
        for invalid in (-1.0, np.inf, np.nan):
            with self.assertRaises(ValueError):
                choose_inv(invalid)

    def test_down_outlier_preserves_small_channels(self):
        product = np.array([-15784.0, 0.12, -0.25, 512.0], dtype=np.float32)
        inv, balance = down_scales(np.abs(product))
        scaled = product * (inv / balance)
        self.assertLessEqual(np.max(np.abs(scaled)), 127)
        self.assertLessEqual(1.0 / (PLANE_K * inv), 1.0 / 48)
        np.testing.assert_array_equal(balance[1:], np.ones(3))
        # These are the two factors folded into the up rows and down columns.
        down = np.array([[0.125, 2.0, -1.0, 0.5], [0.0, 1.0, 2.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose((down * balance) @ scaled / inv, down @ product, rtol=1e-6)

    def test_short_prompt_leaves_room_for_unseen_spikes(self):
        inv, balance = down_scales(np.array([0.0, 7.0, 11.0], dtype=np.float32))
        np.testing.assert_array_equal(balance, np.ones(3))
        self.assertLessEqual(64 * inv, 127)
        self.assertLessEqual(85 * choose_inv(4.75, hi=1.0), 127)


if __name__ == "__main__":
    unittest.main()
