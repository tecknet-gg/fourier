import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fourier


class FourierAccuracyTests(unittest.TestCase):
    def test_square_wave_odd_sine_coefficients(self):
        points = [(0.0, 1.0), (0.5, 1.0), (0.5, -1.0), (1.0, -1.0)]
        c0, coeffs = fourier.fourier_coefficients(points, 99)
        self.assertAlmostEqual(c0, 0.0, places=14)
        self.assertEqual([n for n, _, _ in coeffs], list(range(1, 100, 2)))
        for n, a_n, b_n in coeffs:
            self.assertAlmostEqual(a_n, 0.0, places=14)
            self.assertAlmostEqual(b_n, 4.0 / (math.pi * n), places=13)

    def test_triangle_wave_odd_sine_coefficients(self):
        points = [(0.0, 0.0), (0.25, 1.0), (0.5, 0.0), (0.75, -1.0), (1.0, 0.0)]
        c0, coeffs = fourier.fourier_coefficients(points, 51)
        self.assertAlmostEqual(c0, 0.0, places=14)
        for n, a_n, b_n in coeffs:
            expected = 8.0 / (math.pi ** 2) * ((-1) ** ((n - 1) // 2)) / (n * n)
            self.assertAlmostEqual(a_n, 0.0, places=13)
            self.assertAlmostEqual(b_n, expected, places=13)

    def test_general_harmonics_round_trip(self):
        source = [(1, 0.5, -0.25), (3, 0.0, 0.2), (5, -0.1, 0.7), (7, 0.3, 0.0)]
        sample_count = 60001
        points = []
        for i in range(sample_count):
            t = i / (sample_count - 1)
            points.append((t, fourier.evaluate_series(0.35, source, fourier.TWO_PI * t)))
        c0, coeffs = fourier.fourier_coefficients(points, 9)
        self.assertAlmostEqual(c0, 0.35, places=7)
        expected = {n: (a, b) for n, a, b in source}
        for n, a_n, b_n in coeffs:
            target_a, target_b = expected.get(n, (0.0, 0.0))
            self.assertAlmostEqual(a_n, target_a, places=7)
            self.assertAlmostEqual(b_n, target_b, places=7)

    def test_constant_function(self):
        points = [(0.0, 0.75), (0.5, 0.75), (1.0, 0.75)]
        c0, coeffs = fourier.fourier_coefficients(points, 11)
        self.assertAlmostEqual(c0, 0.75, places=15)
        for _n, a_n, b_n in coeffs:
            self.assertAlmostEqual(a_n, 0.0, places=14)
            self.assertAlmostEqual(b_n, 0.0, places=14)

    def test_rmse_matches_reconstruction(self):
        points = [(0.0, 1.0), (0.5, 1.0), (0.5, -1.0), (1.0, -1.0)]
        c0, coeffs = fourier.fourier_coefficients(points, 99)
        rmse = fourier.compute_rmse(points, c0, coeffs)
        self.assertGreater(rmse, 0.05)
        self.assertLess(rmse, 0.08)
        points_49 = [(0.0, 1.0), (0.5, 1.0), (0.5, -1.0), (1.0, -1.0)]
        c0_49, coeffs_49 = fourier.fourier_coefficients(points_49, 49)
        self.assertGreater(fourier.compute_rmse(points_49, c0_49, coeffs_49), rmse)

    def test_polyline_interpolation(self):
        points = [(0.0, 1.0), (0.5, -1.0), (1.0, 1.0)]
        self.assertAlmostEqual(fourier.evaluate_polyline(points, 0.0), 1.0)
        self.assertAlmostEqual(fourier.evaluate_polyline(points, 0.25), 0.0)
        self.assertAlmostEqual(fourier.evaluate_polyline(points, 0.5), -1.0)
        self.assertAlmostEqual(fourier.evaluate_polyline(points, 0.75), 0.0)
        self.assertAlmostEqual(fourier.evaluate_polyline(points, 1.0), 1.0)


class ParsingTests(unittest.TestCase):
    def test_table_round_trip_is_exact(self):
        points = [(0.0, 0.3), (0.2, 1.0), (0.45, -0.4), (0.7, 0.8), (1.0, 0.3)]
        c0, coeffs = fourier.fourier_coefficients(points, 31)
        text = fourier.format_series(c0, coeffs)
        parsed_c0, parsed_coeffs = fourier.parse_series(text)
        self.assertEqual(parsed_c0, c0)
        self.assertEqual(parsed_coeffs, coeffs)

    def test_coefficient_table_without_comments(self):
        text = "c0 = 0.5\n1 0.25 -0.5\n3, -1.5, 2.0\n"
        c0, coeffs = fourier.parse_series(text)
        self.assertEqual(c0, 0.5)
        self.assertEqual(coeffs, [(1, 0.25, -0.5), (3, -1.5, 2.0)])

    def test_even_harmonic_rejected(self):
        with self.assertRaises(ValueError):
            fourier.parse_series("c0 = 0\n2 0.1 0.2\n")

    def test_duplicate_harmonic_rejected(self):
        with self.assertRaises(ValueError):
            fourier.parse_series("1 0.1 0.2\n1 0.3 0.4\n")

    def test_expression_series(self):
        _c0, coeffs = fourier.parse_series("4/pi*(sin(x) + sin(3*x)/3 + sin(5*x)/5)")
        points = fourier.sample_expression_series(coeffs.tree, count=101)
        for t, y in points:
            x = fourier.TWO_PI * t
            expected = 4.0 / math.pi * (math.sin(x) + math.sin(3 * x) / 3.0 + math.sin(5 * x) / 5.0)
            self.assertAlmostEqual(y, expected, places=13)

    def test_non_periodic_expression_rejected(self):
        with self.assertRaises(ValueError):
            fourier.parse_series("x")

    def test_invalid_expression_rejected(self):
        with self.assertRaises(ValueError):
            fourier.parse_series("sin(x) + os.system('echo hi')")

    def test_empty_input_rejected(self):
        with self.assertRaises(ValueError):
            fourier.parse_series("   \n# only comment\n")

    def test_sampling_count_adapts_to_harmonic(self):
        coeffs = [(15, 0.0, 1.0)]
        points = fourier.sample_coefficient_series(0.0, coeffs)
        self.assertGreaterEqual(len(points), 4 * 15 + 1)


class BinaryLinkTests(unittest.TestCase):
    def test_full_fourier_captures_even_harmonic(self):
        points = []
        for i in range(2001):
            t = i / 2000.0
            points.append((t, math.cos(2.0 * fourier.TWO_PI * t)))
        c0, coeffs = fourier.fourier_coefficients_full(points, 3)
        self.assertAlmostEqual(c0, 0.0, places=4)
        table = {n: (a, b) for n, a, b in coeffs}
        self.assertAlmostEqual(table[2][0], 1.0, places=4)
        self.assertAlmostEqual(table[2][1], 0.0, places=4)

    def test_odd_sine_graph_round_trip(self):
        points = [(0.0, 1.0), (0.5, 1.0), (0.5, -1.0), (1.0, -1.0)]
        result = fourier.encode_periodic_graph(points)
        self.assertEqual(result["mode"], fourier.LINK_MODE_ODD_SINE)
        self.assertEqual(result["bit_count"], 128)
        decoded = fourier.decode_bitstream(result["grouped_bits"])
        self.assertEqual(decoded["mode"], result["mode"])
        self.assertEqual(decoded["n"], result["n"])
        self.assertEqual(decoded["c0"], result["c0"])
        self.assertEqual(decoded["coeffs"], result["coeffs"])
        self.assertLess(result["rmse"], 0.2)

    def test_general_periodic_graph_round_trip(self):
        points = []
        for i in range(600):
            t = i / 600.0
            x = fourier.TWO_PI * t
            y = (
                0.4
                + 0.8 * math.sin(x)
                + 0.2 * math.cos(2.0 * x)
                + 0.3 * math.sin(3.0 * x)
                + 0.15 * math.sin(4.0 * x)
            )
            points.append((t, y))
        result = fourier.encode_periodic_graph(points)
        self.assertEqual(result["mode"], fourier.LINK_MODE_FULL)
        self.assertEqual(result["n"], 7)
        self.assertEqual(result["bit_count"], 128)
        decoded = fourier.decode_bitstream(result["grouped_bits"])
        self.assertEqual(decoded["c0"], result["c0"])
        self.assertEqual(decoded["coeffs"], result["coeffs"])
        self.assertLess(result["rmse"], 0.03)

    def test_bad_streams_rejected(self):
        result = fourier.encode_periodic_graph([(0.0, 1.0), (0.5, -1.0), (1.0, 1.0)])
        bad_crc = result["bits"][:-9] + ("1" if result["bits"][-9] == "0" else "0") + result["bits"][-8:]
        with self.assertRaises(ValueError):
            fourier.decode_bitstream(bad_crc)
        no_preamble = result["bits"][8:]
        with self.assertRaises(ValueError):
            fourier.decode_bitstream(no_preamble)
        bad_stop = result["bits"][:-8] + "00000000"
        with self.assertRaises(ValueError):
            fourier.decode_bitstream(bad_stop)
        with self.assertRaises(ValueError):
            fourier.decode_bitstream("1010 0201")


if __name__ == "__main__":
    unittest.main()
