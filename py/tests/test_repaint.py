"""Unit tests for the repaint geometry, mask, injection and splice modules."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "py"))

from repaint.geometry import (
    SAMPLES_PER_FRAME,
    validate_checkpoint_geometry,
    validate_latents,
    validate_selection,
)
from repaint.injection import inject, source_at_time
from repaint.mask import mask_bounds, soft_mask
from repaint.sampling import latent_metrics
from repaint.splice import equal_power_splice, gain_curve, match_gain, seam_metrics


class MaskTests(unittest.TestCase):
    def test_ramps_extend_into_preserved_context(self) -> None:
        mask = soft_mask(100, 20, 60, 10)
        self.assertEqual(mask.shape, (100,))
        self.assertTrue(np.all(mask[:10] == 0.0))
        self.assertTrue(np.all(mask[70:] == 0.0))
        self.assertTrue(np.all(mask[20:60] == 1.0))
        self.assertGreater(mask[15], 0.0)
        self.assertLess(mask[15], 1.0)
        self.assertGreater(mask[65], 0.0)
        self.assertLess(mask[65], 1.0)
        self.assertGreater(mask[10], 0.0)
        self.assertLess(mask[10], mask[19])
        self.assertGreater(mask[60], mask[69])
        self.assertLess(mask[69], 1.0)

    def test_no_feather_is_hard(self) -> None:
        mask = soft_mask(50, 10, 20, 0)
        self.assertEqual(int(mask.sum()), 10)

    def test_invalid_span(self) -> None:
        with self.assertRaises(ValueError):
            soft_mask(50, 20, 20, 5)
        with self.assertRaises(ValueError):
            soft_mask(50, -1, 20, 5)

    def test_bounds(self) -> None:
        self.assertEqual(mask_bounds(soft_mask(50, 10, 20, 4)), (6, 24))


class SnapTests(unittest.TestCase):
    def test_seconds_to_frame(self) -> None:
        from repaint.geometry import snap_frame

        self.assertEqual(snap_frame(0.0), 0)
        self.assertEqual(snap_frame(1.999), 49)
        self.assertEqual(snap_frame(12.04), 301)
        with self.assertRaises(ValueError):
            snap_frame(-0.1)
        with self.assertRaises(ValueError):
            snap_frame(float("nan"))

    def test_bar_and_beat_grid(self) -> None:
        from repaint.geometry import snap_to_grid

        # 120 BPM, 4/4: one beat is 0.5 s (12.5 frames), one bar is 2 s (50 frames).
        self.assertEqual(snap_to_grid(49, 120.0, 4.0, "bar"), 50)
        self.assertEqual(snap_to_grid(74, 120.0, 4.0, "bar"), 50)
        self.assertEqual(snap_to_grid(76, 120.0, 4.0, "bar"), 100)
        self.assertEqual(snap_to_grid(13, 120.0, 4.0, "beat"), 12)
        self.assertEqual(snap_to_grid(19, 120.0, 4.0, "beat"), 25)

    def test_rejects_bad_grid(self) -> None:
        from repaint.geometry import snap_to_grid

        with self.assertRaises(ValueError):
            snap_to_grid(10, 0.0, 4.0)
        with self.assertRaises(ValueError):
            snap_to_grid(10, 120.0, 4.0, "phrase")


class InjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.source = rng.normal(size=(40, 128)).astype(np.float32)
        self.noise = rng.normal(size=(40, 128)).astype(np.float32)
        self.mask = soft_mask(40, 12, 28, 4)

    def test_outside_mask_is_noised_source(self) -> None:
        state = np.full((40, 128), 7.0, dtype=np.float32)
        out = inject(state, self.source, self.noise, 0.37, self.mask)
        expected = source_at_time(self.source, self.noise, 0.37)
        outside = self.mask == 0.0
        np.testing.assert_allclose(out[outside], expected[outside], rtol=0, atol=1e-6)

    def test_final_time_restores_source(self) -> None:
        state = np.full((40, 128), 3.0, dtype=np.float32)
        out = inject(state, self.source, self.noise, 0.0, self.mask)
        outside = self.mask == 0.0
        np.testing.assert_allclose(out[outside], self.source[outside], rtol=0, atol=0)

    def test_does_not_mutate_inputs(self) -> None:
        state = np.full((40, 128), 3.0, dtype=np.float32)
        copies = [x.copy() for x in (state, self.source, self.noise, self.mask)]
        inject(state, self.source, self.noise, 0.5, self.mask)
        for original, saved in zip((state, self.source, self.noise, self.mask), copies):
            np.testing.assert_array_equal(original, saved)

    def test_rejects_non_finite(self) -> None:
        bad = self.source.copy()
        bad[3, 4] = np.nan
        with self.assertRaises(ValueError):
            inject(np.zeros((40, 128), np.float32), bad, self.noise, 0.5, self.mask)

    def test_rejects_bad_time(self) -> None:
        with self.assertRaises(ValueError):
            source_at_time(self.source, self.noise, 1.5)
        with self.assertRaises(ValueError):
            source_at_time(self.source, self.noise, float("nan"))

    def test_rejects_mask_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            inject(
                np.zeros((40, 128), np.float32),
                self.source,
                self.noise,
                0.5,
                np.ones(39, np.float32),
            )


class GeometryTests(unittest.TestCase):
    def test_valid(self) -> None:
        latent = np.zeros((10, 128), dtype=np.float32)
        report = validate_checkpoint_geometry(
            latent, 10 * SAMPLES_PER_FRAME, 10 * SAMPLES_PER_FRAME, 48_000, 2
        )
        self.assertEqual(report["latent_frames"], 10)

    def test_mismatches_fail(self) -> None:
        latent = np.zeros((10, 128), dtype=np.float32)
        with self.assertRaises(ValueError):
            validate_checkpoint_geometry(
                latent, 10 * SAMPLES_PER_FRAME - 1, 10 * SAMPLES_PER_FRAME, 48_000, 2
            )
        with self.assertRaises(ValueError):
            validate_checkpoint_geometry(latent, 10 * SAMPLES_PER_FRAME, 0, 48_000, 2)
        with self.assertRaises(ValueError):
            validate_checkpoint_geometry(
                latent, 10 * SAMPLES_PER_FRAME, 10 * SAMPLES_PER_FRAME, 44_100, 2
            )
        with self.assertRaises(ValueError):
            validate_checkpoint_geometry(
                latent, 10 * SAMPLES_PER_FRAME, 10 * SAMPLES_PER_FRAME, 48_000, 1
            )

    def test_channel_mismatch_fails(self) -> None:
        with self.assertRaises(ValueError):
            validate_latents(np.zeros((5, 64), dtype=np.float32))
        with self.assertRaises(ValueError):
            validate_latents(np.zeros((5, 128), dtype=np.float64))

    def test_selection(self) -> None:
        self.assertEqual(validate_selection(3, 8, 10), (3, 8))
        for span in ((3, 3), (8, 3), (-1, 4), (1, 11)):
            with self.assertRaises(ValueError):
                validate_selection(*span, 10)


class SpliceTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(1)
        self.n = 48_000 * 4
        self.original = (rng.normal(size=(self.n, 2)) * 0.1).astype(np.float32)
        self.generated = (rng.normal(size=(self.n, 2)) * 0.1).astype(np.float32)
        self.a = 48_000
        self.b = 96_000

    def test_outside_is_sample_exact(self) -> None:
        for fade in (0.0, 0.015, 0.05):
            out = equal_power_splice(
                self.original, self.generated, self.a, self.b, fade
            )
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_array_equal(out[: self.a], self.original[: self.a])
            np.testing.assert_array_equal(out[self.b :], self.original[self.b :])

    def test_equal_power_weights(self) -> None:
        n = 2000
        orig = np.zeros((n, 2), dtype=np.float32)
        gen = np.ones((n, 2), dtype=np.float32)
        out = equal_power_splice(orig, gen, 500, 1500, 500 / 48_000)
        fade = 500
        mid = np.arange(500, 500 + fade)
        u = (mid - 500) / fade
        expected = np.sin(np.pi * u / 2.0)
        np.testing.assert_allclose(out[mid, 0], expected.astype(np.float32), atol=1e-6)
        weights = out[500 : 500 + fade, 0] ** 2 + np.cos(np.pi * u / 2.0) ** 2
        np.testing.assert_allclose(weights, 1.0, atol=1e-5)

    def test_gain_curve_endpoints(self) -> None:
        curve = gain_curve(100, 10, 90, 2.0, 0.5)
        self.assertAlmostEqual(curve[10], 2.0)
        u = (89 - 10) / 80
        self.assertAlmostEqual(
            curve[89], float(np.exp((1 - u) * np.log(2.0) + u * np.log(0.5))), places=6
        )
        self.assertTrue(np.all(curve[:10] == 1.0))
        self.assertTrue(np.all(curve[90:] == 1.0))
        self.assertTrue(np.all(np.diff(curve[10:90]) <= 0))

    def test_gain_match_limits(self) -> None:
        orig = np.full((48_000 * 2, 2), 0.5, dtype=np.float32)
        gen = np.full((48_000 * 2, 2), 0.01, dtype=np.float32)
        gain = match_gain(orig, gen, 24_000, 48_000, 480)
        self.assertLessEqual(gain["leftAppliedDb"], 6.0 + 1e-9)
        self.assertGreaterEqual(gain["leftAppliedDb"], -6.0 - 1e-9)
        self.assertGreater(gain["leftRawDb"], 6.0)

    def test_silence_skips_gain(self) -> None:
        orig = np.zeros((48_000 * 2, 2), dtype=np.float32)
        gen = np.zeros((48_000 * 2, 2), dtype=np.float32)
        gain = match_gain(orig, gen, 24_000, 48_000, 480)
        self.assertEqual(gain["leftGain"], 1.0)
        self.assertIn("skipped", gain["leftNote"])

    def test_seam_metrics_keys(self) -> None:
        out = equal_power_splice(self.original, self.generated, self.a, self.b, 0.02)
        metrics = seam_metrics(self.original, out, self.a, self.b)
        for edge in ("atA", "atB"):
            self.assertIn("rmsDeltaDb", metrics[edge])
            self.assertIn("peakJump", metrics[edge])
        self.assertEqual(metrics["outsideMaxAbsDiff"], 0.0)

    def test_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            equal_power_splice(self.original, self.generated[:-2], self.a, self.b, 0.01)
        bad = self.original.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            equal_power_splice(bad, self.generated, self.a, self.b, 0.01)
        with self.assertRaises(ValueError):
            equal_power_splice(self.original, self.generated, self.b, self.a, 0.01)


class IntegrateParityTests(unittest.TestCase):
    def test_euler_matches_flow_sample_on_toy_ode(self) -> None:
        import torch
        from acemusic.backend.pytorch.dit_sampling import flow_sample
        from repaint.sampling import integrate

        torch.manual_seed(0)
        initial = torch.randn(9, 4)
        matrix = torch.randn(4, 4)

        def velocity_xt(state, _t):
            return state @ matrix

        def predict(x0, eps, t):
            state = (1 - t) * x0 + t * eps
            return state @ matrix

        ours = integrate(velocity_xt, initial.clone(), 8, 1.7, "euler")
        theirs = flow_sample("euler", predict, initial.clone(), 8, 1.7)
        torch.testing.assert_close(ours, theirs)

    def test_midpoint_and_ab3_match_flow_sample(self) -> None:
        import torch
        from acemusic.backend.pytorch.dit_sampling import flow_sample
        from repaint.sampling import integrate

        torch.manual_seed(1)
        initial = torch.randn(7, 3)
        matrix = torch.randn(3, 3)

        def velocity_xt(state, _t):
            return state @ matrix

        def predict(x0, eps, t):
            return ((1 - t) * x0 + t * eps) @ matrix

        torch.testing.assert_close(
            integrate(velocity_xt, initial.clone(), 4, 1.3, "midpoint"),
            flow_sample("midpoint", predict, initial.clone(), 8, 1.3),
        )
        torch.testing.assert_close(
            integrate(velocity_xt, initial.clone(), 6, 1.3, "ab3"),
            flow_sample("ab3", predict, initial.clone(), 7, 1.3),
        )

    def test_hook_receives_descending_times(self) -> None:
        import torch
        from repaint.sampling import integrate

        seen = []
        initial = torch.zeros(2, 2)
        integrate(
            lambda state, _t: state * 0.0,
            initial,
            4,
            1.0,
            "euler",
            after_step=lambda state, t_next, _i: seen.append(round(t_next, 6)) or state,
        )
        self.assertEqual(seen, sorted(seen, reverse=True))
        self.assertEqual(seen[-1], 0.0)

    def test_non_finite_state_rejected(self) -> None:
        import torch
        from repaint.sampling import integrate

        with self.assertRaises(ValueError):
            integrate(
                lambda state, _t: state * float("nan"),
                torch.ones(2, 2),
                2,
                1.0,
                "euler",
            )


class DecodedAudioTests(unittest.TestCase):
    def test_valid(self) -> None:
        from repaint.splice import validate_decoded

        pcm = np.zeros((4800, 2), dtype=np.float32)
        self.assertIs(validate_decoded(pcm, 4800), pcm)

    def test_rejects_bad_audio(self) -> None:
        from repaint.splice import validate_decoded

        with self.assertRaises(ValueError):
            validate_decoded(np.zeros((0, 2), np.float32), 0)
        with self.assertRaises(ValueError):
            validate_decoded(np.zeros((10, 2), np.float32), 11)
        with self.assertRaises(ValueError):
            validate_decoded(np.zeros((10, 1), np.float32), 10)
        with self.assertRaises(ValueError):
            validate_decoded(np.zeros((10, 2), np.float32), 10, sample_rate=44_100)
        bad = np.zeros((10, 2), np.float32)
        bad[3, 1] = np.inf
        with self.assertRaises(ValueError):
            validate_decoded(bad, 10)

    def test_zero_crossing_snap_stays_in_bounds(self) -> None:
        from repaint.splice import nearest_zero_crossing

        pcm = np.ones((2000, 2), dtype=np.float32)
        pcm[1000] = 0.0
        self.assertEqual(nearest_zero_crossing(pcm, 990, 900, 1100), 1000)
        self.assertEqual(nearest_zero_crossing(pcm, 10, 0, 500), 10)


class LatentMetricTests(unittest.TestCase):
    def test_identical(self) -> None:
        rng = np.random.default_rng(2)
        latent = rng.normal(size=(20, 128)).astype(np.float32)
        metrics = latent_metrics(latent, latent)
        self.assertAlmostEqual(metrics["mse"], 0.0, places=12)
        self.assertAlmostEqual(metrics["cosine"], 1.0, places=6)

    def test_mask_restriction(self) -> None:
        rng = np.random.default_rng(3)
        ref = rng.normal(size=(20, 128)).astype(np.float32)
        cand = ref.copy()
        cand[5:] += 1.0
        mask = np.zeros(20, dtype=bool)
        mask[:5] = True
        self.assertAlmostEqual(latent_metrics(ref, cand, mask)["mse"], 0.0, places=12)
        self.assertGreater(latent_metrics(ref, cand)["mse"], 0.0)

    def test_shape_mismatch(self) -> None:
        with self.assertRaises(ValueError):
            latent_metrics(
                np.zeros((2, 128), np.float32), np.zeros((3, 128), np.float32)
            )


class WavRoundTripTests(unittest.TestCase):
    def test_write_and_readback_are_exact(self) -> None:
        from repaint.audio_io import read_wav, write_wav24

        rng = np.random.default_rng(4)
        ints = rng.integers(-8388608, 8388608, size=(48_000, 2), dtype=np.int32)
        pcm = (ints.astype(np.float64) / 8388608.0).astype(np.float32)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.wav"
            write_wav24(path, pcm)
            back, rate, frames = read_wav(path)
            self.assertEqual(rate, 48_000)
            self.assertEqual(frames, 48_000)
            np.testing.assert_array_equal(back, pcm)


if __name__ == "__main__":
    unittest.main()
