import math
import unittest

from snowplow_route_feats.plow_batch_packer import (
    PlowBatchPackerService,
    RoutePackInput,
    masked_shifted_softmax,
)


class TestPlowBatchPacker(unittest.TestCase):
    def setUp(self) -> None:
        self.packer = PlowBatchPackerService(feature_dim=6, pad_value=0.0)

    def test_batch_invariance_under_extreme_padding(self) -> None:
        routes = [
            RoutePackInput(
                dispatch_id="SHORT-1",
                segment_vectors=((0.4, 0.5, -0.2, 0.3, -0.5, 0.9),),
                segment_priorities=(2.1,),
            ),
            RoutePackInput(
                dispatch_id="LONG-4",
                segment_vectors=(
                    (0.6, 0.7, 0.1, -0.4, -0.6, 0.85),
                    (0.3, 0.2, -0.5, 0.2, -0.3, 0.91),
                    (0.9, 0.8, 0.4, 0.6, -0.8, 0.78),
                    (0.2, 0.1, -0.1, -0.2, -0.2, 0.95),
                ),
                segment_priorities=(1.5, 0.8, 3.2, 0.4),
            ),
            RoutePackInput(
                dispatch_id="MED-2",
                segment_vectors=(
                    (0.5, 0.4, 0.0, 0.1, -0.4, 0.88),
                    (0.7, 0.6, 0.2, 0.3, -0.6, 0.82),
                ),
                segment_priorities=(1.1, 2.4),
            ),
        ]
        max_delta = self.packer.max_batch_invariance_delta(routes, pad_value=1e9, temperature=1.35)
        self.assertLess(max_delta, 1e-6)

    def test_all_masked_route_produces_zero_vector_without_nan(self) -> None:
        out = self.packer.pack_and_reduce(
            [
                RoutePackInput(
                    dispatch_id="ALL-MASKED",
                    segment_vectors=((1.0, 2.0, 3.0, 4.0, 5.0, 6.0),),
                    segment_priorities=(5.0,),
                    segment_masks=(0,),
                ),
                RoutePackInput(
                    dispatch_id="VALID-1",
                    segment_vectors=((0.5, 0.5, 0.5, 0.5, 0.5, 0.5),),
                    segment_priorities=(1.0,),
                ),
            ],
            pad_value=1e9,
        )
        masked_res = out.route_results[0]
        self.assertTrue(masked_res.all_masked)
        self.assertEqual(masked_res.pooled_vector, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(masked_res.l2_norm, 0.0)
        self.assertIn("ALL_MASKED_ROUTE", masked_res.reason_codes)
        self.assertTrue(all(math.isfinite(x) for x in out.route_results[1].pooled_vector))

    def test_masked_shifted_softmax_handles_extreme_logits(self) -> None:
        weights = masked_shifted_softmax([500.0, 498.0, 1e9], [1, 1, 0], temperature=1.0)
        self.assertTrue(all(math.isfinite(w) for w in weights))
        self.assertAlmostEqual(weights[0] + weights[1], 1.0, places=9)
        self.assertEqual(weights[2], 0.0)

    def test_non_finite_segment_values_automatically_masked(self) -> None:
        out = self.packer.pack_and_reduce(
            [
                RoutePackInput(
                    dispatch_id="NAN-SEG",
                    segment_vectors=(
                        (0.2, 0.4, 0.6, 0.8, -0.5, 0.9),
                        (math.nan, 1.0, 1.0, 1.0, 1.0, 1.0),
                    ),
                    segment_priorities=(1.0, 5.0),
                )
            ]
        )
        res = out.route_results[0]
        self.assertEqual(res.valid_segments, 1)
        self.assertEqual(out.mask_matrix[0], (1, 0))
        self.assertAlmostEqual(res.pooled_vector[0], 0.2, places=6)

    def test_empty_batch_returns_empty_output(self) -> None:
        out = self.packer.pack_and_reduce([])
        self.assertEqual(out.batch_size, 0)
        self.assertEqual(out.max_seq_len, 0)
        self.assertEqual(out.route_results, ())

    def test_attention_weights_sum_to_one_on_active_positions(self) -> None:
        out = self.packer.pack_and_reduce(
            [
                RoutePackInput(
                    dispatch_id="ACTIVE-3",
                    segment_vectors=(
                        (0.1, 0.2, 0.3, 0.4, 0.5, 0.6),
                        (0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
                        (0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
                    ),
                    segment_priorities=(0.5, 1.5, 2.5),
                    segment_masks=(1, 0, 1),
                )
            ]
        )
        weights = out.route_results[0].attention_weights
        self.assertEqual(weights[1], 0.0)
        self.assertAlmostEqual(weights[0] + weights[2], 1.0, places=9)


if __name__ == "__main__":
    unittest.main()
