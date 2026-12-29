import unittest
from policy264 import Policy264
Action = Policy264.Action
CostVector = Policy264.CostVector
Eligibility = Policy264.Eligibility
choose = Policy264.choose
exact_eligibility = Policy264.exact_eligibility


class Policy(unittest.TestCase):
    def setUp(self):
        self.good = CostVector(-40, -20, -15, -3, -2)

    def test_exact_query_requires_proof_and_shape(self):
        e = exact_eligibility(
            role="Q", live_tokens=32, physical_tokens=32,
            capture_tokens=[8, 16, 32], single_request=True,
            query_enabled=True, commit_enabled=False, correctness_proven=True,
        )
        self.assertTrue(e.ok)
        self.assertEqual(choose(eligibility=e, delta=self.good, candidate_slots_free=2),
                         Action.EXACT_QUERY_GRAPH)
        for kw in (
            dict(physical_tokens=64),
            dict(single_request=False),
            dict(mixed=True),
            dict(correctness_proven=False),
            dict(live_tokens=33),
        ):
            args=dict(role="Q", live_tokens=32, physical_tokens=32,
                      capture_tokens=[8,16,32], single_request=True,
                      mixed=False, query_enabled=True, commit_enabled=False,
                      correctness_proven=True)
            args.update(kw)
            self.assertFalse(exact_eligibility(**args).ok)

    def test_commit_is_only_proven_at_128(self):
        common=dict(role="C", physical_tokens=128, capture_tokens=[64,128],
                    single_request=True, mixed=False, query_enabled=False,
                    commit_enabled=True, correctness_proven=True)
        self.assertTrue(exact_eligibility(live_tokens=128, **common).ok)
        self.assertFalse(exact_eligibility(live_tokens=64, **common).ok)

    def test_transfer_rejection(self):
        e = exact_eligibility(
            role="Q", live_tokens=32, physical_tokens=32, capture_tokens=[32],
            single_request=True, query_enabled=True, commit_enabled=False,
            correctness_proven=True,
        )
        for delta in (
            CostVector(-40, -20, 5, -3, -2),
            CostVector(-40, -20, -15, 2, -2),
            CostVector(-40, -20, -15, -3, 1),
            CostVector(-40, 2, -15, -3, -2),
            CostVector(None, -20, -15, -3, -2),
        ):
            self.assertEqual(
                choose(eligibility=e, delta=delta, candidate_slots_free=2),
                Action.NATIVE,
            )

    def test_native_and_failed_request(self):
        e = Eligibility(Action.NATIVE, False, "mixed_batch")
        self.assertEqual(
            choose(eligibility=e, delta=CostVector(), candidate_slots_free=2),
            Action.NATIVE,
        )
        q = exact_eligibility(
            role="Q", live_tokens=32, physical_tokens=32, capture_tokens=[32],
            single_request=True, query_enabled=True, commit_enabled=False,
            correctness_proven=True,
        )
        self.assertEqual(
            choose(eligibility=q, delta=CostVector(-1, -1, 0, 0, 0),
                   candidate_slots_free=0, already_failed=True),
            Action.EXACT_QUERY_GRAPH,
        )
        self.assertEqual(
            choose(eligibility=q, delta=CostVector(1, -1, 0, 0, 0),
                   candidate_slots_free=0, already_failed=True),
            Action.NATIVE,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
