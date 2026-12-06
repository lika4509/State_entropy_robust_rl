import unittest
from entropy_groups import rollout_groups, grouped_state_entropy

try:
    import torch
except ImportError:
    torch = None


class GroupTests(unittest.TestCase):
    def test_partition(self):
        for size in (1, 2, 4, 8, 16, 32):
            groups = rollout_groups(32, size)
            self.assertEqual(len(groups), 32 // size)
            self.assertEqual([i for group in groups for i in group], list(range(32)))

    def test_invalid_sizes(self):
        for size in (0, -4, 3, 64):
            with self.assertRaises(ValueError):
                rollout_groups(32, size)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_full_batch_matches_original(self):
        import utils
        torch.manual_seed(1)
        features = torch.randn(100, 32, 2)
        original = torch.stack([
            utils.compute_state_entropy(features[:, i], features, batch=True, calc_steps=10)
            for i in range(32)], dim=1)
        torch.testing.assert_close(grouped_state_entropy(features, 32, utils.compute_state_entropy), original)

    @unittest.skipIf(torch is None, "PyTorch not installed")
    def test_groups_are_independent(self):
        import utils
        torch.manual_seed(2)
        for size in (1, 2, 4):
            with self.subTest(group_size=size):
                features = torch.randn(100, 8, 2)
                before = grouped_state_entropy(features, size, utils.compute_state_entropy)
                features[:, size:] *= 100
                after = grouped_state_entropy(features, size, utils.compute_state_entropy)
                torch.testing.assert_close(before[:, :size], after[:, :size])
                self.assertFalse(torch.allclose(before[:, size:], after[:, size:]))



if __name__ == "__main__":
    unittest.main()
