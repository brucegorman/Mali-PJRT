import tempfile
import unittest
from pathlib import Path

import numpy as np

from run_vision_y36m import summarize


class VisionComparisonTest(unittest.TestCase):
    def result(self, folder, platform, precision, seconds, losses=(2.3, 2.1)):
        label = f"{platform}-{precision}"
        np.save(folder / f"{label}.npy", np.asarray([1, 2], dtype=np.float32))
        return {"model": "tiny-vit", "batch": 4, "steps": 2, "seed": 47, "label": label,
                "platform": platform, "precision": precision, "round": 1, "training_loss": losses,
                "training_indices_sha256": "train", "validation_indices_sha256": "test",
                "train_s": seconds, "examples_per_s": 8 / seconds,
                "training_compile": {"compile_and_load_s": 1.0}}

    def test_fastest_configuration_is_chosen_on_each_device(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            runs = [self.result(folder, device, precision, seconds) for device, precision, seconds in
                    (("cpu", "fp32", 2.0), ("cpu", "mixed", 3.0), ("mali", "fp32", 2.5), ("mali", "mixed", 1.0))]
            row, = summarize(runs, folder, 1)
            self.assertEqual(row["best_cpu"], "cpu_fp32")
            self.assertEqual(row["best_mali"], "mali_mixed")
            self.assertEqual(row["best_over_best_speedup"], 2.0)
            self.assertEqual(row["same_precision_mixed_speedup"], 3.0)

    def test_missing_or_inaccurate_results_cannot_replace_a_baseline(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            runs = [self.result(folder, "cpu", "fp32", 2.0), self.result(folder, "cpu", "mixed", 3.0),
                    self.result(folder, "mali", "fp32", 2.5)]
            row, = summarize(runs, folder, 1)
            self.assertNotIn("best_over_best_speedup", row)
            runs.append(self.result(folder, "mali", "mixed", 0.5, losses=(2.3, 2.0)))
            row, = summarize(runs, folder, 1)
            self.assertEqual(row["best_mali"], "mali_fp32")
            self.assertNotIn("same_precision_mixed_speedup", row)


if __name__ == "__main__":
    unittest.main()
