import unittest
import numpy as np
from train import synthetic_data, choose_threshold, evaluate

class DemoTests(unittest.TestCase):
    def test_synthetic_reproducibility(self):
        x, y = synthetic_data(1000, 42)
        x2, y2 = synthetic_data(1000, 42)
        self.assertTrue(x.equals(x2))
        np.testing.assert_array_equal(y, y2)
        self.assertEqual(x.shape, (1000, 5))
        self.assertTrue(set(y) == {0, 1})
    def test_threshold_and_metrics(self):
        y = np.array([0,0,1,1])
        scores = np.array([.1,.2,.6,.9])
        result = evaluate(y, scores, choose_threshold(y, scores))
        self.assertEqual(result['f1'], 1)
        self.assertEqual(result['roc_auc'], 1)

if __name__ == '__main__':
    unittest.main()
