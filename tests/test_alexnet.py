import unittest

import torch

from alexnet import AlexNet


class AlexNetTests(unittest.TestCase):
    def test_forward_returns_logits_for_configured_classes(self) -> None:
        model = AlexNet(num_classes=7).eval()
        images = torch.randn(1, 3, 224, 224)

        with torch.inference_mode():
            logits = model(images)

        self.assertEqual(logits.shape, (1, 7))

    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            AlexNet(num_classes=0)
        with self.assertRaises(ValueError):
            AlexNet(dropout=1.0)


if __name__ == "__main__":
    unittest.main()
