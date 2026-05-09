import sys
import unittest
from unittest.mock import patch

import run


class RunCliTest(unittest.TestCase):
    def test_export_dynamic_defaults_to_false(self):
        with patch.object(sys, "argv", ["run.py", "--weights=a", "export", "--format=onnx", "--batch=4"]):
            args = run.parse_args()
        self.assertIs(args.dynamic, False)

    def test_export_dynamic_can_be_enabled(self):
        with patch.object(sys, "argv", ["run.py", "--weights=a", "export", "--format=onnx", "--batch=4", "--dynamic"]):
            args = run.parse_args()
        self.assertIs(args.dynamic, True)


if __name__ == "__main__":
    unittest.main()
