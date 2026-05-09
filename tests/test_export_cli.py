import sys
import unittest
from unittest.mock import MagicMock, patch

import export


class ExportCliTest(unittest.TestCase):
    def test_dynamic_defaults_to_false(self):
        with patch.object(sys, "argv", ["export.py", "--weights=a"]):
            args = export.parse_args()
        self.assertIs(args.dynamic, False)

    def test_help_includes_usage_and_options(self):
        help_text = export.build_parser().format_help()
        self.assertIn("usage:", help_text)
        self.assertIn("--weights", help_text)
        self.assertIn("--imgsz", help_text)
        self.assertIn("--dynamic", help_text)

    def test_main_forwards_args_to_yolo_export(self):
        with patch.object(
            sys,
            "argv",
            ["export.py", "--weights=model.pt", "--format=onnx", "--batch=4", "--imgsz=1088,640", "--dynamic"],
        ):
            with patch("export.YOLO") as mock_yolo:
                model = MagicMock()
                mock_yolo.return_value = model
                export.main()
        mock_yolo.assert_called_once_with(model="model.pt")
        model.export.assert_called_once_with(format="onnx", dynamic=True, batch=4, imgsz=[1088, 640])


if __name__ == "__main__":
    unittest.main()
