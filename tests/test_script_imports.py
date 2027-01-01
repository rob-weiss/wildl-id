import subprocess
import sys
import unittest
from pathlib import Path

LABELLING = Path(__file__).resolve().parents[1] / "src/labelling"


class DirectScriptImportTests(unittest.TestCase):
    def test_label_data_imports_when_a_script_runs_from_its_own_directory(self):
        result = subprocess.run(
            [sys.executable, "-c", "import label_data"],
            cwd=LABELLING,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
