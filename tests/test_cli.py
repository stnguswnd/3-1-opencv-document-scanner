"""Exercise user-facing invalid-input behavior without opening a GUI."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
import main


class CliTests(unittest.TestCase):
    def run_cli(self, arguments):
        error = io.StringIO()
        with contextlib.redirect_stderr(error):
            code = main.main(arguments)
        self.assertEqual(code, 2)
        self.assertIn('Scanner error:', error.getvalue())
        self.assertNotIn('Traceback', error.getvalue())
        return error.getvalue()

    def test_missing_path_has_readable_error(self):
        self.assertIn('cannot read', self.run_cli(['--image', 'missing-photo.png', '--headless']))

    def test_invalid_parameters_are_rejected_before_io(self):
        self.assertIn('invalid thresholds', self.run_cli(['--image', 'unused.png', '--blur', '4', '--headless']))

    def test_nonimage_file_has_readable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'not-an-image.png'
            path.write_text('This is not a picture.')
            self.assertIn('cannot decode', self.run_cli(['--image', str(path), '--headless']))
