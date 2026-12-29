"""Do not erase checked-in human judgments on the first run after cloning."""
import csv
import tempfile
import unittest
from pathlib import Path
from evaluate import carry_forward_reviews


class ReviewReuseTests(unittest.TestCase):
    def row(self, **updates):
        row = dict(image_id='doc06', condition='simple', config_id='5-50-150',
                   corners='[[1, 2]]', status='detected', review='pending', reason='',
                   before='before.jpg', after='after.png')
        row.update(updates)
        return row

    def write_review(self, path, row):
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)

    def test_fresh_clone_reuses_verified_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            report = root / 'results.csv'
            self.write_review(report, self.row(review='success', reason='all four borders visible'))
            original = [self.row()]
            result = carry_forward_reviews(original, [root / 'missing.csv', report])
            self.assertEqual(result[0]['review'], 'success')
            self.assertEqual(original[0]['review'], 'pending')

    def test_changed_source_blocks_reuse(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'results.csv'
            self.write_review(path, self.row(config_id='9-90-200', review='success', reason='old config'))
            with self.assertRaisesRegex(ValueError, 'source changed'):
                carry_forward_reviews([self.row()], [path])

    def test_no_review_keeps_pending(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [self.row()]
            self.assertEqual(carry_forward_reviews(rows, [Path(folder) / 'missing.csv'])[0]['review'], 'pending')
