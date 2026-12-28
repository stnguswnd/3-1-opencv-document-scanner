import unittest
from report import merge, summarize


class ReviewTests(unittest.TestCase):
    def test_pending_and_partial(self):
        rows = [dict(image_id='A', after='a', status='detected', review='pending', reason='')]
        self.assertEqual(summarize(rows)[-1], 'N/A')
        reviewed = merge(rows, [dict(rows[0], review='partial', reason='cropped')])
        self.assertEqual(summarize(reviewed), [1, 1, 0, 1, 1, 0, '0.0%'])

    def test_missing_warp(self):
        r = dict(image_id='A', after='', status='no_quad')
        with self.assertRaises(ValueError):
            merge([r], [dict(r, review='success', reason='ok')])
