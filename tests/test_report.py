import unittest
from report import merge, summarize, condition_table, difficulty_table
from src.eda import difficulty


class ReviewTests(unittest.TestCase):
    def test_difficulty_independent_of_review_and_missing_data(self):
        rows = [dict(image_id='a', status='no_quad', review='failure'),
                dict(image_id='b', status='detected', review='pending')]
        tags = [dict(image_id='b', lighting='unknown', angle='near_front', background='simple'),
                dict(image_id='a', lighting='even', angle='near_front', background='simple')]
        lines = difficulty_table(rows, tags)
        self.assertIn('| 쉬움 | 5 | 1 | 0 | 0 | 1 | 0 | 0 | 0.0% |', lines)
        self.assertIn('| 미분류 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | N/A |', lines)
        self.assertIn('목표 구성', lines[-1])

    def test_repeated_source_id_rejected(self):
        row = dict(image_id='A', after='a', status='detected', review='success', reason='ok')
        with self.assertRaisesRegex(ValueError, 'IDs mismatch'):
            merge([row, row], [row])

    def test_conditions_align_by_id_and_keep_partial_in_failures(self):
        records = [dict(image_id='A', condition='simple', status='detected', review='success'),
                   dict(image_id='B', condition='shadow', status='detected', review='partial')]
        a = dict(image_id='A', primary_condition='simple', lighting='even',
                 angle='near_front', background='simple')
        b = dict(a, image_id='B', primary_condition='shadow', lighting='shadow')
        self.assertEqual([difficulty(r) for r in (a, b, {})], ['easy', 'hard', 'unknown'])
        table = condition_table(records, [b, a])
        self.assertIn('| 조명 | even | 1 | 1 | 1 | 0 | 0 | 0 | 100.0% |', table)
        self.assertIn('| 배경 | simple | 2 | 2 | 1 | 1 | 1 | 0 | 50.0% |', table)
        with self.assertRaises(ValueError):
            condition_table(records, [a, a])
        with self.assertRaises(ValueError):
            condition_table(records, [a, dict(b, primary_condition='simple')])

    def test_pending_and_partial(self):
        rows = [dict(image_id='A', after='a', status='detected', review='pending', reason='')]
        self.assertEqual(summarize(rows)[-1], 'N/A')
        reviewed = merge(rows, [dict(rows[0], review='partial', reason='cropped')])
        self.assertEqual(summarize(reviewed), [1, 1, 0, 1, 1, 0, '0.0%'])

    def test_missing_warp(self):
        r = dict(image_id='A', after='', status='no_quad')
        with self.assertRaises(ValueError):
            merge([r], [dict(r, review='success', reason='ok')])
