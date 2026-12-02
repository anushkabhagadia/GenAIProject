import unittest
from scripts.sample_faithfulness import sample, SYSTEMS

class SamplingTests(unittest.TestCase):
    def rows(self,n):
        return [dict(question_id=f'q{i%50+1:02}',system=s,sentence=f'Sentence {i}') for s in SYSTEMS for i in range(n)]
    def test_full(self):
        rows,stats=sample(self.rows(100))
        self.assertEqual(len(rows),120)
        self.assertEqual(len({r['row_id'] for r in rows}),120)
        for w in ('afeefah','anushka'):
            self.assertEqual(sum(r['assignment'] in (w,'both') for r in rows),70)
        self.assertEqual(sum(r['assignment']=='both' for r in rows),20)
        self.assertTrue(all(v['questions']==40 for v in stats.values()))
    def test_deterministic(self):
        self.assertEqual(sample(self.rows(100)),sample(self.rows(100)))
    def test_small(self):
        rows,stats=sample(self.rows(9))
        self.assertEqual(len(rows),27)
        self.assertTrue(all(v['sampled']==9 for v in stats.values()))
    def test_empty(self):
        self.assertEqual(sample([])[0],[])
    def test_invalid_system(self):
        with self.assertRaises(ValueError): sample([dict(question_id='q1',system='bad',sentence='x')])

if __name__=='__main__': unittest.main()
