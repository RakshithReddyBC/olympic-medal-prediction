import ast, csv, json, unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class TestReportedResults(unittest.TestCase):
    def test_counts(self):
        m=json.loads((ROOT/'results/summary.json').read_text())
        self.assertEqual(m['raw_rows']-m['duplicates_removed'],m['clean_rows'])
        self.assertEqual(m['train_rows']+m['test_rows'],m['clean_rows'])
        tn,fp=m['logistic_confusion_matrix'][0]
        fn,tp=m['logistic_confusion_matrix'][1]
        self.assertEqual(tn+fp+fn+tp,m['test_rows'])
        with (ROOT/'results/model_metrics.csv').open() as f: r=next(csv.DictReader(f))
        self.assertAlmostEqual((tn+tp)/(tn+fp+fn+tp),float(r['Accuracy']))
        self.assertAlmostEqual(tp/(tp+fp),float(r['Precision']))
        self.assertAlmostEqual(tp/(tp+fn),float(r['Recall']))
        self.assertAlmostEqual(2*tp/(2*tp+fp+fn),float(r['F1']))
    def test_source_syntax(self):
        ast.parse((ROOT/'train.py').read_text())
        nb=json.loads((ROOT/'Olympic_Medal_Prediction.ipynb').read_text())
        for c in nb['cells']:
            if c['cell_type']=='code': ast.parse(''.join(c['source']))
    def test_figures(self):
        self.assertEqual(len(list((ROOT/'results/figures').glob('*.png'))),11)
if __name__=='__main__': unittest.main()
