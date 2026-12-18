"""Regression checks for leakage, metric interpretation and preprocessing."""
import tempfile
import unittest
import csv
from pathlib import Path
from src.data import load_split, check_disjoint, small_balanced
from src.metrics import classification_metrics
from src.preprocess import clean_text
from src.prepare_data import prepare_frame


class PipelineTests(unittest.TestCase):
    def test_cleaner_preserves_language_and_repairs_spacing(self):
        self.assertEqual(clean_text('  mwaka huu.Misafara\nSimba https://example.com  '),
                         'mwaka huu. Misafara Simba')
    def test_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            check_disjoint({'train':[{'text':'same'}],'test':[{'text':'same'}]})
    def test_wrong_label_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'bad.csv'
            with path.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=['text','label','label_id']);writer.writeheader()
                writer.writerow({'text':'one two three four five six seven eight nine ten','label':'afya','label_id':0})
            with self.assertRaises(ValueError):load_split(path)
    def test_six_class_macro_f1_includes_missed_classes(self):
        report=classification_metrics(list(range(6)),[0]*6)
        self.assertAlmostEqual(report['accuracy'],1/6)
        self.assertAlmostEqual(report['macro_f1'],(2/7)/6)
        self.assertEqual(report['per_class'][5]['recall'],0)
    def test_conflicting_cleaned_duplicates_are_rejected(self):
        import pandas as pd
        frame=pd.DataFrame({'text':['one two three four five six seven eight nine ten']*2,
                            'label':['afya','kitaifa']})
        with self.assertRaises(ValueError):prepare_frame(frame)
    def test_correction_removes_both_ambiguous_copies(self):
        import pandas as pd
        ambiguous='one two three four five six seven eight nine ten'
        retained='alpha beta gamma delta epsilon zeta eta theta iota kappa'
        frame=pd.DataFrame({'text':[ambiguous,ambiguous,retained],
                            'label':['afya','kitaifa','uchumi']})
        cleaned,stats=prepare_frame(frame, conflict_policy='drop')
        self.assertEqual(cleaned.text.tolist(),[retained])
        self.assertEqual(stats['conflicting_texts'],1)
        self.assertEqual(stats['conflicting_rows'],2)


if __name__=='__main__':
    unittest.main()
