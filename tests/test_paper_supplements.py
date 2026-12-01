import unittest,sys,tempfile,json
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'analysis'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from paper_supplements import fixed_table,errors,latency_table,PROTOCOLS,METHODS
class Tests(unittest.TestCase):
    def test_fixed(self):
        d=pd.DataFrame([dict(policy='joint',role='sufficiency',protocol=p,method=m,accuracy=.6) for p in PROTOCOLS for m in METHODS]);self.assertEqual(fixed_table(d,'sufficiency').shape,(8,5));self.assertRaises(ValueError,fixed_table,d.iloc[1:],'sufficiency')
    def test_errors(self):
        d=pd.DataFrame([dict(protocol='iid_test',role='direct',sample_id=i,policy='joint',method='original',gold_answerability=a,original_state=s) for i,(a,s) in enumerate([('A','AbsA'),('A','Invalid'),('U','AnsU')])]);r=errors(d).iloc[0];self.assertEqual(r.absa_rate,.5);self.assertEqual(r.ansu_rate,1.)
    def test_latency_missing(self):
        d=pd.DataFrame([dict(policy='joint',method='hard_abstention',protocol='iid_test',role='direct',acted=1,final_correct=1,input_tokens=None,output_tokens=None,amortized_latency_ms=None)]);r=latency_table(d).iloc[0];self.assertEqual(r.output_tokens_observed_n,0);self.assertTrue(pd.isna(r.output_tokens_observed_mean))
if __name__=='__main__':unittest.main()
