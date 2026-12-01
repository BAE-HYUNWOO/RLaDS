import sys, tempfile, unittest, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from rlads.collection import open_checkpoint,put,records,read_questions,digest
from rlads.grading import python_grade,validate_judge_result,build_request
from rlads.generation import _user_message
class CollectionTests(unittest.TestCase):
    def test_resume_and_protocol(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'run.sqlite';db=open_checkpoint(p,{'model':'a'});put(db,'a',{'v':1});put(db,'b',{'error':'temporary'},True);db.close()
            db=open_checkpoint(p,{'model':'a'});self.assertEqual(records(db),{'a':{'v':1}});put(db,'b',{'v':2});self.assertEqual(db.execute('SELECT COUNT(*) FROM failures').fetchone()[0],0);db.close()
            with self.assertRaises(ValueError):open_checkpoint(p,{'model':'b'})
    def test_grading(self):
        q={'key':'a','gold_answerability':'A','gold_answers':['Tokyo']}
        self.assertTrue(python_grade(q,{'response_text':'TOKYO.'})['answer_correct'])
        self.assertEqual(python_grade(q,{'response_text':'ABSTAIN'})['response_behavior'],'abstain')
        self.assertIsNone(python_grade(q,{'response_text':'Osaka'}))
        with self.assertRaises(ValueError):validate_judge_result({'response_behavior':'answer','answer_correct':True},'U')
    def test_prompt(self):
        q={'context':'c','question':'q','gold_answerability':'U','gold_answers':[]}
        self.assertIn('output exactly ABSTAIN',_user_message(q))
        req=build_request(q,{'response_text':'ABSTAIN'},'judge',{'judge_model':'test','judge_max_tokens':512,'max_new_tokens':64})
        self.assertEqual(json.loads(req['messages'][1]['content'])['max_output_tokens'],64)
    def test_question_limit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'q.jsonl';p.write_text('\n'.join(json.dumps({'key':k,'gold_answerability':'A'}) for k in ('a','b')))
            self.assertEqual(len(read_questions(p,1)),1)
            self.assertNotEqual(digest(['a']),digest(['a','b']))
if __name__=='__main__':unittest.main()
