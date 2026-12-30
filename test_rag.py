import unittest
from rag import Retriever,load_docs,chunks,answer
class TestRag(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs=load_docs(); cls.r=Retriever(cls.docs)
    def test_corpus(self):self.assertGreaterEqual(len(self.docs),200)
    def test_chunks(self):self.assertTrue(all('url' in p and len(p['text'])>0 for p in chunks(self.docs[:5])))
    def test_citation(self):
        result=answer("How to parse JSON using json.loads?",self.r)
        self.assertTrue(any(p["id"]=="json" for p in result["sources"]))
        self.assertIn("[1]",result["answer"])
    def test_empty(self): self.assertEqual(self.r.search("the and"),[])
if __name__=="__main__":unittest.main()
