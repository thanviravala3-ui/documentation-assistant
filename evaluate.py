import json,time,platform
from pathlib import Path
from rag import Retriever,load_docs
def main():
    docs=load_docs(); questions=json.loads(Path(__file__).with_name("questions.json").read_text())
    r=Retriever(docs); ids={d["id"] for d in docs}
    assert len(questions)==50 and all(src in ids for _,src in questions),set(src for _,src in questions)-ids
    r.index_vectors()
    results={"corpus_documents":len(docs),"chunks":len(r.passages),"questions":len(questions),"metric":"expected source in top 1 / top 5, not answer correctness","backend":"local hashed TF-IDF + BM25, "+("FAISS" if r.index else "NumPy"),"modes":{}}
    for mode in ("baseline","tuned"):
        rows=[];t=time.perf_counter()
        for q,expected in questions:
            found=[p["id"] for p in r.search(q,5,mode)]
            rows.append({"question":q,"expected":expected,"retrieved":found,"hit1":found[:1]==[expected],"hit5":expected in found})
        results["modes"][mode]={"top1":sum(x["hit1"] for x in rows)/len(rows),"top5":sum(x["hit5"] for x in rows)/len(rows),"seconds":round(time.perf_counter()-t,3),"cases":rows}
    Path("evaluation.json").write_text(json.dumps(results,indent=2))
    print(json.dumps({k:v for k,v in results.items() if k!="modes"},indent=2))
    for mode,m in results["modes"].items(): print(mode, {k:v for k,v in m.items() if k!="cases"})
if __name__=="__main__":main()
