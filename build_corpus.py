"""Build a reproducible corpus from CPython documentation, v3.13.0 (PSF license)."""
import gzip, json, pathlib, tarfile, urllib.request, sys, re
VERSION="v3.13.0"
ARCHIVE=f"https://api.github.com/repos/python/cpython/tarball/{VERSION}"
BASE="https://docs.python.org/3.13/library/"
def build(archive, out="corpus.json.gz"):
    docs=[]
    with tarfile.open(archive) as t:
        for m in sorted(t.getmembers(),key=lambda m:m.name):
            if not re.search(r"/Doc/library/[^/]+\.rst$",m.name) or not m.isfile(): continue
            slug=pathlib.PurePosixPath(m.name).stem
            source=t.extractfile(m).read().decode("utf-8")
            if len(source)<350: continue
            docs.append({"id":slug,"url":BASE+slug+".html","text":source})
        license_file=next(m for m in t.getmembers() if m.name.count("/")==1 and m.name.endswith("/LICENSE"))
        pathlib.Path("CORPUS_LICENSE.txt").write_bytes(t.extractfile(license_file).read())
    with open(out,"wb") as raw:
        with gzip.GzipFile(fileobj=raw,mode="wb",mtime=0) as f:f.write(json.dumps(docs,ensure_ascii=False).encode())
    print(f"{len(docs)} source documents → {out}")
if __name__=="__main__":
    if len(sys.argv)>1: archive=sys.argv[1]
    else:
        archive="cpython.tar.gz"
        urllib.request.urlretrieve(ARCHIVE,archive)
    build(archive)
