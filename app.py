import os,streamlit as st
from rag import Retriever,load_docs,answer
st.set_page_config(page_title="Documentation Assistant",page_icon="🛰️")
st.title("Technical Documentation Assistant")
st.caption("Python 3.13 reference • source-grounded retrieval")
with st.sidebar:
    cloud=st.checkbox("Use Amazon Bedrock (requires AWS credentials; incurs usage charges)")
    emb=st.checkbox("Titan embeddings (builds paid index)",disabled=not cloud)
    st.caption("Offline mode uses local hashed vectors, FAISS if installed, and BM25 ranking.")
@st.cache_resource(show_spinner="Building retrieval index…")
def init(emb):
    return Retriever(load_docs(bucket=os.getenv("CORPUS_BUCKET"),key=os.getenv("CORPUS_KEY")),backend="bedrock" if emb else "local")
r=init(emb)
st.metric("Indexed source documents",len(r.docs))
if "messages" not in st.session_state: st.session_state.messages=[]
for role,data in st.session_state.messages:
    with st.chat_message(role): st.write(data)
if q:=st.chat_input("Ask about Python…"):
    st.chat_message("user").write(q);st.session_state.messages.append(("user",q))
    try:
        with st.spinner("Retrieving sources…"): result=answer(q,r,cloud)
        response=result["answer"]+"\n\n**Sources**\n"+"\n".join(f"- [{i+1}: {p['id']}]({p['url']})" for i,p in enumerate(result["sources"]))
        st.chat_message("assistant").write(response);st.session_state.messages.append(("assistant",response))
    except Exception as e:st.error(f"Request failed: {type(e).__name__}. Check configuration and access.")
