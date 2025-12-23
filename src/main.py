from dotenv import load_dotenv
from flask import Flask, request
from langchain_community.llms import Ollama
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_community.document_loaders import PDFPlumberLoader
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.retrieval import create_retrieval_chain
from langchain_classic.prompts import PromptTemplate

import chromadb
import langchain

print("chromadb:", chromadb.__version__)
print("langchain:", langchain.__version__)

load_dotenv()

db_path = "db"

app = Flask(__name__)
llm = OllamaLLM(model="llama3.2")
embedding = FastEmbedEmbeddings()
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1024, chunk_overlap=20, is_separator_regex=False)

raw_prompt = PromptTemplate.from_template(
    """
    <s>[INST] You are a technical assistant good at searching documents. If you do not have an answer from the provided information say so. [/INST]</s>
    [INST] {input}
            Context: {context}
            Answer:
    [/INST]
    """)

def serialize_docs(docs):
    return [
        {
            "page_content": d.page_content,
            "metadata": d.metadata
        }
        for d in docs
    ]

@app.route("/ask_pdf", methods=["POST"])
def aiPost():
    print("Post /ask_pdf called")
    json_content = request.json
    query = json_content.get("query")

    print(f"query: {query}")
    vector_store = Chroma(persist_directory=db_path, embedding_function=embedding)
    retriever = vector_store.as_retriever(
        searcg_type="similarity_score_threshold",
        search_kwargs={
            "k": 20,
        }
    )

    document_chain = create_stuff_documents_chain(llm, raw_prompt)
    chain = create_retrieval_chain(retriever, document_chain)
    result = chain.invoke({"input" : query})
    print(result)

    sources = []
    for doc in result["context"]:
        sources.append(
            { "source":doc.metadata["source"], "page_content": doc.page_content }
        )

    resp_answer = {"response": result["answer"], "sources": sources}
    return resp_answer

@app.route("/pdf", methods=["POST"])
def pdfPost():
    file = request.files["file"]
    file_name = file.filename
    save_path = "pdf/" + file_name
    file.save(save_path)

    loader = PDFPlumberLoader(save_path)
    docs = loader.load_and_split()
    chunks = text_splitter.split_documents(docs)
    
    vector_store = Chroma.from_documents(documents=chunks, embedding=embedding, persist_directory=db_path)
    vector_store.persist()

    print(f"file name: {file_name}")
    print(f"doc length: {len(docs)}")
    print(f"chunks len: {len(chunks)}")

    resp = {
        "status": "success", 
        "filename": file_name,
        "doc_len":len(docs),
        "chunks": len(chunks)
    }
    return resp

def start_app():
    app.run(host="0.0.0.0", port=8000, debug=True)

if __name__ == "__main__":
    start_app()