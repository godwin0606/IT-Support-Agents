from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from typing import List
from langchain.schema import Document
import torch
from langchain_huggingface import HuggingFaceEmbeddings
import json


#Extract text from pdf file

# def load_pdf_files(data):

#     loader = DirectoryLoader(

#         data,
#         glob = "*.pdf",
#         loader_cls = PyPDFLoader
#     )

#     documents = loader.load()

#     return documents




# --- STEP 1: Extract text from JSON ---

def extract_text_from_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)

    texts = []
    for item in data:  # JSON is a list of dicts
        problem = item.get("problem", "")
        solution = item.get("solution", "")
        category = item.get("category", "Unknown")

        if problem or solution:
            combined = f"Category: {category}\nProblem: {problem}\nSolution: {solution}"
            texts.append(combined)

    return texts





def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:

    minimal_docs: List[Document] = []

    for doc in docs:
        src = doc.metadata.get("source")
        minimal_docs.append(

            Document(

                page_content = doc.page_content,
                metadata = {"source" : src}
            )
        )

    return minimal_docs



# Split the texxt into smaller chunks

def text_split(minimal_docs):

    text_splitter = RecursiveCharacterTextSplitter(

        chunk_size = 500,
        chunk_overlap = 20,
        length_function = len
    )

    text_chunks = text_splitter.split_documents(minimal_docs)

    return text_chunks


#Embedddings using Huggingface


def download_embeddings():

    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(

        model_name = model_name,
        model_kwargs = {"device" : "cuda" if torch.cuda.is_available() else "cpu"}
    )


    return embeddings
