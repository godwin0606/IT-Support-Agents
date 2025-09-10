import os
from langchain.schema import Document
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from src.helper import download_embeddings, extract_text_from_json, filter_to_minimal_docs, text_split


load_dotenv()


PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PERPLEXITY_API_KEY = os.getenv("PERPLEXITY_API_KEY")

os.environ["PINECONE_API_KEY"] = PINECONE_API_KEY
os.environ["PERPLEXITY_API_KEY"] = PERPLEXITY_API_KEY



extracted_texts = extract_text_from_json(r"D:/Projects/IT-support-agent/IT-support-AI/data/knowledge_base.json")

extracted_docs = [
    Document(page_content=text, metadata={"source": "knowledge_base.json"})
    for text in extracted_texts
]

minimal_docs = filter_to_minimal_docs(extracted_docs)
text_chunks = text_split(minimal_docs)




embedding = download_embeddings()



pc = Pinecone(
   api_key = PINECONE_API_KEY
)


index_name = "it-support"

if not pc.has_index(index_name):
    pc.create_index(

        name = index_name,
        dimension = 384,
        metric = "cosine",
        spec = ServerlessSpec(cloud = "aws", region = "us-east-1")

    )


index = pc.Index(index_name)


# docsearch = PineconeVectorStore.from_documents(

#     documents = text_chunks,
#     embedding = embedding,
#     index_name = index_name
# )



# for loading existing index

docsearch = PineconeVectorStore.from_existing_index(

    embedding = embedding,
    index_name = index_name
)


print(docsearch)
print("completed!")