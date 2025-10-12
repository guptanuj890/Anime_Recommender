from chromadb import Client

client = Client()
collection = client.get_collection("chroma_db")  # replace with your collection name

# Check total count
print("Number of embeddings:", collection.count())

# Fetch a few entries
results = collection.get(limit=5)
print(results["ids"])
print(results["embeddings"][0][:10])  # print first 10 dims
