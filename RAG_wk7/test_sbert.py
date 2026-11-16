from sentence_transformers import SentenceTransformer

def test1():
    #1. Load a pretrained Sentence Transformer model
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    # The sentences to encode
    sentences = [
        "The weather is lovely today.",
        "It's so sunny outside!",
        "He drove to the stadium."
    ]

    #2. Calculate emmbeddings by calling model.encode()
    embeddings = model.encode(sentences)
    print(embeddings.shape)

    # 3. Calculate the embedding similarities
    similarities = model.similarity(embeddings, embeddings)
    print(similarities)

def test2():
    # 1. Load a model that supports both text and images
    model = SentenceTransformer("Qwen/Qwen3-VL-Embedding-2B")

    # 2. Encode images from URLs
    img_embeddings = model.encode([
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg",
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg",
    ])

    # 3. Encode text queries (one matching + one hard negative per image)
    text_embeddings = model.encode([
        "A green car parked in front of a yellow building",
        "A red car driving on a highway",
        "A bee on a pink flower",
        "A wasp on a wooden table",
    ])

    # 4. Compute cross-modal similarities
    similarities = model.similarity(text_embeddings, img_embeddings)
    print(similarities)

def test3():
    model = SentenceTransformer("Qwen/Qwen3-VL-Embedding-2B")

    # Encode text queries with the query prompt
    query_embeddings = model.encode_query([
        "Find me a photo of a vehicle parked near a building",
        "Show me an image of a pollinating insect",
    ])

    # Encode document screenshots with the document prompt
    doc_embeddings = model.encode_document([
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/transformers/tasks/car.jpg",
        "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/bee.jpg",
    ])

    # Compute similarities
    similarities = model.similarity(query_embeddings, doc_embeddings)
    print(similarities)

if __name__ == "__main__":
    # test1()
    # test2()
    test3()