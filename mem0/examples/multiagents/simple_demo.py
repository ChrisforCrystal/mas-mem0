import os
from mem0 import Memory
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configuration
config = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": "doubao-seed-1-6-251015",
            "openai_base_url": "https://ark.cn-beijing.volces.com/api/v3",
            "api_key": os.getenv("ARK_API_KEY"),
            "max_tokens": 1000,
        }
    },
    "embedder": {
        "provider": "huggingface",
        "config": {
            "model": "all-MiniLM-L6-v2",
            "embedding_dims": 384,
        }
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "mem0_simple",
            "path": "./mem0_storage_simple",
            "embedding_model_dims": 384,
        }
    },
    "version": "v1.1" 
}

def main():
    print("Initialize Mem0...")
    m = Memory.from_config(config)

    # 1. Add Memory
    user_id = "user_123"
    print(f"\n[1] Adding memory for user: {user_id}")
    messages = [
        {"role": "user", "content": "I am working on a multi-agent system using Mem0 and LlamaIndex."},
        {"role": "assistant", "content": "That sounds interesting! What specific problems are you trying to solve?"},
        {"role": "user", "content": "I'm facing issues with embedding dimensions mismatch."}
    ]
    result = m.add(messages, user_id=user_id)
    print("Add Result:", result)

    # 2. Search Memory
    query = "What is the user working on?"
    print(f"\n[2] Searching memory with query: '{query}'")
    search_results = m.search(query, user_id=user_id)
    print("Search Results:")
    for memory in search_results["results"]:
        print(f" - {memory['memory']} (Score: {memory.get('score', 'N/A')})")

    # 3. Get All Memories
    print(f"\n[3] Getting all memories for user: {user_id}")
    all_memories = m.get_all(user_id=user_id)
    for memory in all_memories["results"]:
        print(f" - {memory['memory']}")

if __name__ == "__main__":
    main()
