from embedder import embed_User_query
from vectorstore import search_in_pinecone
from llm import query_llm_with_context

def process_user_query(query: str):

    # Embed the user's query to create a vector representation 
    query_vector = embed_User_query(query)
    # Search the vector DB to find top matching chunks related to the usr's question
    matched_chunks = search_in_pinecone(query_vector)
    # Send the user query and the search results (query + context) to the LLM for Generating response
    generated_response = query_llm_with_context(query, matched_chunks)
    # Return both the generated response and the matched chunks so callers (UI or CLI) can decide how to present them
    return generated_response, matched_chunks

if __name__ == "__main__":
    user_query = "how many working day in week?"
    response, chunks = process_user_query(user_query)
    print(response)