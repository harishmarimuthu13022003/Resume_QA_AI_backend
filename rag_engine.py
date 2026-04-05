import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from vector_store import get_vector_store

load_dotenv()

# ✅ API Key & Model Configuration
# We use two Gemini keys and two Groq keys for redundancy and rate-limit handling
GEMINI_KEYS = [
    os.getenv("GOOGLE_API_KEY_1"),
    os.getenv("GOOGLE_API_KEY_2")
]
GROQ_KEYS = [
    os.getenv("GROQ_API_KEY_1"),
    os.getenv("GROQ_API_KEY_2")
]

# Filter out empty/None keys
GEMINI_KEYS = [k for k in GEMINI_KEYS if k]
GROQ_KEYS = [k for k in GROQ_KEYS if k]

# Maintain a rotation index to balance calls across available keys
_current_index = 0

def get_llm():
    """
    Returns the next available LLM based on round-robin key rotation.
    Cycles through Gemini keys then Groq keys.
    """
    global _current_index
    
    # Construct pool of available configurations
    configs = []
    for k in GEMINI_KEYS:
        configs.append({
            "type": "gemini",
            "key": k,
            "model": "gemini-2.0-flash"
        })
    for k in GROQ_KEYS:
        configs.append({
            "type": "groq",
            "key": k,
            "model": "llama-3.3-70b-versatile" # Highly capable free model on Groq
        })
    
    if not configs:
        raise ValueError("No API keys found in .env (Add GOOGLE_API_KEY_1/2 or GROQ_API_KEY_1/2)")
    
    # Pick next config and increment index
    config = configs[_current_index % len(configs)]
    _current_index += 1
    
    try:
        if config["type"] == "gemini":
            print(f"🔄 Rotating to: Gemini (Key suffix: ...{config['key'][-4:]})")
            return ChatGoogleGenerativeAI(
                model=config["model"],
                temperature=0,
                google_api_key=config["key"]
            )
        else:
            print(f"🔄 Rotating to: Groq / {config['model']} (Key suffix: ...{config['key'][-4:]})")
            return ChatGroq(
                model=config["model"],
                temperature=0,
                groq_api_key=config["key"]
            )
    except Exception as e:
        print(f"❌ Error initializing {config['type']} model: {str(e)}")
        raise e

def ask_question(query):
    print(f"🔍 Processing question: {query}")
    
    try:
        # 1. Get Vector DB
        vectordb = get_vector_store()
        
        # 2. Retrieve relevant context
        retriever = vectordb.as_retriever(search_kwargs={"k": 3})
        docs = retriever.invoke(query)
        
        if not docs:
            return "No relevant information found in the uploaded resumes. Please upload resumes first."

        context = "\n".join([doc.page_content for doc in docs])

        # 3. Prepare Prompt
        prompt = f"""
You are an AI recruiter assistant.

Answer the question based only on the resume context provided below.

Return response in this exact format:

Candidate: <name>
Match Reason: <reason>
Source: Resume section – Work Experience

Context:
{context}

Question:
{query}
"""

        # 4. Loop Function for API Calling (Retry Logic)
        # We try each available key/provider once if the previous one fails
        num_configs = len(GEMINI_KEYS) + len(GROQ_KEYS)
        if num_configs == 0: num_configs = 1 # Attempt once to show error if no keys
        
        last_error = "Unknown Error"
        
        for attempt in range(num_configs):
            try:
                llm = get_llm()
                response = llm.invoke(prompt)
                print(f"✅ Successfully generated answer on attempt {attempt + 1}")
                return response.content
            except Exception as e:
                print(f"⚠️ Attempt {attempt + 1} failed: {str(e)}")
                last_error = str(e)
                # Loop continues to next key in get_llm()
                continue
        
        return f"❌ All API attempts failed. Last error: {last_error}"
        
    except Exception as e:
        print(f"❌ System Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return f"Error: {str(e)}"
