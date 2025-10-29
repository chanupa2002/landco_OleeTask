# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from rag_engine import RAGEngine
from price_engine import calculate_price
import os
import logging
import re
from collections import defaultdict

# ---------------------------
# Logging setup
# ---------------------------
logger = logging.getLogger("main")
logger.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)

# ---------------------------
# FastAPI setup
# ---------------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

print("GEMINI_API_KEY:", os.getenv("GEMINI_API_KEY"))
print("Starting LandSale Assistant API...")

# ---------------------------
# Lazy RAG engine
# ---------------------------
rag = None

# ---------------------------
# Session memory
# ---------------------------
session_memory = defaultdict(list)
MAX_SESSION_HISTORY = 10  # last 10 messages per session

# ---------------------------
# Request model
# ---------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: str  # track session for memory

# ---------------------------
# Greetings / small talk
# ---------------------------
GREETINGS = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
SMALL_TALK = {
    "how are you": "I’m just a bot, but I’m here to help you with land info! 😊",
    "what is your name": "I’m the LandSale Assistant 🤖"
}

# ---------------------------
# Allowed KB topics
# ---------------------------
ALLOWED_TOPICS = [
    "price", "perch", "calculate", "loan", "bank", "legal",
    "title", "stamp duty", "conversion", "zone", "urban", "suburban", "rural"
]

# ---------------------------
# Chat endpoint
# ---------------------------
@app.post("/chat")
async def chat(req: ChatRequest):
    global rag
    query = req.message.strip()
    session_id = req.session_id
    query_lower = query.lower()

    # Initialize RAG lazily
    if rag is None:
        rag = RAGEngine()

    # ---------------------------
    # Handle greetings
    # ---------------------------
    if query_lower in GREETINGS:
        if any("user_name" in msg for msg in session_memory[session_id]):
            user_name = next(msg["user_name"] for msg in session_memory[session_id] if "user_name" in msg)
            resp_text = f"Hello {user_name}! 👋 Welcome back to LandSale Co. How can I help you today?"
        else:
            resp_text = "Hello! 👋 Welcome to LandSale Co. I’m happy to help you. You can ask me about land prices, loan programs, legal fees, and more."
        session_memory[session_id].append({"role": "bot", "text": resp_text})
        return {"response": resp_text}

    # ---------------------------
    # Handle user introducing themselves
    # ---------------------------
    name_match = re.search(r"\bmy name is (\w+)\b", query_lower)
    if name_match:
        user_name = name_match.group(1).capitalize()
        session_memory[session_id].append({"role": "user", "text": query, "user_name": user_name})
        resp_text = f"Hi {user_name}! 👋 I’m happy to assist you with land info. Ask me about prices, loans, or legal fees."
        session_memory[session_id].append({"role": "bot", "text": resp_text})
        return {"response": resp_text}

    # ---------------------------
    # Handle small talk
    # ---------------------------
    for key, resp in SMALL_TALK.items():
        if key in query_lower:
            session_memory[session_id].append({"role": "bot", "text": resp})
            return {"response": resp}

    # ---------------------------
    # Dynamic unrelated check
    # ---------------------------
    if not any(word in query_lower for word in ALLOWED_TOPICS):
        resp_text = (
            "I’m here to assist you with land properties, prices, loans, and legal fees. "
            "Please ask questions related to land, calculations, or legal/loan info."
        )
        session_memory[session_id].append({"role": "bot", "text": resp_text})
        return {"response": resp_text}

    # ---------------------------
    # Price calculation queries
    # ---------------------------
    if any(word in query_lower for word in ["price", "perch", "calculate"]):
        nums = re.findall(r"[\d\.]+", query)
        if nums:
            try:
                perches = float(nums[0])
                result = calculate_price(perches)
                session_memory[session_id].append({"role": "user", "text": query, "last_price_query": result})
                resp_text = (
                    f"Sure! For {perches} perches, the total estimated cost would be Rs {result['total_price']:.2f}. "
                    f"This includes the base price of Rs {result['base_price']:.2f}, stamp duty Rs {result['stamp_duty']:.2f}, "
                    f"legal fees Rs {result['legal_fee']:.2f}, and a title search fee of Rs {result['title_search']:.2f}."
                )
                session_memory[session_id].append({"role": "bot", "text": resp_text})
                return {"response": resp_text}
            except Exception as e:
                logger.error("Price parse error: %s", e)
                resp_text = "I couldn't understand the number of perches. Try something like: 'Calculate price for 120 perches'."
                session_memory[session_id].append({"role": "bot", "text": resp_text})
                return {"response": resp_text}
        else:
            resp_text = "Please include the number of perches, e.g., 'price for 120 perches'."
            session_memory[session_id].append({"role": "bot", "text": resp_text})
            return {"response": resp_text}

    # ---------------------------
    # Retrieve last price query if any
    # ---------------------------
    last_price = None
    for msg in reversed(session_memory[session_id]):
        if "last_price_query" in msg:
            last_price = msg["last_price_query"]
            break

    if last_price:
        if "stamp duty" in query_lower:
            resp_text = f"Stamp duty is Rs {last_price['stamp_duty']:.2f}"
            session_memory[session_id].append({"role": "bot", "text": resp_text})
            return {"response": resp_text}
        elif "legal fee" in query_lower or "legal" in query_lower:
            resp_text = f"Legal fee is Rs {last_price['legal_fee']:.2f}"
            session_memory[session_id].append({"role": "bot", "text": resp_text})
            return {"response": resp_text}
        elif "title search" in query_lower:
            resp_text = f"Title search fee is Rs {last_price['title_search']:.2f}"
            session_memory[session_id].append({"role": "bot", "text": resp_text})
            return {"response": resp_text}

    # ---------------------------
    # Loan queries
    # ---------------------------
    if "loan" in query_lower or "bank" in query_lower:
        resp_text = (
            "Here are the loan options available:\n"
            "- Bank A: 10-year plan, 14% interest.\n"
            "- Bank B: 15-year plan, 12% interest."
        )
        session_memory[session_id].append({"role": "bot", "text": resp_text})
        return {"response": resp_text}

    # ---------------------------
    # Add user message to session memory
    # ---------------------------
    session_memory[session_id].append({"role": "user", "text": query})
    session_memory[session_id] = session_memory[session_id][-MAX_SESSION_HISTORY:]

    # ---------------------------
    # Use RAG engine for KB-based answers
    # ---------------------------
    combined_context = ""
    for msg in session_memory[session_id]:
        role = msg["role"]
        text = msg["text"]
        combined_context += f"{role.capitalize()}: {text}\n"

    try:
        prompt = f"""
You are a helpful assistant for LandSale Co., a real estate company in Sri Lanka.
Use ONLY the knowledge base below and the conversation context to answer the question.
Be friendly, clear, and concise.

Conversation Context:
{combined_context}

Current Question: {query}

Answer naturally and refer to previous context if necessary.
"""
        answer = rag.generate_answer(prompt)
    except Exception as e:
        logger.error("RAG generate failed: %s", e)
        answer = "Sorry, I couldn’t generate a response. Please try again."

    session_memory[session_id].append({"role": "bot", "text": answer})
    return {"response": answer}


# ---------------------------
# Build embeddings endpoint
# ---------------------------
@app.post("/build_embeddings")
async def build_embeddings():
    global rag
    if rag is None:
        rag = RAGEngine()
    try:
        rag.build_index_with_gemini()
        return {"status": "ok", "message": "FAISS index built and saved."}
    except Exception as e:
        logger.error("Failed to build embeddings: %s", e)
        raise HTTPException(status_code=500, detail=f"Failed to build embeddings: {e}")


# ---------------------------
# Health check
# ---------------------------
@app.get("/health")
async def health():
    return {"status": "ok"}
