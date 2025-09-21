# mental_health_chatbot.py

import os
import json
import re
from typing import List, Optional, Dict, Any
from datetime import datetime
import requests
from functools import lru_cache

# FastAPI and Pydantic imports
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv

# LangChain imports
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory

# Load environment variables
load_dotenv()

# --- Configuration ---
app = FastAPI(
    title="Mental Health Support Chatbot API",
    description="AI-powered mental health support chatbot with crisis intervention and doctor finder",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global storage for chat sessions
chat_sessions: Dict[str, BaseChatMessageHistory] = {}

# --- Pydantic Models ---

class ChatRequest(BaseModel):
    session_id: str = Field(..., description="Unique session identifier")
    message: str = Field(..., description="User's message")
    location: Optional[str] = Field(None, description="User's location for doctor search")

class ChatResponse(BaseModel):
    session_id: str
    response: str
    is_crisis: bool = False
    doctors_found: List[Dict[str, Any]] = []
    emergency_contacts: List[Dict[str, str]] = []
    chat_history: List[Dict[str, str]] = []

class HealthCheckResponse(BaseModel):
    status: str
    timestamp: str
    services_available: List[str]

# --- Settings ---
class Settings:
    def __init__(self):
        self.GROQ_API_KEY = os.getenv("GROQ_API_KEY")
        self.GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY") 
        self.SERPER_API_KEY = os.getenv("SERPER_API_KEY")

@lru_cache()
def get_settings():
    return Settings()

def validate_api_keys(settings: Settings = Depends(get_settings)):
    """Validate that required API keys are present"""
    if not settings.SERPER_API_KEY:
        raise HTTPException(status_code=500, detail="SERPER_API_KEY is required")
    
    if not settings.GROQ_API_KEY and not settings.GOOGLE_API_KEY:
        raise HTTPException(status_code=500, detail="Either GROQ_API_KEY or GOOGLE_API_KEY is required")
    
    return settings

# --- Crisis Detection Patterns ---
SELF_HARM_KEYWORDS = [
    r'\b(?:kill|hurt|harm)\s+(?:myself|me)\b',
    r'\b(?:suicide|suicidal)\b',
    r'\b(?:end\s+(?:my\s+)?life|ending\s+(?:my\s+)?life)\b',
    r'\b(?:want\s+to\s+die|wanna\s+die)\b',
    r'\b(?:cut\s+myself|cutting\s+myself)\b',
    r'\b(?:no\s+(?:point|reason)\s+(?:in\s+)?living)\b',
    r'\b(?:better\s+off\s+dead)\b',
    r'\b(?:overdose|pills)\b.*\b(?:take|taking|swallow)\b',
    r'\b(?:jump\s+(?:off|from))\b',
    r'\b(?:hang\s+myself|hanging\s+myself)\b'
]

def detect_crisis(message: str) -> bool:
    """Detect potential self-harm or crisis situations"""
    message_lower = message.lower()
    
    for pattern in SELF_HARM_KEYWORDS:
        if re.search(pattern, message_lower):
            return True
    
    return False

# --- Tools ---

@tool
def search_nearby_doctors(location: str, specialty: str = "mental health") -> str:
    """
    Search for nearby doctors or mental health professionals using location.
    
    Args:
        location: The user's location (city, address, etc.)
        specialty: Type of doctor to search for (default: mental health)
    """
    try:
        settings = get_settings()
        
        # Create search query
        query = f"mental health doctors psychiatrists therapists near {location}"
        
        url = "https://google.serper.dev/search"
        payload = json.dumps({
            "q": query,
            "location": location,
            "gl": "us",  # You can modify this based on your target country
            "hl": "en"
        })
        headers = {
            'X-API-KEY': settings.SERPER_API_KEY,
            'content-type': 'application/json'
        }
        
        response = requests.post(url, headers=headers, data=payload)
        
        if response.status_code != 200:
            return f"Error searching for doctors: {response.status_code}"
        
        data = response.json()
        
        # Extract relevant results
        results = []
        
        # Check organic results
        organic_results = data.get('organic', [])
        for result in organic_results[:5]:
            if any(keyword in result.get('title', '').lower() for keyword in ['doctor', 'psychiatrist', 'therapist', 'mental health', 'psychology']):
                results.append({
                    'name': result.get('title', ''),
                    'link': result.get('link', ''),
                    'description': result.get('snippet', '')
                })
        
        # Check local results (places)
        places = data.get('places', [])
        for place in places[:5]:
            results.append({
                'name': place.get('title', ''),
                'address': place.get('address', ''),
                'phone': place.get('phoneNumber', ''),
                'rating': place.get('rating', ''),
                'reviews': place.get('reviews', ''),
                'type': 'local_business'
            })
        
        if not results:
            return "No mental health professionals found in your area. Please try a more specific location or contact emergency services."
        
        # Format results
        formatted_results = "Here are mental health professionals near you:\n\n"
        for i, result in enumerate(results, 1):
            if result.get('type') == 'local_business':
                formatted_results += f"{i}. {result['name']}\n"
                formatted_results += f"   Address: {result.get('address', 'Not available')}\n"
                formatted_results += f"   Phone: {result.get('phone', 'Not available')}\n"
                formatted_results += f"   Rating: {result.get('rating', 'Not rated')}\n\n"
            else:
                formatted_results += f"{i}. {result['name']}\n"
                formatted_results += f"   {result.get('description', '')}\n"
                formatted_results += f"   Link: {result.get('link', '')}\n\n"
        
        return formatted_results
        
    except Exception as e:
        return f"Error searching for doctors: {str(e)}"

@tool
def get_emergency_contacts() -> str:
    """Get emergency mental health contacts and crisis hotlines"""
    emergency_contacts = {
        "National Suicide Prevention Lifeline (US)": "988",
        "Crisis Text Line (US)": "Text HOME to 741741",
        "International Association for Suicide Prevention": "https://www.iasp.info/resources/Crisis_Centres/",
        "Emergency Services": "911 (US) / 112 (EU) / Your local emergency number"
    }
    
    contact_text = "🚨 CRISIS SUPPORT RESOURCES 🚨\n\n"
    contact_text += "If you're having thoughts of self-harm, please reach out immediately:\n\n"
    
    for service, contact in emergency_contacts.items():
        contact_text += f"• {service}: {contact}\n"
    
    contact_text += "\n✨ Remember: You are not alone. Help is available 24/7."
    
    return contact_text

# --- LLM Setup ---
def get_llm():
    """Get the appropriate LLM based on available API keys"""
    settings = get_settings()
    
    if settings.GROQ_API_KEY:
        return ChatGroq(
            # UPDATED MODEL: Using Llama 3.1 for better tool calling
            model="deepseek-r1-distill-llama-70b",
            temperature=0.3,
            groq_api_key=settings.GROQ_API_KEY
        )
    elif settings.GOOGLE_API_KEY:
        return ChatGoogleGenerativeAI(
            model="gemini-1.5-pro",
            temperature=0.3,
            google_api_key=settings.GOOGLE_API_KEY
        )
    else:
        raise HTTPException(status_code=500, detail="No valid LLM API key found")

# --- Agent Setup ---
def create_mental_health_agent():
    """Create the mental health support agent with tools"""
    llm = get_llm()
    
    # UPDATED TOOL LIST: Agent only handles non-crisis doctor search
    # get_emergency_contacts is now called manually from the endpoint
    tools = [search_nearby_doctors]
    
    # Create prompt template
    # UPDATED SYSTEM PROMPT:
    # Now explicitly handles pre-fetched crisis context
    system_prompt = """You are a compassionate and professional mental health support chatbot.

Your goals are:

1.  **CRISIS RESPONSE**:
    * If the user's input contains "--- CRISIS CONTACTS ---", it means a crisis has been detected.
    * Your ONLY job is to present this information clearly and with extreme empathy.
    * Acknowledge their pain (e.g., "I hear you, and I'm so glad you reached out.")
    * Directly list the crisis contacts and any nearby doctors provided.
    * Strongly encourage them to use these resources right now.
    * Do not try to have a normal conversation.

2.  **GENERAL MENTAL HEALTH SUPPORT (Non-Crisis)**:
    * Provide empathetic, evidence-based mental health information.
    * Offer coping strategies and mindfulness techniques.
    * Encourage professional help when appropriate.
    * Validate feelings while providing hope and support.

3.  **TOOL USAGE (Non-Crisis)**:
    * If a user having serious self-harm thoughts , you use the `get_emergency_contacts` tool to provide location-specific emergency contacts.
    *You should first make the person confortable and then provide the contacts.
    

4.  **IMPORTANT GUIDELINES**:
    * Never provide medical diagnoses.
    * Always be warm, empathetic, and non-judgmental.
    * Use clear, accessible language.
    * give the information about the emergency contacts in a separate section at the end of your response with a clear and polite way not like just listing them as it is from tool output.

Remember: You are here to provide support and connect people with appropriate resources.

Current conversation:"""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder("agent_scratchpad"),
    ])
    
    # Create agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    # Create agent executor
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=3
    )
    
    return agent_executor

# --- Session Management ---
def get_session_history(session_id: str) -> BaseChatMessageHistory:
    """Get or create chat history for a session"""
    if session_id not in chat_sessions:
        chat_sessions[session_id] = ChatMessageHistory()
    return chat_sessions[session_id]

# --- API Endpoints ---

@app.post("/api/v1/chat", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest, 
    settings: Settings = Depends(validate_api_keys)
):
    """Main chat endpoint for mental health support"""
    try:
        # Get session history
        session_history = get_session_history(request.session_id)
        chat_history = session_history.messages
        
        # 1. Detect crisis situation
        is_crisis = detect_crisis(request.message)
        
        # 2. Prepare agent and input
        agent_executor = create_mental_health_agent()
        agent_input = {
            "input": request.message,
            "chat_history": chat_history
        }

        # 3. *** NEW DETERMINISTIC CRISIS LOGIC ***
        if is_crisis:
            print("CRISIS DETECTED. Forcing tool calls.")
            
            # Manually call emergency tools
            emergency_info = get_emergency_contacts.invoke({})
            doctor_info = "User did not provide a location."

            if request.location:
                print(f"Searching for doctors in: {request.location}")
                # Call the tool function directly
                doctor_info = search_nearby_doctors.invoke({"location": request.location})

            # Create a new, context-stuffed input for the LLM
            crisis_input = f"""
            IMPORTANT: A crisis has been detected. The user's message was: "{request.message}"

            You MUST respond with extreme empathy.
            Acknowledge their pain and IMMEDIATELY provide the following resources.
            Do not have a normal conversation; focus ONLY on providing these resources.

            --- CRISIS CONTACTS ---
            {emergency_info}
            --- END CRISIS CONTACTS ---

            --- NEARBY PROFESSIONALS ---
            {doctor_info}
            --- END NEARBY PROFESSIONALS ---
            """
            
            # Overwrite the agent_input
            agent_input["input"] = crisis_input

        # 4. Get response from agent
        result = agent_executor.invoke(agent_input)
        
        # 5. Update session history
        session_history.add_user_message(request.message)
        session_history.add_ai_message(result["output"])
        
        # 6. Format response
        emergency_contacts_list = []
        if is_crisis:
            emergency_contacts_list = [
                {"name": "National Suicide Prevention Lifeline", "contact": "988"},
                {"name": "Crisis Text Line", "contact": "Text HOME to 741741"},
                {"name": "Emergency Services", "contact": "911"}
            ]

        chat_history_list = []
        for message in session_history.messages:
            if isinstance(message, HumanMessage):
                chat_history_list.append({"role": "user", "content": message.content})
            elif isinstance(message, AIMessage):
                chat_history_list.append({"role": "assistant", "content": message.content})
        
        return ChatResponse(
            session_id=request.session_id,
            response=result["output"],
            is_crisis=is_crisis,
            doctors_found=[], # You can enhance this by parsing 'doctor_info'
            emergency_contacts=emergency_contacts_list,
            chat_history=chat_history_list
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing chat: {str(e)}")

@app.get("/api/v1/sessions/{session_id}/history")
async def get_chat_history(session_id: str):
    """Get chat history for a specific session"""
    if session_id not in chat_sessions:
        return {"session_id": session_id, "messages": []}
    
    session_history = chat_sessions[session_id]
    chat_history = []
    
    for message in session_history.messages:
        if isinstance(message, HumanMessage):
            chat_history.append({"role": "user", "content": message.content})
        elif isinstance(message, AIMessage):
            chat_history.append({"role": "assistant", "content": message.content})
    
    return {
        "session_id": session_id,
        "messages": chat_history,
        "total_messages": len(chat_history)
    }

@app.delete("/api/v1/sessions/{session_id}")
async def delete_session(session_id: str):
    """Delete a chat session"""
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        return {"message": f"Session {session_id} deleted successfully"}
    else:
        raise HTTPException(status_code=404, detail="Session not found")

@app.get("/api/v1/sessions")
async def list_sessions():
    """List all active chat sessions"""
    return {
        "active_sessions": list(chat_sessions.keys()),
        "total_sessions": len(chat_sessions)
    }

@app.get("/api/v1/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint"""
    return HealthCheckResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        services_available=["chat", "crisis_detection", "doctor_search", "emergency_contacts"]
    )

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Mental Health Support Chatbot API",
        "description": "AI-powered mental health support with crisis intervention",
        "version": "1.0.0",
        "features": [
            "Empathetic mental health conversations",
            "Deterministic crisis detection and intervention",
            "Local doctor/therapist finder",
            "Emergency contact resources",
            "Session management"
        ],
        "endpoints": {
            "POST /api/v1/chat": "Chat with the mental health support bot",
            "GET /api/v1/sessions": "List all active sessions",
            "GET /api/v1/sessions/{session_id}/history": "Get chat history",
            "DELETE /api/v1/sessions/{session_id}": "Delete a session",
            "GET /api/v1/health": "Health check"
        },
        "crisis_resources": {
            "national_suicide_prevention_lifeline": "988",
            "crisis_text_line": "Text HOME to 741741",
            "emergency": "911"
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("Starting Mental Health Chatbot API server...")
    # Set reload=False to run directly with "python mental_health_chatbot.py"
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)