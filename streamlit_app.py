import streamlit as st
import requests
import uuid
from typing import List, Dict, Any

# --- Configuration ---
st.set_page_config(page_title="Hope: Your Mental Health Assistant", layout="centered")
st.title("Hope: Your Mental Health Assistant")
st.markdown("A safe space to talk, powered by AI. I am here to listen and help you find resources. **I am not a doctor.**")

# Define the backend API endpoint
BACKEND_URL = "https://hope-google-1.onrender.com/api/v1/chat"

# --- Session Management ---

# Initialize session_id
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi, I'm Hope. I'm here to listen. How are you feeling today?"}
    ]

# --- Sidebar for Session Control ---
with st.sidebar:
    st.header("Chat Controls")
    
    # Optional location input
    user_location = st.text_input("Your Location (Optional, for finding help):", placeholder="e.g., 'New York, NY'")

    # New Chat button
    if st.button("Start New Chat"):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = [
            {"role": "assistant", "content": "Hi, I'm Hope. I'm here to listen. How are you feeling today?"}
        ]
        st.rerun()

    st.markdown("---")
    st.subheader("Session Info")
    st.text_input("Current Session ID", value=st.session_state.session_id, disabled=True)
    st.markdown("Your session ID is unique to this conversation. A new chat will create a new ID.")

# --- Chat Interface ---

# Display existing chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get new user input
if prompt := st.chat_input("Share what's on your mind..."):
    
    # 1. Add user message to session state and display it
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 2. Prepare request payload for the backend
    payload = {
        "session_id": st.session_state.session_id,
        "message": prompt,
        "location": user_location if user_location else None
    }

    # 3. Call the backend and display the response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                # Send POST request
                response = requests.post(BACKEND_URL, json=payload)
                response.raise_for_status() # Raise an exception for bad status codes
                
                # Parse the JSON response
                data = response.json()
                assistant_response = data.get("response", "Sorry, I encountered an error.")
                
                # Display the main response
                st.markdown(assistant_response)

                # Add the assistant's response to session state
                st.session_state.messages.append({"role": "assistant", "content": assistant_response})
                
                # --- Handle Crisis ---
                # Check for crisis and display emergency contacts prominently
                if data.get("is_crisis") and data.get("emergency_contacts"):
                    st.error("It sounds like you're in serious distress. Please reach out to these resources immediately.")
                    contacts = data.get("emergency_contacts", [])
                    for contact in contacts:
                        st.warning(f"**{contact.get('name')}:** {contact.get('contact')}")

            except requests.exceptions.ConnectionError:
                st.error("Could not connect to the backend. Please make sure the `mental_health_chatbot.py` server is running.")
            except requests.exceptions.HTTPError as http_err:
                st.error(f"HTTP error occurred: {http_err} - {response.text}")
            except Exception as e:

                st.error(f"An unexpected error occurred: {e}")
