import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(
    page_title="AI FAQ Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Mental Health AI FAQ Chatbot")
st.markdown("Ask me questions about mental health and I'll find the best answer for you!")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("Ask a question..."):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Call backend API
    try:
        response = requests.post(API_URL, json={"query": prompt})
        
        if response.status_code == 200:
            data = response.json()
            answer = data["answer"]
            score = data["similarity_score"]
            matched_q = data["matched_question"]
            
            # Display assistant response in chat message container
            with st.chat_message("assistant"):
                st.markdown(answer)
                if matched_q:
                    st.caption(f"Matched FAQ: '{matched_q}' (Confidence: {score:.2f})")
            
            # Add assistant response to chat history
            st.session_state.messages.append({"role": "assistant", "content": answer})
            
        else:
            error_msg = f"Error: {response.status_code} - {response.text}"
            with st.chat_message("assistant"):
                st.error(error_msg)
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            
    except requests.exceptions.ConnectionError:
        error_msg = "Error: Could not connect to the backend API. Please ensure the backend is running at http://127.0.0.1:8000."
        with st.chat_message("assistant"):
            st.error(error_msg)
        st.session_state.messages.append({"role": "assistant", "content": error_msg})
