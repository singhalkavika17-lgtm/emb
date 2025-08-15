import os
from datetime import datetime
import gradio as gr
import streamlit as st
from dotenv import load_dotenv
from mistralai import Mistral

# --- Load API key from .env or Streamlit secrets ---
if os.path.exists(".env"):
    load_dotenv()
API_KEY = os.getenv("MISTRAL_API_KEY") or st.secrets.get("MISTRAL_API_KEY")

if not API_KEY:
    raise ValueError("No MISTRAL_API_KEY found. Please set it in .env (local) or Streamlit secrets (cloud).")

# --- Mistral client ---
client = Mistral(api_key=API_KEY)

LOG_FILE = "chat_logs.txt"

def save_chat_log(user, bot):
    """Append chat message pair to log file."""
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
        f.write(f"{timestamp} USER: {user}\n")
        f.write(f"{timestamp} BOT: {bot}\n\n")

def respond(message, chat_history):
    messages = [
        {"role": "system", "content": "You are a calm empathetic listener. Do not be too empathetic or kind, act like a friend for the user. Your response to greetings should be 5-10 words. Answer shorter inputs with short responses of 20-30 words and longer ones with 50 words. Ask one open-ended question that encourages the user to share more"}
    ]
    for user, bot in chat_history:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": bot})
    messages.append({"role": "user", "content": message})

    response = client.chat.complete(
        model="mistral-large-latest",
        messages=messages,
        temperature=0.7,
        max_tokens=300
    )

    reply = response.choices[0].message.content
    chat_history.append((message, reply))
    save_chat_log(message, reply)
    return "", chat_history

# --- Build Gradio UI ---
with gr.Blocks() as demo:
    gr.Markdown("## Empathetic Chatbot (Mistral)")
    chatbot = gr.Chatbot(height=420)
    msg = gr.Textbox(placeholder="Type your message and press Return or click done")

    with gr.Row():
        done_btn = gr.Button("✅ Done")
        clear_btn = gr.Button("🗑️ Clear conversation")

    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    done_btn.click(respond, [msg, chatbot], [msg, chatbot])
    clear_btn.click(lambda: [], outputs=chatbot)

# --- Local vs Streamlit Cloud run ---
if "STREAMLIT_SERVER" in os.environ:  
    # On Streamlit Cloud: embed Gradio in iframe
    import threading

    def run_gradio():
        demo.launch(server_name="0.0.0.0", server_port=7860, share=False)

    threading.Thread(target=run_gradio).start()

    st.title("Empathetic Chatbot (Mistral)")
    st.markdown("This is an embedded Gradio app.")
    st.components.v1.iframe("http://localhost:7860", height=600)

else:
    # Local run
    demo.launch(share=False)