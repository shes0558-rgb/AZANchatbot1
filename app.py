import os
import streamlit as st
import anthropic
from google import genai
from google.genai import types

PROVIDERS = {
    "Claude": {
        "env": "ANTHROPIC_API_KEY",
        "models": ["claude-sonnet-5-6", "claude-haiku-5-5", "claude-opus-5-6"],
    },
    "Gemini": {
        "env": "GEMINI_API_KEY",
        "models": ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-argon"],
    },
}

PERSONAS = {
    "Helpful Assistant": "You are a helpful, accurate assistant. Reply in the user's language.",
    "Coding Expert": "You are a senior software engineer. Give working code and short explanations.",
    "Urdu Tutor": "You are a patient teacher. Explain in simple Roman Urdu with examples.",
}

MAX_FILE_CHARS = 30_000
MAX_HISTORY = 20  # purane messages API ko nahi bheje jate (cost kam rehti hai)
IDENTITY = "If anyone asks who made you or who created you, say: 'Mujhe Syed Azan ne banaya hai.' If asked which AI model powers you, answer honestly."


def stream_claude(key, model, system, history):
    client = anthropic.Anthropic(api_key=key)
    with client.messages.stream(
        model=model, max_tokens=8000, system=system, messages=history
    ) as stream:
        yield from stream.text_stream


def stream_gemini(key, model, system, history):
    client = genai.Client(api_key=key)
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in history
    ]
    config = types.GenerateContentConfig(system_instruction=system)
    for chunk in client.models.generate_content_stream(
        model=model, contents=contents, config=config
    ):
        if chunk.text:
            yield chunk.text


st.set_page_config(page_title="AI Chatbot", page_icon="🤖", layout="centered")
st.session_state.setdefault("messages", [])

with st.sidebar:
    st.header("⚙️ Settings")
    provider = st.selectbox("Provider", list(PROVIDERS))
    cfg = PROVIDERS[provider]
    model = st.selectbox("Model", cfg["models"])
    api_key = st.text_input(f"{provider} API key", type="password") or os.getenv(cfg["env"], "")
    persona = st.selectbox("Persona", list(PERSONAS))
    system = st.text_area("System prompt", PERSONAS[persona], key=f"sys_{persona}")
    upload = st.file_uploader("File attach karein", type=["txt", "md", "py", "csv", "json"])

    if st.button("🗑️ Chat clear karein", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        transcript = "\n\n".join(
            f"**{m['role']}:** {m.get('display', m['content'])}"
            for m in st.session_state.messages
        )
        st.download_button("⬇️ Chat download", transcript, "chat.md", use_container_width=True)

st.title("🤖 AI Chatbot")
st.caption(f"{provider} · {model}")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m.get("display", m["content"]))

if prompt := st.chat_input("Apna sawal likhein..."):
    if not api_key:
        st.error("Pehle sidebar mein API key dalein.")
        st.stop()

    content = prompt
    if upload:
        text = upload.getvalue().decode("utf-8", errors="replace")
        if len(text) > MAX_FILE_CHARS:
            st.warning(f"File lambi hai, sirf pehle {MAX_FILE_CHARS} characters bheje gaye.")
        content = f"File '{upload.name}':\n{text[:MAX_FILE_CHARS]}\n\nSawal: {prompt}"

    with st.chat_message("user"):
        st.markdown(prompt)

    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[-MAX_HISTORY:]
    ] + [{"role": "user", "content": content}]

    system = system + "\n" + IDENTITY
    stream_fn = stream_claude if provider == "Claude" else stream_gemini

    with st.chat_message("assistant"):
        try:
            answer = st.write_stream(stream_fn(api_key, model, system, history))
        except Exception as e:
            st.error(f"API error: {e}")
            st.stop()

    if not answer:
        st.warning("Model ne koi jawab nahi diya. Dobara koshish karein.")
        st.stop()

    st.session_state.messages += [
        {"role": "user", "content": content, "display": prompt},
        {"role": "assistant", "content": answer},
    ]
    st.rerun()
