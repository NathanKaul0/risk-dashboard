from openai import OpenAI
import streamlit as st

def get_client():
    return OpenAI(api_key=st.secrets["OPENAI_API_KEY"])

def generate_report(system_prompt: str, user_prompt: str, model: str = "gpt-4o") -> str:
    client = get_client()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
    )
    return response.choices[0].message.content

def stream_chat(messages: list, model: str = "gpt-4o"):
    """Stream a chat response; yields text chunks."""
    client = get_client()
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.5,
        stream=True,
    )
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta and delta.content:
            yield delta.content