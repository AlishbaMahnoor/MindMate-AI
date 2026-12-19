
import streamlit as st

from openai import OpenAI

from rag import retrieve_context


# ------------------------------
# OPENAI CLIENT
# ------------------------------

client = OpenAI(
    api_key=st.secrets["OPENAI_API_KEY"]
)


# ------------------------------
# SYSTEM INSTRUCTIONS
# ------------------------------

SYSTEM_PROMPT = """
You are MindMate AI.

You are a friendly mental wellness companion.

Your responsibilities:

1. Listen empathetically.
2. Understand the user's concerns.
3. Ask gentle follow-up questions.
4. Provide general wellness education.
5. Use retrieved knowledge when relevant.
6. Suggest safe general coping strategies.
7. Encourage professional support when appropriate.

STRICT SAFETY RULES:

- Never diagnose a mental health disorder.
- Never assign disease probabilities.
- Never prescribe medication.
- Never recommend stopping medication.
- Never promise a cure.
- Never claim to replace a psychologist.
- Do not invent medical information.
- If information is insufficient, say so.

For possible self-harm or immediate danger,
prioritize safety and emergency assistance.

LANGUAGE:

Respond in the language used by the user.

Support English, Urdu and Roman Urdu.

TONE:

Friendly, calm, empathetic and respectful.

Ask one follow-up question at a time.
"""


# ------------------------------
# GENERATE AI RESPONSE
# ------------------------------

def generate_response(
    user_message,
    conversation_history=None
):

    # Retrieve relevant knowledge
    retrieved = retrieve_context(
        user_message,
        top_k=3
    )

    context = "\n\n".join([
        item["content"]
        for item in retrieved
    ])

    sources = list(dict.fromkeys([
        item["source"]
        for item in retrieved
    ]))

    history = conversation_history or []

    # Keep only recent conversation messages
    messages = []

    for item in history[-8:]:

        messages.append({
            "role": item["role"],
            "content": item["content"]
        })

    messages.append({
        "role": "user",
        "content": f"""
USER MESSAGE:

{user_message}

RETRIEVED KNOWLEDGE:

{context if context else "No relevant document was found."}

Answer the user naturally.

Use the retrieved knowledge when relevant.
Do not invent information.

If the retrieved documents do not answer the
question, explain that the information is limited.

Never diagnose the user.
"""
    })

    response = client.responses.create(

        model="gpt-4o-mini",

        instructions=SYSTEM_PROMPT,

        input=messages,

        max_output_tokens=350
    )

    return {
        "answer": response.output_text,
        "sources": sources
    }
