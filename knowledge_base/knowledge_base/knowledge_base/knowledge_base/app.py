
import streamlit as st

from openai import OpenAI

from gtts import gTTS

from io import BytesIO

import hashlib

from agent import run_mindmate_agent


# ==================================
# PAGE CONFIGURATION
# ==================================

st.set_page_config(

    page_title="MindMate AI",

    page_icon="🧠",

    layout="centered"
)


# ==================================
# OPENAI CLIENT
# ==================================

client = OpenAI(

    api_key=st.secrets["OPENAI_API_KEY"]

)


# ==================================
# SESSION STATE
# ==================================

if "messages" not in st.session_state:

    st.session_state.messages = []


if "processed_inputs" not in st.session_state:

    st.session_state.processed_inputs = set()


if "language" not in st.session_state:

    st.session_state.language = "English"


# ==================================
# AUDIO TRANSCRIPTION
# ==================================

def transcribe_audio(audio_file):

    audio_file.seek(0)

    result = client.audio.transcriptions.create(

        model="gpt-4o-mini-transcribe",

        file=(
            "recording.wav",
            audio_file.getvalue(),
            "audio/wav"
        )

    )

    return result.text


# ==================================
# TEXT TO SPEECH
# ==================================

def generate_audio(text, language):

    language_code = {

        "English": "en",

        "Urdu": "ur"

    }

    code = language_code.get(
        language,
        "en"
    )

    buffer = BytesIO()

    tts = gTTS(

        text=text,

        lang=code

    )

    tts.write_to_fp(buffer)

    buffer.seek(0)

    return buffer


# ==================================
# HEADER
# ==================================

st.title("🧠 MindMate AI")

st.subheader(
    "Your AI Mental Wellness Companion"
)

st.write(
    "A friendly space to talk about your feelings."
)


# ==================================
# DISCLAIMER
# ==================================

with st.expander("Important information"):

    st.warning(
        """
        MindMate is an experimental AI wellness
        assistant.

        It cannot diagnose mental disorders,
        prescribe treatments or replace professional care.

        Your messages may be processed by external
        AI services.

        Avoid sharing identifying personal information.

        If you are in immediate danger, contact
        local emergency services.
        """
    )


# ==================================
# SIDEBAR
# ==================================

with st.sidebar:

    st.title("MindMate Settings")

    st.session_state.language = st.selectbox(

        "Choose your language",

        ["English", "Urdu"]

    )

    st.divider()

    if st.button(
        "Start New Conversation",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.session_state.processed_inputs = set()

        st.rerun()

    st.caption(
        "AI-generated wellness support."
    )


# ==================================
# DISPLAY CHAT HISTORY
# ==================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==================================
# INPUT OPTIONS
# ==================================

st.markdown("### 🎤 Talk to MindMate")

audio_file = st.audio_input(
    "Record your voice message"
)

user_text = st.chat_input(
    "Type your message here..."
)


# ==================================
# GET USER INPUT
# ==================================

user_message = None

input_id = None


if user_text:

    user_message = user_text

    input_id = hashlib.sha256(

        user_text.encode("utf-8")

    ).hexdigest()


elif audio_file is not None:

    audio_bytes = audio_file.getvalue()

    input_id = hashlib.sha256(
        audio_bytes
    ).hexdigest()

    if input_id not in st.session_state.processed_inputs:

        try:

            with st.spinner(
                "Converting your voice to text..."
            ):

                user_message = transcribe_audio(
                    audio_file
                )

            st.write(
                "**Your transcribed message:**",
                user_message
            )

        except Exception as error:

            st.error(
                f"Transcription error: {error}"
            )


# ==================================
# PROCESS MESSAGE
# ==================================

if (
    user_message
    and input_id
    and input_id not in st.session_state.processed_inputs
):

    st.session_state.processed_inputs.add(
        input_id
    )

    # Save user message

    st.session_state.messages.append({

        "role": "user",

        "content": user_message

    })

    with st.chat_message("user"):

        st.markdown(user_message)


    # Prepare previous conversation history

    history = st.session_state.messages[:-1]


    # Generate response

    try:

        with st.spinner(
            "MindMate is thinking..."
        ):

            result = run_mindmate_agent(

                user_message,

                history

            )

            answer = result["answer"]

            sources = result["sources"]

        # Save assistant message

        st.session_state.messages.append({

            "role": "assistant",

            "content": answer

        })


        # Display assistant response

        with st.chat_message("assistant"):

            st.markdown(answer)

            if sources:

                with st.expander(
                    "Information sources"
                ):

                    for source in sources:

                        st.write("📄", source)


        # Voice output

        try:

            with st.spinner(
                "Generating voice response..."
            ):

                audio_output = generate_audio(

                    answer,

                    st.session_state.language

                )

            st.audio(

                audio_output,

                format="audio/mp3"

            )

        except Exception:

            st.info(
                "Voice playback is currently unavailable."
            )


    except Exception as error:

        st.error(
            f"Something went wrong: {error}"
        )


# ==================================
# FOOTER
# ==================================

st.divider()

st.caption(
    "MindMate AI | Experimental Mental Wellness Companion"
)

st.caption(
    "Not a medical diagnostic or emergency service."
)
