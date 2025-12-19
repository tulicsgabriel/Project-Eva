"""Streamlit interface for Eva's local voice and LLM companion."""

from __future__ import annotations

import os
from datetime import datetime
from typing import Dict, List, Optional

import streamlit as st

from eva import config as eva_config
from eva.llm import generate_reply, load_system_prompt
from eva.memory import build_or_update_index, search_memories
from eva.facts import promote_user_turn_to_facts, search_facts
from eva.tts import speak as tts_speak
from listener import listener

MAX_TURNS = eva_config.MAX_TURNS
TURN_HISTORY_LIMIT = MAX_TURNS * 2
TOP_K_MEMORIES = eva_config.TOP_K_MEMORIES
MEMORY_CHAR_LIMIT = eva_config.MEMORY_CHAR_LIMIT
TOTAL_MEMORY_CHAR_LIMIT = eva_config.TOTAL_MEMORY_CHAR_LIMIT


def trim_text(text: str, max_chars: int = MEMORY_CHAR_LIMIT) -> str:
    """Normalize whitespace and trim long snippets with ellipsis."""
    normalized = " ".join((text or "").split())
    if len(normalized) <= max_chars:
        return normalized
    trimmed = normalized[:max_chars]
    if " " in trimmed:
        trimmed = trimmed.rsplit(" ", 1)[0]
    return trimmed + "…"


try:  # pragma: no cover - fallback personality if LLM fails
    from utils.response import generate_eva_response
except Exception:  # pragma: no cover
    def generate_eva_response(user_message: str) -> str:  # type: ignore
        return f"Eva: I heard '{user_message}'."


def _init_session_state() -> None:
    if "messages" not in st.session_state:
        try:
            initial_messages = listener.load_today_conversation()
            print(f"[INIT] Loaded {len(initial_messages)} messages from file")
            for msg in initial_messages:
                print(f"[INIT] Message: speaker={msg.get('speaker')}, text={msg.get('text', '')[:50]}")
        except Exception as err:
            print(f"[INIT] Error loading messages: {err}")
            initial_messages = []
        st.session_state.messages = initial_messages
    # Backwards compatibility for older code paths
    st.session_state.conversation = st.session_state.messages

    if "is_recording" not in st.session_state:
        st.session_state.is_recording = False
    if "voice_feedback" not in st.session_state:
        st.session_state.voice_feedback = None
    if "chat_text" not in st.session_state:
        st.session_state.chat_text = ""
    if "pending_user_text" not in st.session_state:
        st.session_state.pending_user_text = None
    if "text_warning" not in st.session_state:
        st.session_state.text_warning = False
    if "system_prompt" not in st.session_state:
        st.session_state.system_prompt = load_system_prompt()
    if "memory_query" not in st.session_state:
        st.session_state.memory_query = ""
    if "memory_results" not in st.session_state:
        st.session_state.memory_results: List[Dict[str, str]] = []
    if "last_eva_reply" not in st.session_state:
        st.session_state.last_eva_reply: Optional[str] = None
    if "memory_index_ready" not in st.session_state:
        st.session_state.memory_index_ready = False


def _ensure_memory_index() -> None:
    if st.session_state.memory_index_ready:
        return
    try:
        build_or_update_index()
    except Exception as err:
        st.warning(f"Eva couldn't organize her memories ({err}).")
    finally:
        st.session_state.memory_index_ready = True


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
            .eva-input-row .stTextArea>div>div>textarea {
                border-radius: 22px;
                padding: 0.85rem 1rem;
                border: 1px solid #d5d5d5;
                background-color: #fdfdfd;
                font-size: 1rem;
                max-height: 150px;
                resize: vertical;
            }
            .eva-input-row .stTextInput>div>div>input {
                border-radius: 22px;
                padding: 0.85rem 1rem;
                border: 1px solid #d5d5d5;
                background-color: #fdfdfd;
                font-size: 1rem;
            }
            .eva-input-row .stButton>button {
                border-radius: 50%;
                height: 3rem;
                width: 3rem;
                padding: 0;
                font-size: 1.2rem;
            }
            .eva-input-row .stButton>button[data-baseweb="button"]:disabled {
                opacity: 0.4;
            }
            /* Enlarge stop button when recording */
            .eva-input-row .stButton>button:has([data-testid="baseButton-secondary"]) {
                height: 4rem;
                width: 4rem;
                font-size: 1.8rem;
            }
        </style>
        <script>
        // Handle Enter key in text area/input for chat
        document.addEventListener("DOMContentLoaded", function() {
            function setupEnterKey() {
                const textareas = document.querySelectorAll('.eva-input-row textarea');
                const inputs = document.querySelectorAll('.eva-input-row input[type="text"]');
                const buttons = document.querySelectorAll('.eva-input-row button');
                
                // Find the primary button (send button)
                let sendButton = null;
                for (let btn of buttons) {
                    if (btn.textContent.includes('➡️')) {
                        sendButton = btn;
                        break;
                    }
                }
                if (!sendButton && buttons.length > 0) sendButton = buttons[0];
                
                // Handle textareas: Ctrl+Enter or Cmd+Enter to submit
                textareas.forEach(textarea => {
                    textarea.addEventListener('keydown', function(e) {
                        if (e.key === 'Enter' && (e.ctrlKey || e.metaKey) && sendButton) {
                            console.log('[EVA] Ctrl+Enter in textarea');
                            e.preventDefault();
                            sendButton.click();
                        }
                    });
                });
                
                // Handle inputs: Enter to submit
                inputs.forEach(input => {
                    input.addEventListener('keydown', function(e) {
                        if (e.key === 'Enter' && !e.shiftKey && sendButton) {
                            console.log('[EVA] Enter in input');
                            e.preventDefault();
                            sendButton.click();
                        }
                    });
                });
                
                console.log('[EVA] Listeners on', textareas.length + inputs.length, 'fields');
            }
            
            setupEnterKey();
            const observer = new MutationObserver(setupEnterKey);
            observer.observe(document.body, { childList: true, subtree: true });
        });
        </script>
        """,
        unsafe_allow_html=True,
    )


def _render_chat_history() -> None:
    messages: List[Dict[str, str]] = st.session_state.messages
    if not messages:
        with st.chat_message("assistant"):
            st.markdown(
                "Hi, I'm **Eva**. Share a thought, a feeling, or let me listen. "
                "I'm here with you."
            )
        return

    for entry in messages:
        speaker = entry.get("speaker", "user")
        role = "assistant" if speaker == "eva" else "user"
        name = "Eva" if role == "assistant" else "You"
        timestamp = entry.get("timestamp")
        pretty_time = None
        if timestamp:
            try:
                pretty_time = datetime.fromisoformat(timestamp).strftime("%H:%M:%S")
            except ValueError:
                pretty_time = timestamp

        with st.chat_message(role):
            if pretty_time:
                st.caption(f"{name} @ {pretty_time}")
            st.markdown(entry.get("text", ""))
            # Debug: Print what we're rendering
            print(f"[RENDER] Speaker: {speaker}, Role: {role}, Name: {name}")


def _messages_to_llm_format() -> List[Dict[str, str]]:
    llm_messages: List[Dict[str, str]] = [
        {"role": "system", "content": st.session_state.system_prompt}
    ]
    conversation = [
        entry
        for entry in st.session_state.messages
        if entry.get("speaker") in {"user", "eva"}
    ]
    limited_history = conversation[-TURN_HISTORY_LIMIT:]
    for entry in limited_history:
        role = "assistant" if entry.get("speaker") == "eva" else "user"
        llm_messages.append({"role": role, "content": entry.get("text", "")})
    return llm_messages


def _prepare_memory_snippets(results: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Sort, trim, and bound retrieved memories for prompt injection."""
    sorted_results = sorted(
        results or [], key=lambda item: item.get("score", 0.0), reverse=True
    )
    prepared: List[Dict[str, str]] = []
    total_chars = 0

    for entry in sorted_results:
        if len(prepared) >= TOP_K_MEMORIES:
            break

        raw_text = entry.get("text", "")
        snippet = trim_text(raw_text, MEMORY_CHAR_LIMIT)
        if not snippet:
            continue

        if total_chars + len(snippet) > TOTAL_MEMORY_CHAR_LIMIT:
            break

        prepared.append(
            {
                "speaker": entry.get("speaker", "user"),
                "timestamp": entry.get("timestamp"),
                "text": snippet,
                "score": entry.get("score", 0.0),
            }
        )
        total_chars += len(snippet)

    return prepared


def _run_llm_reply(latest_text: str, base_messages: Optional[List[Dict[str, str]]] = None) -> str:
    try:
        retrieved = search_memories(latest_text)
    except Exception as err:
        st.warning(f"Eva couldn't reach her memories just now ({err}).")
        retrieved = []
    st.session_state.memory_results = retrieved
    memory_payload = _prepare_memory_snippets(retrieved)
    try:
        fact_results = search_facts(latest_text)
    except Exception as err:
        print(f"Fact search error: {err}")
        fact_results = []

    if base_messages is None:
        base_messages = _messages_to_llm_format()

    try:
        reply = generate_reply(base_messages, memories=memory_payload, facts=fact_results)
    except Exception as err:
        st.warning(f"Eva lost her usual words for a moment ({err}). She'll answer simply.")
        reply = generate_eva_response(latest_text)
    st.session_state.last_eva_reply = reply
    return reply


def _respond_to_user_input(text: str, log_text: bool = True, rebuild_index: bool = True) -> None:
    cleaned = text.strip()
    if not cleaned:
        return

    user_entry = {
        "timestamp": datetime.now().isoformat(),
        "speaker": "user",
        "text": cleaned,
    }
    st.session_state.messages.append(user_entry)

    if log_text:
        try:
            listener._log_transcript(cleaned, timestamp=user_entry["timestamp"])
        except Exception as err:
            print(f"Log error: {err}")

    if rebuild_index:
        try:
            build_or_update_index()
        except Exception as err:
            st.warning(f"Eva couldn't store this memory ({err}).")

    with st.spinner("Eva is reflecting with you..."):
        reply_text = _run_llm_reply(cleaned)
    eva_entry = {
        "timestamp": datetime.now().isoformat(),
        "speaker": "eva",
        "text": reply_text,
    }
    st.session_state.messages.append(eva_entry)
    
    # Log Eva's response too!
    if log_text:
        try:
            listener._log_transcript(reply_text, speaker="eva", timestamp=eva_entry["timestamp"])
        except Exception as err:
            print(f"Eva response log error: {err}")

    try:
        promote_user_turn_to_facts(cleaned, user_entry["timestamp"], user_entry["timestamp"])
    except Exception as err:
        print(f"Fact promotion error: {err}")


def _respond_to_memory_query(query: str, results: List[Dict[str, str]]) -> None:
    trimmed = query.strip()
    if not trimmed:
        return

    llm_messages = [
        {"role": "system", "content": st.session_state.system_prompt},
        {"role": "user", "content": trimmed},
    ]
    memory_payload = _prepare_memory_snippets(results)
    try:
        fact_results = search_facts(trimmed)
    except Exception as err:
        print(f"Fact search error: {err}")
        fact_results = []

    try:
        reply = generate_reply(llm_messages, memories=memory_payload, facts=fact_results)
    except Exception as err:
        st.warning(f"Eva stumbled for a moment ({err}). She'll still respond.")
        reply = generate_eva_response(trimmed)

    st.session_state.messages.append(
        {
            "timestamp": datetime.now().isoformat(),
            "speaker": "user",
            "text": trimmed,
        }
    )
    st.session_state.messages.append(
        {
            "timestamp": datetime.now().isoformat(),
            "speaker": "eva",
            "text": reply,
        }
    )
    st.session_state.last_eva_reply = reply


def _handle_voice_toggle() -> None:
    recording = st.session_state.is_recording
    if not recording:
        try:
            listener.start_recording()
            st.session_state.is_recording = True
            st.session_state.voice_feedback = ("info", "Eva is listening... tap stop when she's ready.")
            st.rerun()
        except Exception as err:
            st.session_state.voice_feedback = ("error", f"Eva couldn't access the microphone ({err}).")
    else:
        with st.spinner("Eva is transcribing what she heard..."):
            transcript = listener.stop_recording_and_transcribe()
        st.session_state.is_recording = False
        if transcript:
            st.session_state.voice_feedback = ("success", f"Eva heard: {transcript}")
            _respond_to_user_input(transcript, log_text=False, rebuild_index=True)
        else:
            st.session_state.voice_feedback = ("warning", "Eva didn't hear anything clear. Try again?")
        st.rerun()


def _on_send_button_click() -> None:
    """Callback when send button is clicked - runs BEFORE widget re-creation."""
    text_value = st.session_state.get("chat_text", "").strip()
    if text_value:
        st.session_state.pending_user_text = text_value
        st.session_state.chat_text = ""  # Clear BEFORE widget re-creation
        st.session_state.text_warning = False
    else:
        st.session_state.text_warning = True
        st.session_state.pending_user_text = None


def _chat_input_area() -> None:
    st.markdown("### Share with Eva")
    st.markdown('<div class="eva-input-row">', unsafe_allow_html=True)
    col_text, col_send, col_mic = st.columns([10, 1.1, 1.1], gap="small")
    with col_text:
        st.text_area(
            "Message Eva",
            key="chat_text",
            placeholder="Tell Eva what's on your mind...",
            label_visibility="collapsed",
            height=60,
        )
    with col_send:
        st.button(
            "➡️",
            key="send_text_button",
            use_container_width=True,
            type="primary",
            help="Let Eva read your words",
            on_click=_on_send_button_click,
        )
    with col_mic:
        mic_label = "🎙️" if not st.session_state.is_recording else "⏹"
        mic_clicked = st.button(
            mic_label,
            key="mic_toggle_button",
            use_container_width=True,
            type="secondary",
            help="Let Eva listen",
        )
    st.markdown("</div>", unsafe_allow_html=True)

    if mic_clicked:
        _handle_voice_toggle()

    # Process pending text submission
    pending_text = st.session_state.get("pending_user_text")
    if pending_text:
        st.session_state.pending_user_text = None
        st.session_state.voice_feedback = None
        _respond_to_user_input(pending_text, log_text=True, rebuild_index=True)
        st.rerun()
    elif st.session_state.get("text_warning"):
        st.warning("Share something with Eva or let her listen in.")
        st.session_state.text_warning = False

    feedback = st.session_state.get("voice_feedback")
    if feedback:
        level, message = feedback
        display = getattr(st, level, st.info)
        display(message)


def _tts_controls() -> None:
    last_reply = st.session_state.get("last_eva_reply")
    if st.button("🔊 Hear Eva's voice", disabled=not last_reply):
        if last_reply:
            try:
                audio_bytes = tts_speak(last_reply)
                st.audio(audio_bytes, format="audio/wav")
            except Exception as err:
                st.error(f"TTS error: {err}")


def _sidebar_controls() -> None:
    with st.sidebar:
        st.title("With Eva")
        st.markdown(
            "**Invite Eva into your moment**\n"
            "- Tap 🎙️ when you want her to listen.\n"
            "- Tap again when you've finished speaking.\n"
            "- Or simply type and let her reply."
        )

        model_size = st.selectbox(
            "Eva's Whisper setting",
            ["tiny", "base", "small"],
            index=["tiny", "base", "small"].index(listener.model_size)
            if listener.model_size in {"tiny", "base", "small"}
            else 0,
            help="Choose how carefully Eva listens (tiny = quickest, small = most attentive).",
            disabled=st.session_state.is_recording,
        )
        if model_size != listener.model_size:
            listener.set_model(model_size)
            st.success(f"Eva tuned her ears to the {model_size} setting.")

        if st.button("🗑️ Clear Today's Log", disabled=st.session_state.is_recording):
            log_file = listener._get_today_log_file()
            if os.path.exists(log_file):
                os.unlink(log_file)
            st.session_state.messages = []
            st.session_state.conversation = st.session_state.messages
            st.session_state.last_eva_reply = None
            st.success("Eva let go of today's conversation.")

        log_file = listener._get_today_log_file()
        if os.path.exists(log_file):
            size = os.path.getsize(log_file)
            st.caption(f"Today's keepsake: {os.path.basename(log_file)} ({size} bytes)")
            with open(log_file, "rb") as handle:
                st.download_button(
                    "Download what Eva heard",
                    data=handle.read(),
                    file_name=os.path.basename(log_file),
                    mime="application/json",
                    disabled=st.session_state.is_recording,
                )
        else:
            st.caption("Eva hasn't saved anything yet today.")

        st.subheader("Eva remembers")
        query = st.text_input(
            "Ask gently...",
            key="memory_query",
            placeholder="Maybe: What did I share about travel?",
        )
        if st.button("Invite memories", key="memory_search_button"):
            if not query.strip():
                st.warning("Whisper a question for Eva to recall.")
            else:
                results = search_memories(query.strip())
                st.session_state.memory_results = results
                _respond_to_memory_query(query, results)

        results = st.session_state.get("memory_results") or []
        if results:
            st.markdown("**Moments Eva just remembered:**")
            for item in results:
                timestamp = item.get("timestamp", "?")
                speaker = item.get("speaker", "user")
                text = item.get("text", "")
                score = item.get("score", 0.0)
                st.caption(f"{timestamp} · {speaker} · relevance {score:.2f}")
                st.write(text)
                st.markdown("---")


def main() -> None:
    st.set_page_config(page_title="Eva - Local LLM Companion", page_icon="🎤", layout="wide")
    _init_session_state()
    _ensure_memory_index()
    _inject_styles()

    st.title("Eva is here with you")
    st.caption("Everything stays on this device. She listens, remembers, and replies only for you.")

    _render_chat_history()
    _chat_input_area()
    _tts_controls()

    st.markdown("---")
    st.markdown(
        "**Eva** never leaves your computer. She keeps gentle notes so she can remember what matters to you."
    )

    _sidebar_controls()


if __name__ == "__main__":
    main()
