# utils/response.py - Eva's response generation
"""
Eva's Response Generation Module
- Simple personality-based responses
- Ready for LLM integration
"""

def generate_eva_response(user_message: str) -> str:
    """
    Generate Eva's response to user input.
    Currently implements helpful responses with personality.
    Ready to be replaced with actual LLM integration.
    """
    user_msg = user_message.lower().strip()
    
    # Helpful personality-based responses
    if any(greeting in user_msg for greeting in ["hello", "hi", "hey", "greetings"]):
        return "Hello there! 👋 I'm Eva, your local AI assistant. How can I help you today?"
    
    elif "how are you" in user_msg or "how do you do" in user_msg:
        return "I'm doing great! 😊 Ready to assist you with anything. What's on your mind?"
    
    elif any(thanks in user_msg for thanks in ["thank", "thanks", "appreciate", "grateful"]):
        return "You're very welcome! 🤗 I'm happy to help. What else can I assist you with?"
    
    elif any(bye in user_msg for bye in ["bye", "goodbye", "see you", "farewell"]):
        return "Goodbye! 👋 Have a wonderful day. I'll be here when you need me."
    
    elif any(help_word in user_msg for help_word in ["help", "assist", "support", "guide"]):
        return "I'm here to help! 💡 You can ask me anything, use voice input with the microphone button, or type your questions. How can I assist you?"
    
    elif "your name" in user_msg or "who are you" in user_msg:
        return "I'm Eva, your local AI companion! 🤖 I run entirely on your computer for privacy and can help with voice or text conversations."
    
    elif "voice" in user_msg or "microphone" in user_msg or "speech" in user_msg:
        return "For voice input: Click the 🎤 microphone button, speak clearly when prompted, and I'll transcribe your speech. Make sure your microphone is working and speak loudly enough!"
    
    elif len(user_message.split()) <= 2:
        # Short messages - ask for clarification
        return f"I heard: '{user_message}'. Could you tell me more about that? I'm here to help! 😊"
    
    else:
        # For longer messages, provide helpful response
        import random
        helpful_responses = [
            f"Thank you for sharing: '{user_message}'. That's interesting! How can I assist you with this?",
            f"I understand you're asking about: '{user_message}'. I'm here to help - what would you like me to do?",
            f"Noted: '{user_message}'. I'm your local AI assistant. What's the next step?",
            f"Got it: '{user_message}'. I'm processing this locally on your computer. How else can I help?",
            f"Interesting point: '{user_message}'. I'm designed to assist you - what would be helpful right now?"
        ]
        return random.choice(helpful_responses)