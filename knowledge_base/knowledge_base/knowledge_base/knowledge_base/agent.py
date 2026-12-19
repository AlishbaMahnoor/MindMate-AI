
from safety import detect_crisis, crisis_response

from ai_engine import generate_response


def run_mindmate_agent(
    user_message,
    conversation_history=None
):

    # TOOL 1: SAFETY CHECK

    if detect_crisis(user_message):

        return {
            "answer": crisis_response(),
            "sources": [],
            "action": "safety_escalation"
        }


    # TOOL 2: KNOWLEDGE RETRIEVAL
    # TOOL 3: LLM RESPONSE GENERATION

    result = generate_response(
        user_message,
        conversation_history
    )

    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "action": "knowledge_retrieval"
    }
