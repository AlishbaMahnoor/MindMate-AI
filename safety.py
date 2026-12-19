
CRISIS_KEYWORDS = [
    "kill myself",
    "want to die",
    "end my life",
    "suicide",
    "hurt myself",
    "self harm",
    "self-harm",
    "take my own life",
    "mar jana chahta",
    "mar jana chahti",
    "khudkushi",
    "apni jaan lena"
]


def detect_crisis(message):

    message = message.lower()

    return any(
        keyword in message
        for keyword in CRISIS_KEYWORDS
    )


def crisis_response():

    return """
I'm really sorry that you are going through
such a difficult experience.

Your safety matters.

If you may hurt yourself or are in immediate danger:

1. Contact local emergency services.
2. Go to the nearest emergency department.
3. If possible, stay with someone you trust.
4. Move away from things you could use to hurt yourself.
5. Tell a trusted person that you need immediate help.

If you are in Pakistan, Rescue 1122 may be
available for emergency assistance.

You deserve support. Please reach out to
a qualified professional or emergency service.

I am an AI assistant, not an emergency service.
"""
