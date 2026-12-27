def speak(text):
    if not text:
        return
    try:
        import pyttsx3
        pyttsx3.speak(text)
    except Exception as error:
        print(f"Text-to-speech unavailable: {error}")