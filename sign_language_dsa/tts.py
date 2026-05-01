import os

def speak(text):
    print("Speaking:", text)
    os.system(f'say "{text}"')  # works on Mac