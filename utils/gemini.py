import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

genai.configure(
    api_key=os.getenv("GOOGLE_API_KEY")
)

model = genai.GenerativeModel("gemini-2.5-flash")


def generate_answer(question, context):

    prompt = f"""
You are an AI assistant.

Answer ONLY using the context below.

If the answer is not present,
say:

"I couldn't find that information in the uploaded document."

Context:

{context}

Question:

{question}
"""

    response = model.generate_content(prompt)

    return response.text