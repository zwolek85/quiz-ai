import os
from langchain.chat_models import init_chat_model
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import SystemMessage
from langchain_core.runnables import RunnableWithMessageHistory
from pydantic import BaseModel, Field
from typing import List


class Question(BaseModel):
    question: str
    a: str
    b: str
    c: str
    d: str
    correct_answer: str = Field(..., pattern="^[abcd]$", description="Poprawna odpowiedź: a/b/c/d")


class QuizQuestions(BaseModel):
    questions: List[Question] = Field(..., min_length=1, description="Lista pytań quizowych")


store = {}

system_message = """
            Generujesz ilość pytań podanych przez user-a w języku polskim które będą zawierać cztery możliwe odpowiedzi, z których poprawna jest tylko jedna.
"""


def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
        store[session_id].add_message(SystemMessage(system_message))
    return store[session_id]


model = init_chat_model("gpt-4.1-nano", model_provider="openai")
model_struct = model.with_structured_output(QuizQuestions, method="json_schema")
model_with_history = RunnableWithMessageHistory(model_struct, get_session_history)

config = {"configurable": {"session_id": "quiz-chatbot"}}

wrong_answer: List[Question] = []

while True:
    question_number = int(input("Podaj ilość pytań: "))
    topic = input("Temat: ")
    user_message = f"Wygeneruj {question_number} pytania dla tematu {topic}."

    response = model_with_history.invoke(user_message, config)
    for question in response.questions:
        print("Pytanie: " + question.question)
        print("a: " + question.a)
        print("b: " + question.b)
        print("c: " + question.c)
        print("d: " + question.d)
        answer = input("Odpowiedz: ")
        print("Odpowiedzi: " + answer)

        if answer != question.correct_answer:
            wrong_answer.append(question)

    for wrong in wrong_answer:
        print(wrong.question)
        print("Poprawna odpowiedz to " + wrong.correct_answer)
