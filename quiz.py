from typing import List

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


class Question(BaseModel):
    question: str
    a: str
    b: str
    c: str
    d: str
    correct_answer: str = Field(..., pattern="^[abcd]$", description="Poprawna odpowiedź: a/b/c/d")


class QuizQuestions(BaseModel):
    questions: List[Question] = Field(..., min_length=1, description="Lista pytań quizowych")


llm = ChatOpenAI(model="gpt-4.1-nano", temperature=0.7)
structured_llm = llm.with_structured_output(QuizQuestions)

messages = [
    ("system", "Jesteś ekspertem quizowym. Generuj pytania z 4 opcjami, 1 poprawna (a/b/c/d)."),
    ("user", "Wygeneruj 2 pytania z historii Polski.")
]

quiz = structured_llm.invoke(messages)
print(quiz.model_dump_json(indent=2))
for q in quiz.questions:
    print(f"Pytanie: {q.question}")
    print(f"Poprawna: {q.correct_answer}\n")