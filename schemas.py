from pydantic import BaseModel

class StudentInput(BaseModel):
    attendance: str
    attitude: str
    homework: str
    exam: str
    extra: str