from pydantic import BaseModel, ConfigDict, Field, SecretStr


class Info(BaseModel):
    name: str
    description: str
    model: str
    passages: int


class Login(BaseModel):
    username: str
    password: SecretStr


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)


class PassageHit(BaseModel):
    passage_id: str
    arxiv_id: str
    title: str
    text: str
    url: str
    score: float


class SearchResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    question: str
    model: str
    hits: list[PassageHit]
