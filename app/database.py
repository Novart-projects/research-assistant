import os

from sqlalchemy import JSON, URL, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def database_url():
    if url := os.getenv("DATABASE_URL"):
        return url
    return URL.create("postgresql+psycopg", username="assistant",
                      password=os.environ["POSTGRES_PASSWORD"],
                      host=os.getenv("POSTGRES_HOST", "db"), database="assistant")


class Base(DeclarativeBase):
    pass


class Search(Base):
    __tablename__ = "search_history"

    id: Mapped[int] = mapped_column(primary_key=True)
    owner: Mapped[str] = mapped_column(String(128), index=True)
    question: Mapped[str] = mapped_column(Text)
    model: Mapped[str] = mapped_column(String(128))
    hits: Mapped[list[dict]] = mapped_column(JSON)
