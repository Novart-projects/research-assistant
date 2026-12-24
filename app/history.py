from sqlalchemy import select

from app.database import Search
from app.search import MODEL


def save_search(session, owner, question, hits):
    entry = Search(owner=owner, question=question, model=MODEL, hits=hits)
    session.add(entry)
    session.commit()
    return entry


def list_searches(session, owner, q, limit, offset):
    query = select(Search).where(Search.owner == owner)
    if q:
        query = query.where(Search.question.icontains(q, autoescape=True))
    return session.scalars(query.order_by(Search.id).offset(offset).limit(limit)).all()


def get_search(session, search_id, *, for_update=False):
    return session.get(Search, search_id, with_for_update=for_update)


def delete_search(session, record):
    session.delete(record)
    session.commit()
