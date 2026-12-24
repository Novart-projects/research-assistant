from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy.orm import Session

from app import history
from app.auth import Settings, current_user, get_settings, issue_token
from app.schemas import Info, Login, SearchRequest, SearchResult, Token
from app.search import MODEL, PaperSearch

router = APIRouter()


def get_session(request: Request):
    with request.app.state.sessions() as session:
        yield session


def get_search(request: Request):
    return request.app.state.search


@router.get("/info", response_model=Info)
def info(search: PaperSearch = Depends(get_search)):
    return Info(name="Research Assistant", description="Поиск фрагментов аннотаций arXiv по вопросу",
                model=MODEL, passages=len(search.passages))


@router.post("/auth/token", response_model=Token)
def login(body: Login, settings: Settings = Depends(get_settings)):
    return Token(access_token=issue_token(body, settings))


@router.post("/forward", response_model=SearchResult)
def forward(body: SearchRequest, owner: str = Depends(current_user),
            search: PaperSearch = Depends(get_search), session: Session = Depends(get_session)):
    hits = search.search(body.question, body.top_k)
    return history.save_search(session, owner, body.question, hits)


@router.get("/history", response_model=list[SearchResult])
def get_history(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
                q: str | None = Query(None, max_length=1000), owner: str = Depends(current_user),
                session: Session = Depends(get_session)):
    return history.list_searches(session, owner, q, limit, offset)


def check_owner(record, owner):
    if record is None:
        raise HTTPException(404, "Search not found")
    if record.owner != owner:
        raise HTTPException(403, "Access denied")
    return record


@router.get("/history/{search_id}", response_model=SearchResult)
def get_record(search_id: int, owner: str = Depends(current_user), session: Session = Depends(get_session)):
    return check_owner(history.get_search(session, search_id), owner)


@router.delete("/history/{search_id}", status_code=204)
def delete_record(search_id: int, owner: str = Depends(current_user), session: Session = Depends(get_session)):
    record = check_owner(history.get_search(session, search_id, for_update=True), owner)
    history.delete_search(session, record)
