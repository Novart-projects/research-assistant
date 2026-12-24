from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.auth import Settings
from app.database import database_url
from app.routes import router
from app.search import PaperSearch


def create_app(load_search=PaperSearch.load):
    @asynccontextmanager
    async def lifespan(app):
        app.state.settings = Settings()
        app.state.search = load_search()
        engine = create_engine(database_url(), pool_pre_ping=True)
        app.state.sessions = sessionmaker(engine, expire_on_commit=False)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="Research Assistant", lifespan=lifespan)
    app.include_router(router)
    return app


app = create_app()
