import hmac
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings

from app.schemas import Login


class Settings(BaseSettings):
    api_user: str = Field(min_length=1, max_length=128)
    api_password: SecretStr = Field(min_length=12)
    jwt_secret: SecretStr = Field(min_length=32)


def get_settings(request: Request):
    return request.app.state.settings


def unauthorized():
    return HTTPException(401, "Invalid credentials", headers={"WWW-Authenticate": "Bearer"})


def issue_token(login: Login, settings: Settings):
    user_ok = hmac.compare_digest(login.username.encode(), settings.api_user.encode())
    password_ok = hmac.compare_digest(login.password.get_secret_value().encode(),
                                      settings.api_password.get_secret_value().encode())
    if not (user_ok and password_ok):
        raise unauthorized()
    claims = {"sub": settings.api_user, "exp": datetime.now(timezone.utc) + timedelta(hours=1)}
    return jwt.encode(claims, settings.jwt_secret.get_secret_value(), algorithm="HS256")


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(HTTPBearer(auto_error=False)),
                 settings: Settings = Depends(get_settings)) -> str:
    if credentials is None:
        raise unauthorized()
    try:
        claims = jwt.decode(credentials.credentials, settings.jwt_secret.get_secret_value(),
                            algorithms=["HS256"], options={"require": ["sub", "exp"]})
    except jwt.InvalidTokenError:
        raise unauthorized() from None
    if claims["sub"] != settings.api_user:
        raise unauthorized()
    return claims["sub"]
