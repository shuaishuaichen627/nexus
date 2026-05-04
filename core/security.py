"""JWT issuance, verification, and FastAPI Depends helpers."""

from datetime import datetime, timedelta, timezone
from typing import Annotated, Any

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt.exceptions import InvalidTokenError

from core.config import Settings, get_settings

_bearer = HTTPBearer(auto_error=False)


def create_access_token(
    settings: Settings,
    *,
    subject: str,
    extra_claims: dict[str, Any] | None = None,
    expires_delta: timedelta | None = None,
) -> str:
    """Issue a JWT access token (HS256)."""
    now = datetime.now(timezone.utc)
    if expires_delta is None:
        expires_delta = timedelta(
            minutes=settings.jwt_access_token_expire_minutes
        )
    payload: dict[str, Any] = {
        "sub": subject,
        "iat": int(now.timestamp()),
        "exp": int((now + expires_delta).timestamp()),
        "type": "access",
    }
    if extra_claims:
        payload.update(extra_claims)
    secret = settings.jwt_secret_key.get_secret_value()
    return jwt.encode(
        payload,
        secret,
        algorithm=settings.jwt_algorithm,
    )


def decode_access_token(token: str, settings: Settings) -> dict[str, Any]:
    """Decode and validate JWT; raises jwt.InvalidTokenError on failure."""
    secret = settings.jwt_secret_key.get_secret_value()
    return jwt.decode(
        token,
        secret,
        algorithms=[settings.jwt_algorithm],
        options={"require": ["exp", "iat", "sub"]},
    )


async def get_optional_bearer_credentials(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(_bearer),
    ],
) -> HTTPAuthorizationCredentials | None:
    """Raw Bearer credentials (optional)."""
    return credentials


async def get_jwt_payload(
    credentials: Annotated[
        HTTPAuthorizationCredentials | None,
        Depends(_bearer),
    ],
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict[str, Any]:
    """Require a valid Bearer JWT; return decoded claims."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )
    try:
        return decode_access_token(credentials.credentials, settings)
    except InvalidTokenError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from None


async def get_current_subject(
    claims: Annotated[dict[str, Any], Depends(get_jwt_payload)],
) -> str:
    """Require valid JWT and return the `sub` claim."""
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token subject",
        )
    return sub


JwtPayloadDep = Annotated[dict[str, Any], Depends(get_jwt_payload)]
CurrentSubjectDep = Annotated[str, Depends(get_current_subject)]
