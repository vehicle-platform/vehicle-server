"""HTTP routes of the user accounts (D-122): register, login, logout, me, vehicles, claim.

No `from __future__ import annotations` here: FastAPI resolves the route annotations, which
use the `Annotated` dependency aliases built inside `build_router`.
"""

import math
from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field, field_validator

from vehicle_server.accounts import (
    USERNAME_RE,
    AccountStore,
    InvalidClaimError,
    Session,
    UsernameTakenError,
    Vehicle,
)
from vehicle_server.auth import is_user, username_of
from vehicle_server.chat.ratelimit import SlidingWindowLimiter
from vehicle_server.config import Settings


class RegisterRequest(BaseModel):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=10, max_length=128)
    vehicle_id: str = Field(min_length=1, max_length=64)
    claim_code: str = Field(min_length=1, max_length=64)

    @field_validator("username")
    @classmethod
    def _username(cls, value: str) -> str:
        value = value.lower()
        if not USERNAME_RE.match(value):
            raise ValueError("username must be 3-32 characters of a-z 0-9 . _ -")
        return value


class LoginRequest(BaseModel):
    username: str = Field(max_length=64)
    password: str = Field(max_length=128)


class ClaimRequest(BaseModel):
    vehicle_id: str = Field(min_length=1, max_length=64)
    claim_code: str = Field(min_length=1, max_length=64)


class UserOut(BaseModel):
    username: str


class VehicleOut(BaseModel):
    vehicle_id: str
    name: str


class SessionOut(BaseModel):
    token: str
    expires_utc: str
    user: UserOut
    vehicles: list[VehicleOut]


class MeOut(BaseModel):
    user: UserOut
    vehicles: list[VehicleOut]


class VehiclesOut(BaseModel):
    vehicles: list[VehicleOut]


def _vehicles(vehicles: tuple[Vehicle, ...]) -> list[VehicleOut]:
    return [VehicleOut(vehicle_id=v.vehicle_id, name=v.name) for v in vehicles]


def _session_out(session: Session) -> SessionOut:
    return SessionOut(
        token=session.token,
        expires_utc=session.expires_utc,
        user=UserOut(username=session.username),
        vehicles=_vehicles(session.vehicles),
    )


def _too_many(retry_after: float) -> HTTPException:
    return HTTPException(
        status_code=429,
        detail="too many attempts",
        headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
    )


def build_router(require_token: Callable[..., str], settings: Settings) -> APIRouter:
    router = APIRouter(tags=["accounts"])
    rate = settings.auth_rate_per_min
    by_name = SlidingWindowLimiter(rate)
    by_address = SlidingWindowLimiter(rate * 4)
    by_vehicle = SlidingWindowLimiter(rate * 2)

    def store_of(request: Request) -> AccountStore:
        store: AccountStore = request.app.state.accounts
        return store

    StoreDep = Annotated[AccountStore, Depends(store_of)]

    def require_user(request: Request, caller: str = Depends(require_token)) -> str:
        if not is_user(caller):
            raise HTTPException(status_code=403, detail="a user token is required")
        return username_of(caller)

    UserDep = Annotated[str, Depends(require_user)]

    def throttle(request: Request, *keys: tuple[SlidingWindowLimiter, str]) -> None:
        address = request.client.host if request.client else "unknown"
        for limiter, key in ((by_address, address), *keys):
            wait = limiter.check(key)
            if wait is not None:
                raise _too_many(wait)

    _public_routes(router, throttle, StoreDep, by_vehicle, by_name)
    _user_routes(router, throttle, StoreDep, UserDep, by_vehicle, by_name)
    return router


def _public_routes(
    router: APIRouter, throttle: Any, StoreDep: Any, by_vehicle: Any, by_name: Any
) -> None:
    @router.post(
        "/auth/register",
        status_code=201,
        response_model=SessionOut,
        responses={
            403: {"description": "invalid vehicle or code"},
            409: {"description": "username taken"},
            429: {"description": "rate limited (Retry-After header)"},
        },
    )
    def register(body: RegisterRequest, request: Request, store: StoreDep) -> SessionOut:
        throttle(request, (by_vehicle, body.vehicle_id))
        try:
            session = store.register(body.username, body.password, body.vehicle_id, body.claim_code)
        except InvalidClaimError as exc:
            raise HTTPException(status_code=403, detail="invalid vehicle or code") from exc
        except UsernameTakenError as exc:
            raise HTTPException(status_code=409, detail="username taken") from exc
        return _session_out(session)

    @router.post(
        "/auth/login",
        response_model=SessionOut,
        responses={
            401: {"description": "invalid username or password"},
            429: {"description": "rate limited (Retry-After header)"},
        },
    )
    def login(body: LoginRequest, request: Request, store: StoreDep) -> SessionOut:
        username = body.username.lower()
        throttle(request, (by_name, username))
        session = store.login(username, body.password)
        if session is None:
            raise HTTPException(status_code=401, detail="invalid username or password")
        return _session_out(session)


def _user_routes(
    router: APIRouter, throttle: Any, StoreDep: Any, UserDep: Any, by_vehicle: Any, by_name: Any
) -> None:
    @router.post("/auth/logout", status_code=204, response_class=Response)
    def logout(request: Request, store: StoreDep, _user: UserDep) -> Response:
        store.revoke_token(request.headers.get("authorization", "").partition(" ")[2])
        return Response(status_code=204)

    @router.get("/auth/me", response_model=MeOut)
    def me(store: StoreDep, user: UserDep) -> MeOut:
        return MeOut(user=UserOut(username=user), vehicles=_vehicles(store.vehicles_of(user)))

    @router.get("/vehicles", response_model=VehiclesOut)
    def list_vehicles(store: StoreDep, user: UserDep) -> VehiclesOut:
        return VehiclesOut(vehicles=_vehicles(store.vehicles_of(user)))

    @router.post(
        "/vehicles/claim",
        response_model=VehiclesOut,
        responses={
            403: {"description": "invalid vehicle or code"},
            429: {"description": "rate limited (Retry-After header)"},
        },
    )
    def claim(body: ClaimRequest, request: Request, store: StoreDep, user: UserDep) -> JSONResponse:
        throttle(request, (by_vehicle, body.vehicle_id), (by_name, "claim:" + user))
        try:
            vehicles = store.claim(user, body.vehicle_id, body.claim_code)
        except InvalidClaimError as exc:
            raise HTTPException(status_code=403, detail="invalid vehicle or code") from exc
        return JSONResponse(VehiclesOut(vehicles=_vehicles(vehicles)).model_dump())
