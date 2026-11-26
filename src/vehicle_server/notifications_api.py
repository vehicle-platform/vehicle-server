"""HTTP routes of the rider notifications (D-123): list, mark one read, mark all read.

Scope follows the caller: the operator and `reader` devices see everything, a user the devices
bound to its vehicles (D-122), a device token its own vehicle's devices (or only itself when it
is not bound). Read state is kept per caller.

No `from __future__ import annotations`: FastAPI resolves the route annotations at definition.
"""

from collections.abc import Callable
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel

from vehicle_server import i18n, notifications
from vehicle_server.accounts import AccountStore
from vehicle_server.auth import can_read_all, is_user
from vehicle_server.config import Settings
from vehicle_server.errors import AUTHED, error_responses


class NotificationOut(BaseModel):
    id: int
    vehicle_id: str | None
    kind: Literal["ride_summary", "fault", "data_quality", "outlook", "anomaly"]
    severity: Literal["info", "warning", "critical"]
    title: str
    body: str
    session_id: str | None
    fault_id: str | None
    rule_id: str | None
    created_utc: str
    read: bool


class NotificationsOut(BaseModel):
    notifications: list[NotificationOut]
    latest_id: int


def scope_devices(
    caller: str, settings: Settings, accounts: AccountStore, user_devices: frozenset[str]
) -> frozenset[str] | None:
    """Device ids whose notifications the caller may see; None = all of them."""
    if can_read_all(caller, settings.reader_ids):
        return None
    if is_user(caller):
        return user_devices
    vehicle = accounts.vehicle_of_device(caller)
    return accounts.devices_of_vehicle(vehicle) if vehicle else frozenset({caller})


def build_router(require_token: Callable[..., str], settings: Settings) -> APIRouter:
    router = APIRouter(tags=["notifications"])

    def scope_of(request: Request, caller: str = Depends(require_token)) -> tuple[str, Any]:
        accounts: AccountStore = request.app.state.accounts
        return caller, scope_devices(caller, settings, accounts, request.state.user_devices)

    ScopeDep = Annotated[tuple[str, Any], Depends(scope_of)]

    @router.get(
        "/notifications",
        response_model=NotificationsOut,
        responses=error_responses(*AUTHED, 422),
    )
    def list_notifications(
        request: Request,
        scope: ScopeDep,
        since_id: Annotated[int, Query(ge=0, le=2**62)] = 0,
        limit: Annotated[int, Query(ge=1, le=notifications.MAX_LIMIT)] = 50,
        locale: Annotated[i18n.Locale, Query()] = i18n.DEFAULT_LOCALE,
    ) -> dict[str, Any]:
        caller, devices = scope
        accounts: AccountStore = request.app.state.accounts
        return notifications.list_notifications(
            settings.notifications_db_path,
            caller,
            devices,
            accounts.device_vehicle_map(),
            since_id,
            limit,
            locale=locale,
        )

    @router.post(
        "/notifications/read-all",
        status_code=204,
        response_class=Response,
        responses=error_responses(*AUTHED),
    )
    def read_all(scope: ScopeDep) -> Response:
        caller, devices = scope
        notifications.mark_all_read(settings.notifications_db_path, caller, devices)
        return Response(status_code=204)

    @router.post(
        "/notifications/{notification_id}/read",
        status_code=204,
        response_class=Response,
        responses=error_responses(*AUTHED, 404, 422),
    )
    def read_one(notification_id: int, scope: ScopeDep) -> Response:
        caller, devices = scope
        if (
            notification_id < 1
            or notification_id > 2**62
            or not notifications.mark_read(
                settings.notifications_db_path, caller, devices, notification_id
            )
        ):
            raise HTTPException(status_code=404, detail="unknown notification")
        return Response(status_code=204)

    return router
