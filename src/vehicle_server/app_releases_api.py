"""HTTP routes of the phone app release distribution (D-153, PROVISIONAL).

Mounted under `/app-releases/android` (`/app` is the static web build). Upload is operator-only;
latest and download are open to any authenticated principal.

No `from __future__ import annotations`: FastAPI resolves the route annotations at definition.
"""

from collections.abc import Callable
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.datastructures import UploadFile

from vehicle_server import app_releases as releases
from vehicle_server.auth import OPERATOR
from vehicle_server.config import Settings
from vehicle_server.errors import AUTHED, error_responses

APK_MEDIA_TYPE = "application/vnd.android.package-archive"
_CHUNK = 1024 * 1024
# Multipart framing overhead allowed on top of VEHICLE_MAX_APK_MB for the Content-Length check.
_SLACK = 64 * 1024


class AppReleaseOut(BaseModel):
    platform: str
    version_code: int
    version_name: str
    sha256: str
    size: int
    notes: str | None
    uploaded_utc: str
    download_path: str


def build_router(require_token: Callable[..., str], settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/app-releases/android", tags=["app-releases"])
    db_path = settings.index_db_path
    root = settings.app_releases_dir

    @router.post(
        "",
        status_code=201,
        response_model=AppReleaseOut,
        responses={
            **error_responses(*AUTHED, 400, 403, 409, 413, 422, handler_422=True),
            200: {"model": AppReleaseOut, "description": "identical re-upload"},
        },
        openapi_extra={
            "requestBody": {
                "required": True,
                "content": {
                    "multipart/form-data": {
                        "schema": {
                            "type": "object",
                            "required": ["apk", "version_code", "version_name"],
                            "properties": {
                                "apk": {"type": "string", "format": "binary"},
                                "version_code": {"type": "integer", "minimum": 1},
                                "version_name": {
                                    "type": "string",
                                    "minLength": 1,
                                    "maxLength": releases.MAX_VERSION_NAME,
                                },
                                "notes": {"type": "string", "maxLength": releases.MAX_NOTES},
                            },
                        }
                    }
                },
            }
        },
    )
    async def upload_release(
        request: Request, caller: str = Depends(require_token)
    ) -> JSONResponse:
        # No `UploadFile` parameter: auth and the cheap header checks run before the body is read.
        if caller != OPERATOR:
            raise HTTPException(status_code=403, detail="only the operator token may upload")
        declared = request.headers.get("content-length")
        if declared is not None and declared.isdigit():
            if int(declared) > settings.max_apk_bytes + _SLACK:
                raise HTTPException(
                    status_code=413,
                    detail=f"upload exceeds VEHICLE_MAX_APK_MB={settings.max_apk_mb}",
                )
        async with request.form() as form:
            apk = form.get("apk")
            if not isinstance(apk, UploadFile):
                raise HTTPException(status_code=422, detail="multipart field 'apk' is required")
            fields = {k: form.get(k) for k in ("version_code", "version_name", "notes")}
            try:
                meta = releases.parse_meta(
                    fields["version_code"] if isinstance(fields["version_code"], str) else None,
                    fields["version_name"],
                    fields["notes"],
                )
            except releases.ReleaseInputError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            try:
                with releases.ApkSink(root, settings.max_apk_bytes) as sink:
                    while chunk := await apk.read(_CHUNK):
                        sink.write(chunk)
                    sha = sink.finish()
                    record, created = releases.finalize(root, db_path, sink, sha, meta)
            except releases.ReleaseTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except releases.ReleaseInputError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            except releases.ReleaseConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return JSONResponse(status_code=201 if created else 200, content=record)

    @router.get(
        "/latest",
        response_model=AppReleaseOut,
        responses=error_responses(*AUTHED, 404),
        dependencies=[Depends(require_token)],
    )
    def latest_release() -> dict[str, Any]:
        record = releases.latest_release(db_path)
        if record is None:
            raise HTTPException(status_code=404, detail="no release")
        return record

    @router.get(
        "/{version_code}.apk",
        response_class=FileResponse,
        responses={
            **error_responses(*AUTHED, 404, 422),
            200: {
                "description": "the APK bytes",
                "content": {APK_MEDIA_TYPE: {"schema": {"type": "string", "format": "binary"}}},
                "headers": {
                    "X-Content-SHA256": {
                        "description": "Hex SHA-256 of the file.",
                        "schema": {"type": "string"},
                    }
                },
            },
        },
        dependencies=[Depends(require_token)],
    )
    def download_release(
        version_code: Annotated[int, Path(ge=1, le=releases.MAX_VERSION_CODE)],
    ) -> FileResponse:
        record = releases.get_release(db_path, version_code)
        path = releases.apk_path(root, version_code)
        if record is None or not path.is_file():
            raise HTTPException(status_code=404, detail=f"unknown release: {version_code}")
        return FileResponse(
            path,
            media_type=APK_MEDIA_TYPE,
            filename=f"{version_code}.apk",
            headers={"X-Content-SHA256": record["sha256"]},
        )

    return router
