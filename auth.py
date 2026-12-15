"""ORCID sign-in for the FastAPI app that Gradio is mounted on.

Any ORCID iD is accepted: this identifies users, it does not restrict who they are.
Settings come from environment variables, described in README.md.
"""
import html
import logging
import os
import secrets
from urllib.parse import urlencode

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from starlette.middleware.sessions import SessionMiddleware

log = logging.getLogger("grin")

ORCID_CLIENT_ID = os.getenv("ORCID_CLIENT_ID", "")
ORCID_CLIENT_SECRET = os.getenv("ORCID_CLIENT_SECRET", "")
# Use https://sandbox.orcid.org to test against ORCID's sandbox
ORCID_BASE_URL = os.getenv("ORCID_BASE_URL", "https://orcid.org").rstrip("/")
SECRET_KEY = os.getenv("SECRET_KEY", "")
# Public address of the app. Behind a proxy (e.g. Cloud Run) the app itself only sees
# http://, which would not match the https:// redirect URI registered with ORCID.
PUBLIC_URL = os.getenv("PUBLIC_URL", "").rstrip("/")
BYPASS_ORCID_AUTH = os.getenv("BYPASS_ORCID_AUTH", "false").lower() in ("true", "1", "yes")

SESSION_MAX_AGE = 24 * 60 * 60  # seconds since the last request

router = APIRouter(prefix="/auth", include_in_schema=False)


def _page(heading, message, link_text, status_code=200):
    """A minimal standalone page, for when the Gradio app can't be shown."""
    return HTMLResponse(
        f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QR Image Renamer</title>
<style>
body {{ font-family: Lato, sans-serif; background: #f4f6f9; color: #3f3f46; text-align: center; padding: 15vh 1.5rem; }}
h1 {{ color: #007680; }}
a {{ display: inline-block; margin-top: 1rem; padding: 0.75rem 1.5rem; border-radius: 0.5rem;
     background: #007680; color: white; text-decoration: none; }}
</style>
</head>
<body>
<h1>{html.escape(heading)}</h1>
<p>{html.escape(message)}</p>
<a href="/auth/login">{html.escape(link_text)}</a>
</body>
</html>""",
        status_code=status_code,
    )


def _error(message, status_code):
    return _page("Sign-in failed", message, "Try again", status_code)


def _redirect_uri(request):
    if PUBLIC_URL:
        return f"{PUBLIC_URL}/auth/callback"
    return str(request.url_for("callback"))


@router.get("/login")
async def login(request: Request):
    """Send the user to ORCID's sign-in page."""
    # The callback must bring this value back, proving the sign-in started in this browser
    state = secrets.token_urlsafe(32)
    request.session["oauth_state"] = state
    params = urlencode({
        "client_id": ORCID_CLIENT_ID,
        "response_type": "code",
        "scope": "/authenticate",
        "redirect_uri": _redirect_uri(request),
        "state": state,
    })
    return RedirectResponse(f"{ORCID_BASE_URL}/oauth/authorize?{params}")


@router.get("/callback")
async def callback(request: Request, code: str = "", state: str = "", error_description: str = ""):
    """Handle the user's return from ORCID: trade the one-time code for their ORCID iD."""
    expected_state = request.session.pop("oauth_state", None)
    if not expected_state or not secrets.compare_digest(state.encode(), expected_state.encode()):
        return _error("This sign-in link has expired or was already used.", 400)
    if not code:
        return _error(error_description or "Authorization was denied.", 400)

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(
                f"{ORCID_BASE_URL}/oauth/token",
                data={
                    "client_id": ORCID_CLIENT_ID,
                    "client_secret": ORCID_CLIENT_SECRET,
                    "grant_type": "authorization_code",
                    "code": code,
                    "redirect_uri": _redirect_uri(request),
                },
                headers={"Accept": "application/json"},
            )
        response.raise_for_status()
        token = response.json()
        orcid_id = token["orcid"]
    except (httpx.HTTPError, ValueError, KeyError):
        log.exception("ORCID token exchange failed")
        return _error("Could not confirm your sign-in with ORCID. Please try again in a moment.", 502)

    request.session.clear()
    request.session["orcid_id"] = orcid_id
    # The name is missing when the user keeps it private on ORCID
    request.session["user_name"] = token.get("name") or ""
    log.info("Sign-in: orcid_id=%s", orcid_id)
    return RedirectResponse("/")


@router.get("/logout")
async def logout(request: Request):
    """End the session. Shows a page rather than redirecting to /, which would start sign-in again."""
    request.session.clear()
    return _page("Signed out", "You have signed out of the QR Image Renamer.", "Sign in with ORCID")


class _RedirectToLogin:
    """Send signed-out visitors to the sign-in page, where Gradio would show its own password form.

    Only covers the page itself; Gradio answers 401 on its other routes through `current_user`.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/" and not scope["session"].get("orcid_id"):
            await RedirectResponse("/auth/login")(scope, receive, send)
        else:
            await self.app(scope, receive, send)


def current_user(request: Request):
    """Gradio's `auth_dependency`: the user's ORCID iD, or None to refuse the request."""
    if BYPASS_ORCID_AUTH:
        return "local-user"
    return request.session.get("orcid_id")


def add_auth(app: FastAPI):
    """Add the /auth routes and the signed-in check to `app`."""
    if BYPASS_ORCID_AUTH:
        log.warning("BYPASS_ORCID_AUTH is set: anyone who can reach this app can use it without signing in")
        return app

    settings = {"ORCID_CLIENT_ID": ORCID_CLIENT_ID, "ORCID_CLIENT_SECRET": ORCID_CLIENT_SECRET,
                "SECRET_KEY": SECRET_KEY}
    missing = [name for name, value in settings.items() if not value]
    if missing:
        raise RuntimeError(f"ORCID sign-in needs these environment variables: {', '.join(missing)}. "
                           "To run locally without sign-in, set BYPASS_ORCID_AUTH=true.")

    app.include_router(router)
    # The last middleware added runs first, so the session is loaded before the redirect checks it
    app.add_middleware(_RedirectToLogin)
    app.add_middleware(SessionMiddleware, secret_key=SECRET_KEY, session_cookie="grin_session",
                       max_age=SESSION_MAX_AGE, same_site="lax", https_only=PUBLIC_URL.startswith("https://"))
    return app
