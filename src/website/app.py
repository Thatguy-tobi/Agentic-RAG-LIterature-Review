"""Flask frontend with login, chat UI, and live ingestion progress."""

from __future__ import annotations

import json
import os
import sys
from functools import wraps
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, stream_with_context, url_for
from flask_login import LoginManager, current_user, login_required, login_user, logout_user
from werkzeug.security import check_password_hash

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from src.website.accounts_and_chats import (
    add_message,
    create_conversation,
    create_user,
    delete_conversation,
    delete_user,
    ensure_admin_user,
    get_conversation,
    get_user_by_id,
    get_user_by_username,
    init_db,
    list_conversations,
    list_users,
    recent_history,
    update_password,
)


load_dotenv()


def create_app() -> Flask:
    """Create the Flask app.

    Flask is kept as a thin presentation layer. It owns authentication and the
    browser experience, while the FastAPI backend owns GPU-heavy retrieval and
    generation. This split mirrors deployment: Render can host the lightweight
    GUI and RunPod can host the model-serving API.
    """

    app = Flask(__name__, template_folder="templates", static_folder="static")
    # The session secret signs login cookies. Refuse to start in production with
    # the development placeholder so a deploy can never silently ship with a
    # guessable, source-controlled secret.
    default_secret = "change-me-before-deployment"
    secret_key = os.getenv("FLASK_SECRET_KEY", default_secret)
    if os.getenv("APP_ENV", "development").lower() == "production" and secret_key == default_secret:
        raise RuntimeError(
            "FLASK_SECRET_KEY is still the development default. Set a strong random secret before deploying."
        )
    app.secret_key = secret_key
    app.config["BACKEND_BASE_URL"] = os.getenv("BACKEND_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
    app.config["BACKEND_API_KEY"] = os.getenv("BACKEND_API_KEY", "")
    # Session-cookie hardening. SameSite=Lax stops cross-site POSTs from
    # carrying the session cookie, which blocks classic CSRF against the form
    # endpoints (logout, delete-user, change-password) without token plumbing.
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["REMEMBER_COOKIE_SAMESITE"] = "Lax"
    app.config["REMEMBER_COOKIE_HTTPONLY"] = True
    if os.getenv("APP_ENV", "development").lower() == "production":
        app.config["SESSION_COOKIE_SECURE"] = True
        app.config["REMEMBER_COOKIE_SECURE"] = True
    # Reject oversized uploads at the edge before they reach the backend.
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024
    init_db()
    ensure_admin_user()

    # Maps a backend research job to the conversation it belongs to, so the
    # assistant's final answer is persisted server-side when the job completes
    # (the browser is untrusted and may disappear mid-stream).
    job_conversations: dict[str, tuple[int, int]] = {}

    login_manager = LoginManager()
    login_manager.login_view = "login"
    login_manager.init_app(app)

    @login_manager.user_loader
    def load_user(user_id: str):
        return get_user_by_id(user_id)

    def admin_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if not current_user.is_authenticated:
                return redirect(url_for("login"))
            if not current_user.is_admin:
                abort(403)
            return view(*args, **kwargs)

        return wrapped

    def _backend_url(path: str) -> str:
        return f"{app.config['BACKEND_BASE_URL']}{path}"

    def _backend_headers() -> dict[str, str]:
        """Attach the shared secret to backend calls when one is configured."""

        key = app.config.get("BACKEND_API_KEY")
        return {"X-API-Key": key} if key else {}

    @app.get("/")
    def index():
        # Authenticated users go straight to the workspace; everyone else lands on
        # the marketing/landing page (which links to login and register).
        if current_user.is_authenticated:
            return redirect(url_for("chat"))
        return render_template("landing.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for("chat"))
        error = ""
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            user = get_user_by_username(username)
            if user and check_password_hash(user.password_hash, password):
                login_user(user, remember=request.form.get("remember") == "on")
                return redirect(url_for("chat"))
            error = "Invalid username or password."
        return render_template("login.html", error=error)

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if current_user.is_authenticated:
            return redirect(url_for("chat"))
        error = ""
        if request.method == "POST":
            username = request.form.get("username", "")
            email = request.form.get("email", "")
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")
            if password != confirm_password:
                error = "Passwords do not match."
            else:
                ok, message, user = create_user(username=username, email=email, password=password)
                if ok and user:
                    login_user(user)
                    return redirect(url_for("chat"))
                error = message
        return render_template("register.html", error=error)

    @app.post("/logout")
    @login_required
    def logout():
        logout_user()
        # Land on the marketing page rather than the sign-in form.
        return redirect(url_for("index"))

    @app.get("/chat")
    @login_required
    def chat():
        return render_template("chat.html", username=current_user.username)

    @app.get("/graph")
    @login_required
    def graph():
        return render_template("graph.html", username=current_user.username)

    @app.get("/users")
    @login_required
    @admin_required
    def users():
        return render_template("users.html", users=list_users(), status=request.args.get("status", ""))

    @app.get("/admin")
    @login_required
    @admin_required
    def control_center():
        return render_template("control_center.html", username=current_user.username)

    @app.route("/admin/api/<path:subpath>", methods=["GET", "POST", "PUT", "DELETE"])
    @login_required
    @admin_required
    def admin_proxy(subpath: str):
        """Proxy Control Center calls to the backend admin API.

        The admin role is enforced HERE (the browser never holds the backend
        key); the backend applies the shared X-API-Key like every other call.
        """

        url = _backend_url(f"/admin/{subpath}")
        try:
            if subpath == "events/stream":
                def generate():
                    with requests.get(url, headers=_backend_headers(), stream=True, timeout=3600) as backend:
                        backend.raise_for_status()
                        for line in backend.iter_lines(decode_unicode=True):
                            if line:
                                yield f"{line}\n\n"

                return Response(stream_with_context(generate()), mimetype="text/event-stream")

            response = requests.request(
                request.method,
                url,
                params=request.args,
                json=request.get_json(silent=True),
                headers=_backend_headers(),
                timeout=300,
            )
            if subpath.startswith("backup"):
                download = Response(response.content, mimetype="application/zip", status=response.status_code)
                download.headers["Content-Disposition"] = 'attachment; filename="rag-backup.zip"'
                return download
            return Response(response.content, status=response.status_code, mimetype="application/json")
        except requests.RequestException as exc:
            return jsonify({"error": str(exc)}), 502

    @app.post("/api/feedback")
    @login_required
    def api_feedback():
        payload = request.get_json(force=True)
        try:
            response = requests.post(
                _backend_url("/feedback"),
                json={
                    "rating": payload.get("rating", 0),
                    "question": payload.get("question", ""),
                    "conversation_id": payload.get("conversation_id"),
                },
                headers=_backend_headers(),
                timeout=10,
            )
            return jsonify({"ok": response.ok})
        except requests.RequestException:
            return jsonify({"ok": False})

    @app.post("/users/<int:user_id>/delete")
    @login_required
    @admin_required
    def delete_user_route(user_id: int):
        ok, message = delete_user(user_id, acting_user_id=current_user.id)
        return redirect(url_for("users", status=message if ok else f"Error: {message}"))

    @app.route("/change-password", methods=["GET", "POST"])
    @login_required
    def change_password():
        error = ""
        success = ""
        if request.method == "POST":
            current_password = request.form.get("current_password", "")
            new_password = request.form.get("new_password", "")
            confirm_password = request.form.get("confirm_password", "")
            if not check_password_hash(current_user.password_hash, current_password):
                error = "Current password is incorrect."
            elif new_password != confirm_password:
                error = "New passwords do not match."
            else:
                ok, message = update_password(current_user.id, new_password)
                if ok:
                    success = message
                else:
                    error = message
        return render_template("change_password.html", error=error, success=success)

    @app.post("/api/chat")
    @login_required
    def api_chat():
        payload: dict[str, Any] = request.get_json(force=True)
        try:
            response = requests.post(_backend_url("/query"), json=payload, headers=_backend_headers(), timeout=240)
            response.raise_for_status()
            return jsonify(response.json())
        except requests.RequestException as exc:
            return jsonify({"answer": f"Backend request failed: {exc}", "sources": [], "route": {}, "transformed_query": {}}), 502

    @app.post("/api/research")
    @login_required
    def api_research():
        question = request.form.get("question", "")
        # If this turn belongs to a saved conversation, gather the prior turns
        # for LLM context and persist the new user message before answering.
        history: list[dict[str, str]] = []
        conversation_id = request.form.get("conversation_id")
        if conversation_id:
            try:
                cid = int(conversation_id)
            except (TypeError, ValueError):
                cid = None
            if cid is not None:
                history = recent_history(cid, current_user.id, limit=6)
                add_message(cid, current_user.id, "user", question)
        data = {
            "question": question,
            "download_extra": request.form.get("download_extra", "false"),
            "max_results": request.form.get("max_results", "3"),
            "citation_style": request.form.get("citation_style", "apa"),
            "history": json.dumps(history),
        }
        files = None
        uploaded = request.files.get("paper")
        if uploaded and uploaded.filename:
            files = {"paper": (uploaded.filename, uploaded.stream, uploaded.mimetype or "application/pdf")}
        try:
            response = requests.post(_backend_url("/research/start"), data=data, files=files, headers=_backend_headers(), timeout=120)
            response.raise_for_status()
            payload = response.json()
            job_id = payload.get("job_id")
            if job_id and conversation_id:
                try:
                    job_conversations[job_id] = (int(conversation_id), current_user.id)
                except (TypeError, ValueError):
                    pass
            return jsonify(payload)
        except requests.RequestException as exc:
            return jsonify({"error": str(exc)}), 502

    @app.get("/api/conversations")
    @login_required
    def api_list_conversations():
        return jsonify({"conversations": list_conversations(current_user.id)})

    @app.post("/api/conversations")
    @login_required
    def api_create_conversation():
        payload = request.get_json(silent=True) or {}
        title = payload.get("title") or "New chat"
        conversation_id = create_conversation(current_user.id, title)
        return jsonify({"id": conversation_id, "title": title})

    @app.get("/api/conversations/<int:conversation_id>")
    @login_required
    def api_get_conversation(conversation_id: int):
        data = get_conversation(conversation_id, current_user.id)
        if data is None:
            return jsonify({"error": "Conversation not found."}), 404
        return jsonify(data)

    @app.delete("/api/conversations/<int:conversation_id>")
    @login_required
    def api_delete_conversation(conversation_id: int):
        return jsonify({"ok": delete_conversation(conversation_id, current_user.id)})

    @app.post("/api/conversations/<int:conversation_id>/messages")
    @login_required
    def api_add_message(conversation_id: int):
        # Assistant turns are persisted server-side by the SSE proxy on job
        # completion; the browser may only write user messages, so a client
        # cannot forge "the assistant said X" records.
        payload = request.get_json(force=True)
        if payload.get("role", "user") != "user":
            return jsonify({"ok": False, "error": "Only user messages can be written by the client."}), 400
        ok = add_message(conversation_id, current_user.id, "user", payload.get("content", ""))
        return jsonify({"ok": ok})

    @app.post("/api/ingest")
    @login_required
    def api_ingest():
        payload = request.get_json(force=True)
        try:
            response = requests.post(_backend_url("/ingest/start"), json=payload, headers=_backend_headers(), timeout=30)
            response.raise_for_status()
            return jsonify(response.json())
        except requests.RequestException as exc:
            return jsonify({"error": str(exc)}), 502

    @app.get("/api/progress/<job_id>")
    @login_required
    def api_progress(job_id: str):
        def generate():
            try:
                with requests.get(_backend_url(f"/ingest/progress/{job_id}"), headers=_backend_headers(), stream=True, timeout=300) as backend:
                    backend.raise_for_status()
                    for line in backend.iter_lines(decode_unicode=True):
                        if line:
                            yield f"{line}\n\n"
            except requests.RequestException as exc:
                payload = json.dumps({"status": "failed", "message": str(exc)})
                yield f"data: {payload}\n\n"

        return Response(stream_with_context(generate()), mimetype="text/event-stream")

    def _persist_assistant_answer(job_id: str, payload: dict) -> None:
        """Save the assistant's final answer server-side on job completion.

        Persisting from the SSE proxy (which sees the final event anyway) means
        the conversation record does not depend on the browser staying open,
        and the client no longer needs write access to assistant messages.
        """

        mapping = job_conversations.pop(job_id, None)
        if not mapping:
            return
        conversation_id, user_id = mapping
        answer_payload = ((payload.get("result") or {}).get("answer")) or {}
        content = answer_payload.get("answer") or ""
        if content:
            add_message(conversation_id, user_id, "assistant", content, answer_payload.get("sources") or [])

    @app.get("/api/research/progress/<job_id>")
    @login_required
    def api_research_progress(job_id: str):
        def generate():
            try:
                with requests.get(_backend_url(f"/research/progress/{job_id}"), headers=_backend_headers(), stream=True, timeout=900) as backend:
                    backend.raise_for_status()
                    for line in backend.iter_lines(decode_unicode=True):
                        if not line:
                            continue
                        if line.startswith("data: "):
                            try:
                                payload = json.loads(line[len("data: "):])
                            except ValueError:
                                payload = None
                            if payload and payload.get("status") == "complete":
                                _persist_assistant_answer(job_id, payload)
                            elif payload and payload.get("status") in {"failed", "cancelled", "missing"}:
                                job_conversations.pop(job_id, None)
                        yield f"{line}\n\n"
            except requests.RequestException as exc:
                job_conversations.pop(job_id, None)
                payload = json.dumps({"status": "failed", "message": str(exc)})
                yield f"data: {payload}\n\n"

        return Response(stream_with_context(generate()), mimetype="text/event-stream")

    @app.post("/api/research/cancel/<job_id>")
    @login_required
    def api_research_cancel(job_id: str):
        try:
            response = requests.post(_backend_url(f"/research/cancel/{job_id}"), headers=_backend_headers(), timeout=20)
            response.raise_for_status()
            return jsonify(response.json())
        except requests.RequestException as exc:
            return jsonify({"status": "failed", "message": str(exc)}), 502

    @app.get("/api/graph")
    @login_required
    def api_graph():
        try:
            response = requests.get(
                _backend_url("/graph"),
                params={"include_all": request.args.get("include_all", "false")},
                headers=_backend_headers(),
                timeout=60,
            )
            response.raise_for_status()
            return jsonify(response.json())
        except requests.RequestException as exc:
            return jsonify({"error": str(exc), "nodes": [], "edges": []}), 502

    @app.post("/api/export")
    @login_required
    def api_export():
        # Document generation is pure (no models) and the browser already has the
        # answer + sources, so build the file here in the frontend layer.
        from src.logic.export_formats import export_document

        payload = request.get_json(force=True)
        try:
            content, mimetype, filename = export_document(
                payload.get("format", "md"),
                payload.get("question", ""),
                payload.get("answer", ""),
                payload.get("sources") or [],
            )
        except ImportError:
            return jsonify({"error": "DOCX export needs python-docx installed on the server."}), 501
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        download = Response(content, mimetype=mimetype)
        download.headers["Content-Disposition"] = f'attachment; filename="{filename}"'
        return download

    return app


app = create_app()


if __name__ == "__main__":
    # Debug mode exposes the Werkzeug interactive debugger (remote code execution
    # if reachable), so it is opt-in via FLASK_DEBUG rather than on by default.
    debug = os.getenv("FLASK_DEBUG", "false").strip().lower() in {"1", "true", "yes", "on"}
    app.run(host="127.0.0.1", port=int(os.getenv("FRONTEND_PORT", "8001")), debug=debug)
