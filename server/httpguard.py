"""Request checks shared by the engine server and the UI server (both listen on 127.0.0.1 only)."""


def local_request_ok(handler, port, allowed_origins=()):
    """None if the request may proceed, else an error message.

    Blocks other web pages from driving a local server through the user's browser: the Host header must name this
    machine (defeats DNS rebinding), a browser Origin must be this server (or an allowed one), and POST bodies must be
    JSON (a cross-site form cannot send that without a CORS preflight, which these servers never answer)."""
    host = (handler.headers.get("Host") or "").lower()
    if host not in (f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"):
        return "requests must address 127.0.0.1 or localhost"
    origin = handler.headers.get("Origin")
    if origin and origin.lower() not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}",
                                         *(o.lower() for o in allowed_origins)}:
        return "requests from other web pages are not accepted"
    if handler.command == "POST":
        ctype = (handler.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            return "POST bodies must be Content-Type: application/json"
    return None
