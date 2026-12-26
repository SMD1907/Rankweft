"""Access checks and optional command bodies shared by both Flask servers."""

import hmac

from flask import request


def authorized(token):
    if not token:
        return True
    supplied = request.headers.get('Authorization', '').encode()
    return hmac.compare_digest(supplied, ('Bearer ' + token).encode())


def local_admin(token):
    return request.remote_addr in ('127.0.0.1', '::1') and authorized(token)


def command_body():
    """Only an empty body implies defaults. Reject malformed, null and non-object JSON."""
    if not request.get_data():
        return {}
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else None
