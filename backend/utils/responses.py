"""Consistent JSON envelope: {"success": true, "data": ...} / {"success": false, "error": {...}}."""

from flask import jsonify


def ok(data=None, status=200, **extra):
    body = {"success": True, "data": data}
    body.update(extra)
    return jsonify(body), status


def error(code, message, status=400, details=None):
    err = {"code": code, "message": message}
    if details is not None:
        err["details"] = details
    return jsonify({"success": False, "error": err}), status
