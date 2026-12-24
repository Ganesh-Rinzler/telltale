"""Errors the services raise for problems with the caller's data.

The API answers InputError with 422 and its message. Any other exception from the models or the
feature code is an internal failure: the API answers 500 with a fixed body and logs the traceback.
Only checks written explicitly in the services raise InputError, never a message match.
"""

from __future__ import annotations


class InputError(ValueError):
    """The request passed schema validation but its data cannot be scored."""
