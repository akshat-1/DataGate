"""Error taxonomy. Every user-facing failure maps to one documented exit code."""

from __future__ import annotations

EXIT_OK = 0
EXIT_FINDINGS = 1
EXIT_USAGE = 2
EXIT_REMOTE = 3
EXIT_INTERNAL = 4
EXIT_INTERRUPTED = 130


class DataGateError(Exception):
    """Base class for expected, user-actionable failures."""

    exit_code = EXIT_INTERNAL

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def render(self) -> str:
        return f"{self.message}\n  → {self.hint}" if self.hint else self.message


class UsageError(DataGateError):
    exit_code = EXIT_USAGE


class ConfigError(UsageError):
    pass


class UnsupportedSource(UsageError):
    pass


class DatasetLayoutError(UsageError):
    pass


class RemoteAccessError(DataGateError):
    exit_code = EXIT_REMOTE


class AuthRequired(RemoteAccessError):
    pass


class GatedRepo(RemoteAccessError):
    pass


class RulesNotAccepted(RemoteAccessError):
    pass


class PrivateOrDeleted(RemoteAccessError):
    pass


class RateLimited(RemoteAccessError):
    pass


class RemoteNotFound(RemoteAccessError):
    pass


class RangeUnsupportedAndTooLarge(RemoteAccessError):
    pass


class BudgetExhausted(Exception):
    """Raised internally when a byte/sample cap is reached; the scan becomes bounded."""


class MemberTooLarge(Exception):
    """Raised when an archive member or row breaks the size / compression-ratio guard."""

    def __init__(self, name: str, reason: str) -> None:
        super().__init__(f"{name}: {reason}")
        self.name = name
        self.reason = reason
