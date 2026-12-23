"""LM Studio process lifecycle helpers."""

import json
import logging
import shutil
import subprocess
import time

logger = logging.getLogger(__name__)


def verify_local_instances(model: str, identifiers: list[str], *, replacing: bool) -> None:
    """A removed model can still own the requested identifier in the CLI."""
    try:
        result = subprocess.run(["lms", "ps", "--json"], capture_output=True, text=True,
                                timeout=10, check=True)
        rows = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise ValueError("Cannot verify LM Studio; check that lms ps --json works") from exc
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or any(
            not isinstance(row.get(key), str) or not row[key].strip()
            for key in ("identifier", "modelKey")
        ) for row in rows
    ):
        raise ValueError("Invalid model inventory from lms ps --json")
    loaded = []
    for row in rows:
        if row["identifier"] in {model, *identifiers} and row["modelKey"] != model:
            raise ValueError("Model identifier already occupied; check lms ps before retrying")
        if row["modelKey"] == model:
            if replacing and (row.get("status") != "idle" or row.get("queued") != 0):
                raise ValueError("Muse may be busy; check lms ps before changing context")
            loaded.append(row["identifier"])
    if loaded != identifiers:
        raise ValueError("LM Studio inventories disagree; check lms ps before retrying")


class LMStudioUnloadError(RuntimeError):
    """Raised when loaded LM Studio models cannot be released."""


_MAX_RETRIES = 3
_BACKOFF_SECONDS = (1.0, 2.0)


def unload_all_models(timeout: float = 60.0) -> None:
    """Unload every LM Studio model before an mflux model is loaded.

    Retries on transient subprocess failure (e.g., model still in use).
    Raises after exhausting retries or on non-transient errors.
    """
    executable = shutil.which("lms")
    if executable is None:
        raise LMStudioUnloadError("LM Studio CLI `lms` was not found on PATH")

    last_exc: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            result = subprocess.run(
                [executable, "unload", "--all"],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            last_exc = LMStudioUnloadError("Timed out unloading LM Studio models")
            if attempt < _MAX_RETRIES - 1:
                logger.info(
                    "LM Studio unload attempt %d/%d timed out, retrying in %.1fs",
                    attempt + 2,
                    _MAX_RETRIES,
                    _BACKOFF_SECONDS[attempt],
                )
                time.sleep(_BACKOFF_SECONDS[attempt])
                continue
            raise last_exc

        if result.returncode == 0:
            return

        detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
        logger.warning(
            "LM Studio unload attempt %d/%d failed (rc=%s, detail=%r)",
            attempt + 2,
            _MAX_RETRIES,
            result.returncode,
            detail,
        )
        last_exc = LMStudioUnloadError(
            f"Failed to unload LM Studio models: {detail}"
        )
        if attempt < _MAX_RETRIES - 1:
            logger.info(
                "LM Studio unload retrying in %.1fs",
                _BACKOFF_SECONDS[attempt],
            )
            time.sleep(_BACKOFF_SECONDS[attempt])
            continue
        logger.error("LM Studio unload exhausted all %d retries", _MAX_RETRIES)
        raise last_exc

    raise last_exc  # type: ignore[misc]
