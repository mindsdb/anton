"""Publish HTML reports to the anton-services web host."""

from __future__ import annotations

import io
import os
import re
import sys
import json
import base64
import hashlib
import hmac
import secrets
import stat
import time
import urllib.error
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import quote

from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from anton.core.backends.sandbox import ReadPolicy

from anton.core.artifacts.bundle import (
    BundleError,
    BundleTooLarge,
    CODE_SUFFIXES,
    EXCLUDED_TOP_LEVEL,
    bundle_files,
    is_bundle_path,
    is_reference_path,
    is_secret_name,
    iter_bundle,
)
from anton.core.artifacts.internal_files import (
    GENERATION_INPUT_FILES,
    METADATA_FILENAME,
    NON_CONTENT_NAMES,
    PUBLISHED_FILENAME,
    REVISIONS_DIRNAME,
    STATE_SNAPSHOT_FILENAME,
    is_bytecode_name,
)
from anton.core.artifacts.models import Artifact, artifact_key as artifact_key_for
from anton.core.datasources.data_vault import DataVault, LocalDataVault, withheld_fields
from anton.minds_client import DEFAULT_REQUEST_TIMEOUT_S, minds_request, minds_request_with_status
from anton.publish_access import (
    WEBSITE_MODE,
    _artifact_root_for,
    access_from_owner_side,
    resolve_publish_target,
    website_access,
)
from anton.utils.datasources import scrub_outgoing_file

# LLM API key env vars whose values must be stripped from published files.
_LLM_SECRET_VARS = (
    "ANTON_ANTHROPIC_API_KEY",
    "ANTON_OPENAI_API_KEY",
    "ANTON_MINDS_API_KEY",
)

# File extensions treated as text and subject to credential scrubbing. A
# file with one of the first set that is not valid UTF-8 keeps today's
# treatment (undecodable bytes dropped); the rest (data and markup added for
# multi-file pages, ENG-5509) keep their bytes as they are around the scrub.
_LEGACY_TEXT_EXTENSIONS = frozenset({".html", ".htm", ".js", ".css", ".py", ".txt"})
_TEXT_EXTENSIONS = _LEGACY_TEXT_EXTENSIONS | {".mjs", ".json", ".svg", ".csv", ".md"}


class PublishBundleError(ValueError):
    """The artifact's files cannot be published as they are: over a size or
    file-count limit, or a page that breaks the bundle rules. The message is
    written for the person publishing."""

# Fixed zip entry timestamp so the bundle md5 is a pure function of content +
# arcname, never of the wall clock. Without this, zipfile stamps text entries
# with the current localtime (and binary entries with the file mtime), so the
# md5 "floats" between processes and compute_publish_md5() never reproduces the
# stored last_md5 — the root cause of the false "Unpublished changes" badge.
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)

# Artifact types that ship as a fullstack bundle (backend + static/ + secrets).
FULLSTACK_ARTIFACT_TYPES = frozenset({"fullstack-stateful-app", "fullstack-stateless-app"})

# Local snapshot of the last-published state key schema (for the client-side
# schema-change warning). Never bundled.
_STATE_SNAPSHOT = STATE_SNAPSHOT_FILENAME
# Names inside an artifact folder that are housekeeping or generation inputs
# (prd.md, discovery.json, ...) — never bundled. The same set the store hides
# from `files[]`, so what the agent sees and what the bundle omits cannot drift.
# `_zip_fullstack` is allowlist-based, so root files are not bundled anyway;
# the set guards static/ and any future change to that allowlist.
_FULLSTACK_EXCLUDED = NON_CONTENT_NAMES


class StatePublishBlocked(Exception):
    """Publish aborted: a previously published state collection disappeared from
    the new schema, which would orphan its stored data. Tooling-level error
    (not an anton_state runtime error) — surfaced to the publish caller."""


# The upload service's 409 code for a report that belongs to another account
# (a fullstack `report_id` is global, so a folder published by someone else,
# or under another API key, carries a `report_id` this caller does not own).
OWNED_BY_OTHER_USER_CODE = "artifact_owned_by_other_user"


class ArtifactOwnedByOtherUserError(RuntimeError):
    """The upload service refused the publish: another owner holds this report.

    Callers must not retry without ``report_id``: that publishes a silent copy
    under a new URL, which is exactly what the 409 exists to prevent. Tell the
    user instead.
    """

    def __init__(self, message: str = "This artifact was published by another owner.") -> None:
        super().__init__(message)


# The upload service's 403 code for a publish that newly shares an artifact
# with everyone in its organization from an account without the
# artifacts.share_org permission. MindsHub, cowork-server's sharing contract
# module (cowork/services/sharing_contract.py) and the Cowork app's
# (src/renderer/cowork/lib/sharingContract.js) hold the same code under this
# name.
SHARE_ORG_REQUIRED_CODE = "share_org_required"

# What the agent is told after a SHARE_ORG_REQUIRED_CODE refusal, so it does
# not pick a wider audience on its own. The publish tool names people only by
# email and has no teams, so the sentence offers only that. cowork-server's
# sharing contract module (cowork/services/sharing_contract.py) holds the same
# sentence under this name.
SHARE_ORG_REQUIRED_INSTRUCTION = (
    "Do not publish it publicly or to a wider audience instead. Tell the user "
    "that an organization admin can share it with everyone, or offer to share "
    "it with specific people by email."
)


class ArtifactShareOrgRequiredError(urllib.error.HTTPError):
    """The upload service refused to share the artifact with everyone in its organization.

    ``reason`` is the body's ``error``, or the HTTP status text when the body
    has none. Callers must not retry with a wider audience, such as public:
    tell the user instead. It stays an HTTPError with the 403 and its body, so
    a caller that reads the body itself still can.
    """


#: Bytes of an upload error's body that publish reads. The service's JSON
#: answers are far smaller.
_ERROR_BODY_MAX_BYTES = 65_536


class _UploadErrorBody(BaseModel):
    """The JSON body the upload service answers a failed upload with."""

    #: What went wrong, in words the person publishing can act on.
    error: str | None = None
    #: A stable reason clients match on, such as OWNED_BY_OTHER_USER_CODE.
    code: str | None = None


def _upload_error(err: urllib.error.HTTPError) -> Exception:
    """The error publish raises for the upload's *err*, from one read of its body.

    A 409 ``artifact_owned_by_other_user`` is ArtifactOwnedByOtherUserError.
    Every other answer stays an HTTPError with the same status and headers,
    and a 403 ``share_org_required`` is the HTTPError subclass
    ArtifactShareOrgRequiredError. Its reason is the body's ``error`` when the
    body has one, so the message a caller shows says why ("HTTP Error 500:
    <error>"), and its body can be read again by a caller that reads it
    itself. A body that can't be read leaves *err* as it is.
    """
    try:
        body = err.read(_ERROR_BODY_MAX_BYTES)
    except Exception:
        return err
    try:
        answer = _UploadErrorBody.model_validate_json(body)
    except ValidationError:
        answer = _UploadErrorBody()
    if err.code == 409 and answer.code == OWNED_BY_OTHER_USER_CODE:
        return ArtifactOwnedByOtherUserError()
    if err.code == 403 and answer.code == SHARE_ORG_REQUIRED_CODE:
        raised = ArtifactShareOrgRequiredError(
            err.filename, err.code, answer.error or err.msg, err.hdrs, io.BytesIO(body)
        )
    else:
        raised = urllib.error.HTTPError(
            err.filename, err.code, answer.error or err.msg, err.hdrs, io.BytesIO(body)
        )
    # What describe_minds_request_failure reads off a minds_request error.
    raised.body = body
    raised.request_line = getattr(err, "request_line", None)
    return raised


DEFAULT_PUBLISH_URL = "https://view.mindshub.ai"

# Async publish. The server answers 202 for a fullstack upload
# when asked; the client then polls. 180s: pandas-class installs finish in
# 1–2 minutes; anything longer is reported with the job id so the artifact
# can still be found (the server keeps building).
PUBLISH_JOB_BUDGET_S = 180.0
PUBLISH_JOB_POLL_TIMEOUT_S = 15
_DEFAULT_POLL_AFTER_S = 3.0
# Indirection so tests can drive the poll clock without patching the global
# `time` module (pytest and asyncio read it too).
_monotonic = time.monotonic


class PublishJobFailed(RuntimeError):
    """The server accepted the publish (202) and the job then failed.

    `status_code`/`message` are what the synchronous /upload would have
    answered for the same failure, so callers can map them the same way.
    `code` is the machine-readable error code from the job status, if any.
    """

    def __init__(
        self, status_code: int, message: str, *, job_id: str, report_id: str | None = None,
        code: str | None = None,
    ):
        self.status_code = status_code
        self.code = code
        self.message = message
        self.job_id = job_id
        self.report_id = report_id
        super().__init__(f"Publish failed (HTTP {status_code}): {message} [job {job_id}]")


class PublishJobTimeout(RuntimeError):
    """The client's wait budget ran out while the job was still queued/running.

    The server keeps working: the artifact may well publish a minute later
    under `report_id`. Nothing local records that: the caller gets the ids
    in this exception and decides what to tell the user.
    """

    def __init__(self, *, job_id: str, report_id: str | None, waited_s: float):
        self.job_id = job_id
        self.report_id = report_id
        self.waited_s = waited_s
        super().__init__(
            f"Publish is still running on the server after {int(waited_s)}s "
            f"[job {job_id}, report {report_id or '?'}]"
        )


def _poll_interval(raw, fallback: float) -> float:
    """Parse a server `poll_after_s` (202 body or status body) into a poll
    interval clamped to [0.5, 15.0]s.

    Invalid values (missing, non-numeric, negative, NaN) must never raise —
    they keep `fallback`, which is itself clamped.
    """
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = fallback
    if value < 0:
        value = fallback
    return min(max(value, 0.5), 15.0)


def _post_upload(publish_url: str, api_key: str, payload_dict: dict, ssl_verify: bool) -> tuple[int, bytes]:
    """POST /upload; the encoded request body lives only in this frame."""
    url = f"{publish_url.rstrip('/')}/upload"
    payload = json.dumps(payload_dict).encode()
    return minds_request_with_status(url, api_key, method="POST", payload=payload, verify=ssl_verify)


def _wait_for_publish_job(
    publish_url: str,
    job_id: str,
    api_key: str,
    *,
    budget_s: float,
    ssl_verify: bool,
    poll_after_s=_DEFAULT_POLL_AFTER_S,
    report_id: str | None = None,
) -> dict:
    """Poll GET {publish_url}/upload/jobs/{job_id} until done/failed or budget.

    The URL is built from publish_url, not from the server's status_url, so
    the poll goes to the same host the POST went to (in non-prod the minted
    VIEW_HOST differs from the API host). Transient poll errors are retried
    within the budget: a lost GET must not fail a publish that is succeeding.

    The deadline is computed once up front. The poll interval is clamped to
    [0.5, 15.0]s and never allowed to sleep past the remaining budget; the
    budget is checked BEFORE sleeping, so a timeout never costs one more
    request than necessary. A status body may carry its own `poll_after_s`,
    which (clamped the same way) replaces the interval for the next iteration.
    """
    url = f"{publish_url.rstrip('/')}/upload/jobs/{job_id}"
    deadline = _monotonic() + budget_s
    poll = _poll_interval(poll_after_s, _DEFAULT_POLL_AFTER_S)
    while True:
        remaining = deadline - _monotonic()
        if remaining <= 0:
            raise PublishJobTimeout(job_id=job_id, report_id=report_id, waited_s=budget_s)
        time.sleep(min(poll, remaining))
        remaining = deadline - _monotonic()
        request_timeout = max(1, int(min(PUBLISH_JOB_POLL_TIMEOUT_S, remaining)))
        try:
            _status, raw = minds_request_with_status(
                url, api_key, verify=ssl_verify, timeout=request_timeout,
            )
            job = json.loads(raw)
        except urllib.error.HTTPError as e:
            # 4xx is final: the job record is gone (404, lifecycle or wrong
            # publish_url) or this key is no longer allowed to read it (401/403).
            # Waiting the budget out would only hide the real reason.
            if e.code < 500:
                raise PublishJobFailed(
                    e.code, f"job status request rejected: {e.reason}",
                    job_id=job_id, report_id=report_id,
                ) from e
            job = None
        except (urllib.error.URLError, ValueError, TimeoutError, OSError):
            job = None
        if job is not None:
            state = job.get("status")
            if state == "done":
                return job.get("result") or {}
            if state == "failed":
                err = job.get("error") or {}
                err_code = err.get("code")
                raise PublishJobFailed(
                    int(err.get("status_code") or 500), str(err.get("message") or "unknown error"),
                    job_id=job_id, report_id=job.get("report_id") or report_id,
                    code=err_code if isinstance(err_code, str) else None,
                )
            poll = _poll_interval(job.get("poll_after_s"), poll)


# Owner-side files that must never enter a published html-app bundle.
# `.published.json` in particular holds the artifact's plaintext access
# password (for the in-app eye-reveal) and must stay local; the generation
# inputs (PRD, tech spec, discovery state) are the user's working documents,
# not deliverables — they are hidden from `files[]` and must stay out of the
# public bundle for the same reason.
_BUNDLE_SKIP_NAMES = frozenset({PUBLISHED_FILENAME, REVISIONS_DIRNAME}) | GENERATION_INPUT_FILES

# PBKDF2 parameters for access passwords. Stdlib-only (no argon2 dep) so
# the same verification runs in the anton-services viewer Lambda without
# a native layer. Format: `pbkdf2_sha256$<iters>$<salt_b64>$<dk_b64>`.
_PBKDF2_ITERATIONS = 200_000


def hash_access_password(password: str) -> str:
    """One-way hash of an artifact access password for the public bundle.

    The plaintext is kept owner-side (in `.published.json`) for the
    in-app reveal; only this hash travels to anton-services, where the
    viewer Lambda recomputes it to verify a visitor's attempt.
    """
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    b64 = lambda b: base64.b64encode(b).decode("ascii")
    return f"pbkdf2_sha256${_PBKDF2_ITERATIONS}${b64(salt)}${b64(dk)}"


def _hash_matches_password(stored: object, password: str) -> bool:
    """True if `stored` is a `hash_access_password` hash of `password`.

    Only the exact current format counts, iteration count included, so a hash
    from older parameters or a hand-edited value is never sent again.
    """
    if not isinstance(stored, str):
        return False
    try:
        scheme, iterations, salt_b64, dk_b64 = stored.split("$")
        if scheme != "pbkdf2_sha256" or iterations != str(_PBKDF2_ITERATIONS):
            return False
        salt = base64.b64decode(salt_b64, validate=True)
        expected = base64.b64decode(dk_b64, validate=True)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _PBKDF2_ITERATIONS)
    except ValueError:
        return False
    return hmac.compare_digest(actual, expected)


def _normalize_emails(values) -> list[str]:
    """Strip + lowercase + de-dupe, preserving first-seen order."""
    seen: set[str] = set()
    out: list[str] = []
    for raw in values or []:
        email = str(raw).strip().lower()
        if email and email not in seen:
            seen.add(email)
            out.append(email)
    return out


def _reusable_password_hash(password: str, previous: dict | None) -> str | None:
    """The hash sent last time, while the password is still the same one.

    `previous` is the owner-side `.published.json` entry of the last publish.
    `hash_access_password` salts every call, and the artifact content host
    fingerprints the stored hash to revoke viewers' password grants, so a new
    hash on every re-publish would ask every viewer for the password again.
    A changed password, an entry that left password mode in between, or a
    stored hash that does not verify `password` gets a fresh hash.
    """
    if access_from_owner_side(previous) != {"mode": "password", "password": password}:
        return None
    stored = previous.get("password_hash")
    return stored if _hash_matches_password(stored, password) else None


def build_access_payload(
    access: dict | None,
    *,
    pwd_version: int = 1,
    access_version: int = 1,
    previous: dict | None = None,
) -> dict:
    """Translate the inbound access spec into the `/upload` ``access`` block.

    Input (from cowork-server, the caller) is one of::

        {"mode": "public"}                                          # or None
        {"mode": "password", "password": "plaintext"}
        {"mode": "restricted", "emails": [...], "org_allowed": bool}
        {"mode": "website"}                     # + "confirmed_by_owner": True on the owner's save

    Output (what travels to anton-services):

        {"mode": "public"}
        {"mode": "password", "password_hash": "pbkdf2_sha256$...", "pwd_version": N}
        {"mode": "restricted", "allowed_emails": [...], "org_allowed": bool, "access_version": N}
        {"mode": "website"} or {"mode": "website", "confirmed_by_owner": True}

    The plaintext password is hashed here and never forwarded. `previous` is
    the owner-side `.published.json` entry of the last publish: while the
    password is unchanged, the hash sent then is sent again (see
    `_reusable_password_hash`). Emails are normalized and forwarded as-is
    (auth compares them server-side) and never enter the zip bundle.
    """
    mode = (access or {}).get("mode", "public")
    if mode == "password":
        password = access["password"]
        return {
            "mode": "password",
            "password_hash": _reusable_password_hash(password, previous) or hash_access_password(password),
            "pwd_version": pwd_version,
        }
    if mode == "restricted":
        return {
            "mode": "restricted",
            "allowed_emails": _normalize_emails(access.get("emails")),
            "org_allowed": bool(access.get("org_allowed")),
            "access_version": access_version,
        }
    if mode == WEBSITE_MODE:
        return website_access(access, with_confirmation=True)
    return {"mode": "public"}

# Patterns that capture relative paths from HTML attributes and CSS url().
# A path may end in a `?query` or `#fragment`, which is not part of the file
# name; a `:` anywhere before it (a scheme) leaves the reference out.
_REF_PATTERNS = [
    re.compile(r'(?:src|href)\s*=\s*"([^":#?]+)(?:[?#][^"]*)?"', re.IGNORECASE),
    re.compile(r"(?:src|href)\s*=\s*'([^':#?]+)(?:[?#][^']*)?'", re.IGNORECASE),
    re.compile(r'url\(\s*["\']?([^"\':#?)]+)(?:[?#][^"\')]*)?["\']?\s*\)', re.IGNORECASE),
]
# `srcset` (on <img> and <picture><source>): comma-separated candidates, each
# a URL and an optional width or density.
# The patterns before ENG-5509, whose matches keep their old reach.
_LEGACY_REF_PATTERNS = [
    re.compile(r'(?:src|href)\s*=\s*"([^":#?]+)"', re.IGNORECASE),
    re.compile(r"(?:src|href)\s*=\s*'([^':#?]+)'", re.IGNORECASE),
    re.compile(r'url\(\s*["\']?([^"\':#?)]+)["\']?\s*\)', re.IGNORECASE),
]
_SRCSET_PATTERN = re.compile(r"""\bsrcset\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)


def _bundle_entries(
    root: Path, files: Iterable[Path], skip: frozenset[str]
) -> Iterator[tuple[Path, str]]:
    """Yield (resolved file, arcname) for each of *files* that may enter the
    published bundle. The arcname is the path as written, relative to *root*;
    the caller reads the resolved file, the one these checks were made on.

    Skipped: non-files, files written or resolving outside *root* (a symlink
    must not publish what it points to), files with a *skip* name on the
    path as written or as resolved, and Python bytecode (`is_bytecode_name`)
    on either path. Names match case-insensitively because on macOS
    `.PUBLISHED.json` opens `.published.json`.
    """
    real_root = root.resolve()
    folded = {name.casefold() for name in skip}
    for f in files:
        if not f.is_file() or not f.is_relative_to(root):
            continue
        try:
            target = f.resolve()
        except (OSError, RuntimeError):  # RuntimeError: symlink loop before 3.13
            continue
        if not target.is_relative_to(real_root):
            continue
        rel = f.relative_to(root)
        parts = rel.parts + target.relative_to(real_root).parts
        if not any(part.casefold() in folded or is_bytecode_name(part) for part in parts):
            yield target, rel.as_posix()


def _relative_refs(text: str, *, srcset: bool) -> Iterator[str]:
    """The relative references in *text*, without their `?query` or `#fragment`."""
    for pattern in _REF_PATTERNS:
        for match in pattern.finditer(text):
            yield match.group(1).strip()
    if srcset:
        for match in _SRCSET_PATTERN.finditer(text):
            for candidate in (match.group(1) or match.group(2) or "").split(","):
                url = candidate.strip().split(maxsplit=1)[0] if candidate.strip() else ""
                url = re.split(r"[?#]", url, maxsplit=1)[0]
                if url and ":" not in url:
                    yield url


def _find_referenced_files(html_path: Path) -> list[Path]:
    """Scan an HTML file for relative references and return them as written
    (normalized, not resolved), so a reference through a symlink keeps the
    name the page uses; `_bundle_entries` decides which ones are bundled.

    Also found: `srcset` candidates, references with a `?query` or
    `#fragment`, and the `url()` references inside a stylesheet the page
    links (one level, relative to the stylesheet). Those wider sources only
    reach files whose folder-relative path passes `bundle.is_reference_path`
    (the bundle's path rules with the media pages link); a reference the old
    patterns already found keeps its old reach."""
    try:
        html = html_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []

    parent = html_path.parent.resolve()
    refs: set[Path] = set()
    legacy = {
        m.group(1).strip() for pattern in _LEGACY_REF_PATTERNS for m in pattern.finditer(html)
    }

    def wider(path: Path) -> bool:
        try:
            return is_reference_path(path.relative_to(parent).as_posix())
        except ValueError:
            return False

    for ref in _relative_refs(html, srcset=True):
        # Skip absolute URLs, data URIs, anchors, protocol-relative
        if not ref or ref.startswith(("/", "http:", "https:", "data:", "//")):
            continue
        path = Path(os.path.normpath(parent / ref))
        if ref in legacy or wider(path):
            refs.add(path)

    for sheet in [r for r in refs if r.suffix.lower() == ".css"]:
        # Only a stylesheet inside the page's folder is read, never through a link.
        try:
            if not sheet.is_relative_to(parent) or sheet.is_symlink() or not sheet.is_file():
                continue
            if Path(os.path.realpath(sheet)) != sheet:
                continue
            css = sheet.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for match in _REF_PATTERNS[2].finditer(css):
            ref = match.group(1).strip()
            if not ref or ref.startswith(("/", "http:", "https:", "data:", "//")):
                continue
            path = Path(os.path.normpath(sheet.parent / ref))
            if wider(path):
                refs.add(path)

    return sorted(refs)


def _scrub_content(text: str, suffix: str = ".html") -> str:
    """Strip LLM API keys, DB credentials, key material and token shapes from
    text before it enters the archive (`datasources.scrub_outgoing_file`).

    *suffix* says how: code (`bundle.CODE_SUFFIXES`, the page by default) is
    scrubbed by shape only, so a script reads as written; a data file also
    loses the values its token-named keys hold."""
    for var in _LLM_SECRET_VARS:
        value = os.environ.get(var, "")
        if value:
            text = text.replace(value, "")
    return scrub_outgoing_file(text, code=suffix.lower() in CODE_SUFFIXES)


def _scrubbed_bytes(raw: bytes, suffix: str) -> bytes:
    """*raw* with credentials removed when *suffix* names a text file, or when
    the file decodes as UTF-8 whatever its name (a key in `notes.log` is
    still a key); other bytes (images, fonts) are kept as they are."""
    suffix = suffix.lower()
    if suffix not in _TEXT_EXTENSIONS:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw
        return _scrub_content(text, suffix).encode("utf-8")
    try:
        return _scrub_content(raw.decode("utf-8"), suffix).encode("utf-8")
    except UnicodeDecodeError:
        if suffix in _LEGACY_TEXT_EXTENSIONS:
            return _scrub_content(raw.decode("utf-8", errors="ignore"), suffix).encode("utf-8")
        return _scrub_content(
            raw.decode("utf-8", errors="surrogateescape"), suffix
        ).encode("utf-8", errors="surrogateescape")


def _write_entry(zf: zipfile.ZipFile, arc_name: str, data: bytes) -> None:
    """Every entry is written via a ZipInfo carrying a fixed date_time so the
    bundle bytes (and thus its md5) depend only on content + arcname, never on
    the current time or the source file's mtime."""
    zi = zipfile.ZipInfo(arc_name, date_time=_ZIP_EPOCH)
    zi.compress_type = zipfile.ZIP_DEFLATED
    zf.writestr(zi, data)


def _owner_side_name(arc_name: str) -> bool:
    """Whether a file the page references is one a published page must never
    carry, by its folder-relative name: a dot-file or dot-folder on the way
    (`.env`, `.git/`), one of anton's own top-level files (housekeeping,
    generation inputs, the preview's saved page state), bytecode, or a file
    named like a key, credential or database (`bundle.is_secret_name`). The
    reference scan reaches stylesheets, srcset and `?query` references, so
    every reference goes through this, flag or not."""
    parts = arc_name.split("/")
    return (
        any(part.startswith(".") or is_bytecode_name(part) for part in parts)
        or parts[0].casefold() in EXCLUDED_TOP_LEVEL
        or is_secret_name(parts[-1])
    )


def _write_scrubbed(zf: zipfile.ZipFile, src: Path, arc_name: str) -> None:
    """Add *src* to *zf* as *arc_name*, scrubbing credentials from text files."""
    if src.suffix.lower() in _LEGACY_TEXT_EXTENSIONS:
        data = _scrub_content(src.read_text(encoding="utf-8", errors="ignore"), src.suffix).encode("utf-8")
    else:
        data = _scrubbed_bytes(src.read_bytes(), src.suffix)
    _write_entry(zf, arc_name, data)


def _zip_page_bundle(page: Path, zf: zipfile.ZipFile, *, policy: "ReadPolicy | None" = None) -> None:
    """Write the bundle of the page *page* (`anton.core.artifacts.bundle`) into *zf*.

    The folder is the page's own; the page goes in as `index.html`, every
    other bundle file under its folder-relative path (a sibling named
    `index.html` is left out, as the page owns that name). Each file is read
    descriptor-relative without following a link, and every text file is
    scrubbed like the page. Raises `PublishBundleError` over a limit or for a
    page the rules refuse.

    Each file is read once (`bundle.iter_bundle`), checked against the hash
    and size the listing took, and counted against the bundle's total, so a
    file that grows or changes after the listing stops the publish instead of
    shipping bytes the caps never saw; one file is held in memory at a time.
    Under a sandbox *policy* the folder must be one the person's cells may
    read. Messages name files by their folder-relative path only.
    """
    folder = page.parent
    try:
        files = [
            f for f in bundle_files(folder, primary=page.name, policy=policy)
            if f.path == page.name or f.path != "index.html"
        ]
        for entry, raw in iter_bundle(folder, files, policy=policy):
            arc = "index.html" if entry.path == page.name else entry.path
            _write_entry(zf, arc, _scrubbed_bytes(raw, Path(entry.path).suffix))
    except BundleTooLarge as exc:
        raise PublishBundleError(
            f"This page's folder is too large to publish ({exc}). A published page may carry at most "
            "500 files, 15 MB per file and 50 MB in all: remove or shrink files in the artifact folder."
        ) from exc
    except BundleError as exc:
        raise PublishBundleError(f"This page's files could not be published: {exc}") from exc
    except OSError as exc:
        raise PublishBundleError(
            f"This page's files could not be published ({exc.strerror or type(exc).__name__})"
        ) from exc


def _in_artifact_folder(page: Path) -> bool:
    """Whether *page* sits in an artifact folder (one the store registered, with
    its `metadata.json`). Only then is the folder the page's own: a loose page
    in a workspace folder must not take every data file around it along."""
    try:
        return stat.S_ISREG(os.lstat(page.parent / METADATA_FILENAME).st_mode)
    except OSError:
        return False


def _zip_html(path: Path, *, multi_file: bool = False, policy: "ReadPolicy | None" = None) -> bytes:
    """Create a ZIP archive from an HTML file (with its siblings) or a directory.

    With *multi_file* (the `multi_file_artifacts` setting), an HTML file goes
    with its whole bundle: every file in its folder the bundle rules allow,
    whether or not the page names it. Without it, only the files the page
    references (`_find_referenced_files`) go with it.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if path.is_file() and multi_file and is_bundle_path(path.name) and _in_artifact_folder(path):
            _zip_page_bundle(path, zf, policy=policy)
        elif path.is_file():
            _write_scrubbed(zf, path, "index.html")
            # Bundle any referenced sibling files (JS, CSS, images, etc.)
            primary = path.resolve()
            refs = _find_referenced_files(path)
            parent = path.parent.resolve()
            for src, arc_name in _bundle_entries(parent, refs, _BUNDLE_SKIP_NAMES):
                if _owner_side_name(arc_name) or _owner_side_name(src.relative_to(parent).as_posix()):
                    continue
                # The primary page owns `index.html`, so a sibling under that
                # name would replace it. A self-reference keeps its duplicate
                # entry so existing bundles keep their md5.
                if arc_name != "index.html" or src == primary:
                    _write_scrubbed(zf, src, arc_name)
        else:
            # Directory — include all files except owner-side housekeeping
            # (e.g. `.published.json`, which holds the plaintext access
            # password and must never be published).
            for f, arc_name in _bundle_entries(path, sorted(path.rglob("*")), _BUNDLE_SKIP_NAMES):
                _write_scrubbed(zf, f, arc_name)
    return buf.getvalue()


def _load_artifact_metadata(artifact_dir: Path) -> Artifact | None:
    """Return the parsed Artifact for a directory, or None when no/invalid metadata."""
    meta_path = artifact_dir / "metadata.json"
    if not meta_path.is_file():
        return None
    try:
        return Artifact.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
    except Exception:
        return None


def _zip_fullstack(artifact_dir: Path) -> tuple[bytes, list[str]]:
    """Bundle backend.py, requirements.txt, static/, state_manifest.json and
    the vendored `anton_state` package into a zip.

    Returns (zip_bytes, included_arcnames). Text files are scrubbed.
    Non-content files are skipped (see `_bundle_entries`).
    """
    files = [
        artifact_dir / "backend.py",
        artifact_dir / "requirements.txt",
        *sorted((artifact_dir / "static").rglob("*")),
        artifact_dir / "state_manifest.json",
    ]
    buf = io.BytesIO()
    included: list[str] = []
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for f, arc_name in _bundle_entries(artifact_dir, files, _FULLSTACK_EXCLUDED):
            _write_scrubbed(zf, f, arc_name)
            included.append(arc_name)

        included.extend(_vendor_anton_state(zf))
    return buf.getvalue(), included


def _read_state_manifest(artifact_dir: Path) -> dict | None:
    """Parse state_manifest.json from the artifact dir, or None if absent.

    Included in the publish payload so the provisioning pipeline (subplan #4)
    can read the schema without unzipping the bundle.
    """
    path = artifact_dir / "state_manifest.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _state_key_shape(manifest: dict) -> tuple:
    """Normalised key schema (pk/sk name+type) for compatibility comparison."""
    def attr(a):
        return (a["name"], a.get("type", "S")) if a else None
    return (attr(manifest.get("pk")), attr(manifest.get("sk")))


def _warn_state_schema_change(artifact_dir: Path, manifest: dict) -> str | None:
    """Warn (non-blocking) if the key schema changed vs the last publish — on a
    shared table that orphans old data (no per-artifact key schema for AWS to
    reject). Read-only: does NOT write the snapshot (see _save_state_snapshot)."""
    snap = artifact_dir / _STATE_SNAPSHOT
    if not snap.is_file():
        return None
    try:
        prev = json.loads(snap.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None
    if _state_key_shape(prev) == _state_key_shape(manifest):
        return None
    warning = (
        "WARNING: state key schema changed since the last publish — existing "
        "stored data will become UNREACHABLE (its keys are encoded under the old "
        "schema). Migrations are out of scope in v1."
    )
    print(warning)
    return warning


def _save_state_snapshot(artifact_dir: Path, manifest: dict) -> None:
    """Record the just-published key schema for the next publish's comparison.
    Called ONLY after a successful /upload, so a failed publish doesn't hide the
    next real change."""
    (artifact_dir / _STATE_SNAPSHOT).write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _blocked_collection_drops(artifact_dir: Path, manifest: dict) -> set[str]:
    """Collections present in the last published manifest but missing from the new
    one — their stored data (keyed by artifact_id in the shared table) would be
    orphaned. Empty when there is no snapshot (first publish) or nothing was
    removed (adding a collection is safe)."""
    snap = artifact_dir / _STATE_SNAPSHOT
    if not snap.is_file():
        return set()
    try:
        prev = json.loads(snap.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return set()
    return set(prev.get("collections", [])) - set(manifest.get("collections", []))


def _vendor_anton_state(zf: zipfile.ZipFile) -> list[str]:
    """Copy the `anton_state` package into the bundle under `anton_state/`.

    The published artifact imports `anton_state` from its own directory (the
    runner puts the artifact dir on sys.path), so the SDK travels with the
    bundle — version-locked, offline, no index needed.
    """
    import anton_state

    pkg_dir = Path(anton_state.__file__).resolve().parent
    added: list[str] = []
    for f in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in f.parts:
            continue
        arc_name = f"anton_state/{f.relative_to(pkg_dir).as_posix()}"
        _write_scrubbed(zf, f, arc_name)
        added.append(arc_name)
    return added


def _collect_datasource_secrets(
    artifact: Artifact,
    vault: DataVault | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Resolve DS_*__FIELD secrets for an artifact's declared datasources.

    Returns (secrets, missing) where `missing` is the list of slugs whose
    vault entry could not be loaded. Caller decides how to surface that.

    `vault` lets a caller point at a non-default credential store (e.g.
    cowork-server, which keeps its vault at `~/.cowork/data-vault` rather
    than anton's default `~/.anton/data_vault`). Defaults to the local
    anton vault when not provided.
    """
    vault = vault or LocalDataVault()
    secrets: dict[str, str] = {}
    missing: list[str] = []
    for ref in artifact.datasources:
        # The same resolver a local launch uses, so launch and publish agree
        # on what a backend gets: no `_` bookkeeping, no MCP secrets.
        env = vault.env_for(ref.engine, ref.name)
        if env is None:
            missing.append(ref.slug)
            continue
        secrets.update(env)
    return secrets, missing


def _withheld_datasource_secrets(artifact: Artifact, vault: DataVault | None = None) -> list[str]:
    """The DS_* names an artifact's datasources would have had but don't get
    (an MCP connection's token), so publishing can say why the backend lacks them."""
    vault = vault or LocalDataVault()
    names: list[str] = []
    for ref in artifact.datasources:
        for key in withheld_fields(vault.read_record(ref.engine, ref.name)):
            names.append(f"{ref.env_prefix}__{key.upper()}")
    return names


def publish(
    file_path: Path,
    *,
    api_key: str,
    report_id: str | None = None,
    publish_url: str = DEFAULT_PUBLISH_URL,
    ssl_verify: bool = True,
    password: str | None = None,
    pwd_version: int = 1,
    access: dict | None = None,
    access_version: int = 1,
    artifact_key: str | None = None,
    title: str | None = None,
    vault: DataVault | None = None,
    previous_access: dict | None = None,
    job_budget_s: float = PUBLISH_JOB_BUDGET_S,
    on_job_accepted: Callable[[dict], None] | None = None,
    multi_file: bool = False,
    policy: "ReadPolicy | None" = None,
) -> dict:
    """Zip and upload an HTML file/directory or a fullstack artifact directory.

    For fullstack artifacts (metadata.json with type ∈ FULLSTACK_ARTIFACT_TYPES)
    bundles backend.py + static/ + requirements.txt and resolves DS_*__FIELD
    secrets from the local data vault for each declared datasource. Secrets
    travel in the JSON body alongside the zip, not inside it.

    Args:
        report_id: If provided, updates an existing report (new version).
                   If None, creates a new report.
        password: If provided, the artifact is published as password-
                  protected. Only a one-way hash is sent to anton-services
                  (which gates access in the viewer Lambda); the caller is
                  responsible for storing the plaintext owner-side.
        pwd_version: Monotonic version bumped whenever the password
                  changes, so previously issued access cookies invalidate.
        access: Structured access spec, mutually exclusive with `password`:
                  {"mode": "public"} |
                  {"mode": "password", "password": "..."} |
                  {"mode": "restricted", "emails": [...], "org_allowed": bool} |
                  {"mode": "website"} (+ "confirmed_by_owner": True).
                  When omitted, a bare `password=` is mapped to password mode.
                  See `build_access_payload` for the outbound shape.
        access_version: Monotonic version bumped whenever the restricted list/
                  org flag changes, invalidating previously issued grants.
        artifact_key: Stable ``artifact/<uuid>`` identity shared by the draft,
                  every published version, and its comment threads.
        title: The name the shared page shows instead of its `<title>`.
        vault: Credential store to resolve datasource secrets from. Defaults
                  to anton's local vault (`~/.anton/data_vault`); cowork-server
                  passes its own vault so published secrets match where the
                  connection credentials were actually saved.
        previous_access: The owner-side `.published.json` entry of this
                  artifact's last publish, or None. In password mode its
                  `password_hash` is sent again while the password is the
                  same (see `build_access_payload`).
        job_budget_s: How long to wait for an asynchronously accepted (202)
                  publish before raising PublishJobTimeout.
        on_job_accepted: Called with the 202 body as soon as the server
                  accepts the job, before polling starts.
        multi_file: The `multi_file_artifacts` setting (ENG-5509). On, a
                  static page goes with every file of its bundle
                  (`anton.core.artifacts.bundle`), text files scrubbed;
                  off, with the files the page references.
        policy:   The session's sandbox read policy (`sandbox.read_policy_of`):
                  with *multi_file*, the bundle is read only where the
                  person's own cells may read.

    Response keys (HTML path): user_prefix, report_id, md5, view_url, version, files.
    In password mode the dict also carries `password_hash`, the hash that was
    sent, for the caller to store next to `access_password`. It is owner-side
    only: callers must not forward the result dict to clients or logs.

    Raises:
        PublishBundleError: with *multi_file*, the page's bundle is over a
                  limit or breaks the bundle rules; nothing was uploaded.
        ArtifactOwnedByOtherUserError: the service answered 409
                  `artifact_owned_by_other_user` — another owner holds
                  `report_id`. Do not retry without `report_id`.
        ArtifactShareOrgRequiredError: the service answered 403
                  `share_org_required`: this account may not newly share
                  the artifact with everyone in its organization. Do not
                  retry with a wider audience.
        urllib.error.HTTPError: any other answer the service refused the
                  upload with. Its reason is the body's `error` when it has
                  one, and its body reads again (`_upload_error`).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Path not found: {file_path}")

    payload_dict: dict = {}
    withheld: list[str] = []
    state_manifest = None

    artifact = _load_artifact_metadata(file_path) if file_path.is_dir() else None
    if artifact is not None and artifact.type in FULLSTACK_ARTIFACT_TYPES:
        zipped, _included = _zip_fullstack(file_path)
        secrets, missing = _collect_datasource_secrets(artifact, vault)
        withheld = _withheld_datasource_secrets(artifact, vault)
        payload_dict["artifact_type"] = artifact.type
        payload_dict["artifact_id"] = artifact.id
        payload_dict["secrets"] = secrets
        payload_dict["python_version"] = f"{sys.version_info.major}.{sys.version_info.minor}"
        # Ask the server to build in the background: pip install
        # for heavy dependencies exceeds API Gateway's 29s limit. Static
        # reports stay synchronous — one request, sub-second. An older server
        # ignores the flag and answers 200, handled below.
        payload_dict["async"] = True
        state_manifest = _read_state_manifest(file_path)
        if state_manifest is not None:
            _warn_state_schema_change(file_path, state_manifest)  # before upload
            dropped = _blocked_collection_drops(file_path, state_manifest)
            if dropped:
                raise StatePublishBlocked(
                    f"Collections {sorted(dropped)} exist in the published version "
                    f"but are missing from the new schema — their stored data would "
                    f"be orphaned. Unpublish the artifact and publish again with the "
                    f"new schema (the old data is not migrated)."
                )
            payload_dict["state_manifest"] = state_manifest
        if missing:
            payload_dict["missing_datasources"] = missing
        artifact_key = artifact_key or artifact_key_for(artifact.id)
    else:
        zipped = _zip_html(file_path, multi_file=multi_file, policy=policy)
        # A static artifact publishes its primary *file*, not its folder, so the
        # identity sits in the metadata.json next to that file. Derive it here
        # too: otherwise only fullstack publishes carry `artifact_key` and the
        # upload lambda locks static artifacts to the legacy
        # `{user_dir}/{report_id}` key, detaching them from their drafts and
        # comment threads. cowork-server passes the key explicitly, so this only
        # covers a direct anton publish.
        # Only the artifact root is consulted (a file's own folder), never an
        # ancestor: publishing one page out of an artifact would otherwise mint
        # a second report under the same key, and the auth rule is per key.
        if not artifact_key:
            owner = artifact if file_path.is_dir() else _load_artifact_metadata(file_path.parent)
            if owner is not None:
                artifact_key = artifact_key_for(owner.id)

    payload_dict["file_payload"] = base64.b64encode(zipped).decode()
    del zipped  # the base64 copy in payload_dict is the one that ships
    if report_id:
        payload_dict["report_id"] = report_id
    if artifact_key:
        payload_dict["artifact_key"] = artifact_key
    if title:
        payload_dict["title"] = title
    # Access control: send the hash (never the plaintext) and, for restricted
    # mode, the normalized email list + org flag (auth is the source of truth;
    # neither the list nor the password plaintext enters the zip bundle). A
    # `public` mode clears any prior protection on re-publish.
    #
    # Backward-compat: a bare `password=` (no `access=`) maps to password mode.
    if access is None and password:
        access = {"mode": "password", "password": password}
    access_payload = build_access_payload(
        access, pwd_version=pwd_version, access_version=access_version,
        previous=previous_access,
    )
    payload_dict["access"] = access_payload

    try:
        status, raw = _post_upload(publish_url, api_key, payload_dict, ssl_verify)
    except urllib.error.HTTPError as err:
        raised = _upload_error(err)
        if raised is err:
            raise
        raise raised from err
    # The encoded bundle is no longer needed; drop the last reference before a
    # poll that may hold this frame for minutes (cowork-server publishes in
    # threads).
    del payload_dict
    if status == 202:
        accepted = json.loads(raw)
        if on_job_accepted is not None:
            on_job_accepted(accepted)
        result = _wait_for_publish_job(
            publish_url, accepted["job_id"], api_key,
            budget_s=job_budget_s, ssl_verify=ssl_verify,
            poll_after_s=accepted.get("poll_after_s"),
            report_id=accepted.get("report_id"),
        )
    else:
        result = json.loads(raw)
    # Upload succeeded (the POST raises on HTTP errors, the job poll raises on
    # a failed job): record the published key schema so the next publish can
    # warn on an incompatible change.
    if state_manifest is not None:
        _save_state_snapshot(file_path, state_manifest)
    if "password_hash" in access_payload:
        result["password_hash"] = access_payload["password_hash"]
    if withheld:
        result["withheld_secrets"] = withheld
    return result


def list_published(
    *,
    api_key: str,
    publish_url: str = DEFAULT_PUBLISH_URL,
    ssl_verify: bool = True,
) -> list[dict]:
    """List all published reports for the authenticated user.

    Returns list of dicts with keys: md5, title, view_url, files, last_modified, uploaded_at
    """
    url = f"{publish_url.rstrip('/')}/list"
    raw = minds_request(url, api_key, method="GET", verify=ssl_verify)
    data = json.loads(raw)
    return data.get("reports", [])


def unpublish(
    md5: str,
    *,
    api_key: str,
    publish_url: str = DEFAULT_PUBLISH_URL,
    ssl_verify: bool = True,
) -> dict:
    """Delete a published report by its md5 hash. User is derived from the token.

    Returns dict with keys: deleted, md5, files_deleted
    """
    url = f"{publish_url.rstrip('/')}/delete/{md5}"
    raw = minds_request(url, api_key, method="DELETE", verify=ssl_verify)
    return json.loads(raw)


def list_versions(
    report_id: str,
    *,
    api_key: str,
    publish_url: str = DEFAULT_PUBLISH_URL,
    ssl_verify: bool = True,
) -> dict:
    """List a published report's version history. User is derived from the token.

    Returns dict with keys: report_id, current_md5, artifact_type, title,
    versions (list of {md5, published_at, title}).
    """
    url = f"{publish_url.rstrip('/')}/versions/{report_id}"
    raw = minds_request(url, api_key, method="GET", verify=ssl_verify)
    return json.loads(raw)


def activate_version(
    report_id: str,
    md5: str,
    *,
    api_key: str,
    publish_url: str = DEFAULT_PUBLISH_URL,
    ssl_verify: bool = True,
) -> dict:
    """Make an existing version live (rollback): flip current_md5 to `md5`.

    Static reports only — the service rejects fullstack apps with HTTP 409.
    Returns dict with keys: report_id, current_md5, view_url.
    """
    url = f"{publish_url.rstrip('/')}/activate/{report_id}"
    payload = json.dumps({"md5": md5}).encode()
    raw = minds_request(url, api_key, method="POST", payload=payload, verify=ssl_verify)
    return json.loads(raw)


_REPORT_ID_RE = re.compile(r"[A-Za-z0-9_-]+")


def set_title(
    report_id: str,
    title: str,
    *,
    artifact_key: str | None,
    api_key: str,
    publish_url: str = DEFAULT_PUBLISH_URL,
    ssl_verify: bool = True,
    timeout: int = DEFAULT_REQUEST_TIMEOUT_S,
) -> dict:
    """Set the title a published artifact's page shows, without republishing.

    `artifact_key` must match the report's: the service refuses a report_id
    that belongs to another artifact. Returns dict with keys: report_id, title.
    """
    # The id may come from a record the agent can write: only the service's
    # id alphabet, so it stays one path segment and is never `.` or `..`.
    if not isinstance(report_id, str) or not _REPORT_ID_RE.fullmatch(report_id):
        raise ValueError(f"Invalid report id: {report_id!r}")
    url = f"{publish_url.rstrip('/')}/a/{quote(report_id, safe='')}/_title"
    payload = json.dumps({"title": title, "artifact_key": artifact_key}).encode()
    _status, raw = minds_request_with_status(
        url, api_key, method="POST", payload=payload, verify=ssl_verify, timeout=timeout,
    )
    return json.loads(raw)


def published_artifact_name(
    published_dir: Path, published_key: str, container_dirs: list[Path]
) -> str | None:
    """The artifact's name when (`published_dir`, `published_key`) is its own
    page, else None.

    The artifact is the nearest folder with a metadata.json, climbing no higher
    than `container_dirs`. Its own page is the one resolve_publish_target picks
    for that folder (the primary, which may sit in a subfolder, else its first
    page); another page in it, or a loose file, keeps its page title.
    """
    root = _artifact_root_for(published_dir / published_key, container_dirs)
    artifact = _load_artifact_metadata(root)
    if artifact is None or not artifact.name:
        return None
    _target, own_dir, own_key, _fullstack = resolve_publish_target(root, [])
    if own_key != published_key or os.path.realpath(own_dir) != os.path.realpath(published_dir):
        return None
    return artifact.name
