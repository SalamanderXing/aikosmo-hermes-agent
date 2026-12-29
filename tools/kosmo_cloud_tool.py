"""Customer Cloud tools: reads, this conversation's uploads, and kosmo-cli pinned to the customer's hotels. No shell, arbitrary URL, database or service credentials."""
import json
import logging
import os
import re
import shlex
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener, HTTPRedirectHandler

from gateway.session_context import (
    kosmo_attachment_root,
    kosmo_cli_access_token,
    kosmo_cli_restricted_hotel_slugs,
)
from tools.registry import registry


logger = logging.getLogger(__name__)


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def cloud_read(args, **kwargs):
    token = kosmo_cli_access_token.get()
    if not token:
        return json.dumps({"error": "Please sign in to Cloud again."})
    resource = args.get("resource")
    slug = args.get("slug")
    if resource not in {"properties", "property", "knowledge"}:
        return json.dumps({"error": "Unknown read capability."})
    if resource != "properties" and (not isinstance(slug, str) or not slug):
        return json.dumps({"error": "Choose a property first."})
    query = {"resource": resource}
    if slug:
        query["slug"] = slug
    # Fixed trusted origin, never a model argument. Redirects cannot forward JWTs.
    origin = os.environ.get("KOSMO_CLI_INTERNAL_API_BASE_URL", "http://127.0.0.1:8080/internal").rstrip("/").removesuffix("/internal")
    request = Request(
        origin + "/staff/kosmi-assistant/read?" + urlencode(query),
        headers={"Authorization": "Bearer " + token, "Accept": "application/json"},
        method="GET",
    )
    try:
        with build_opener(NoRedirect()).open(request, timeout=20) as response:
            payload = response.read(100_001)
            if len(payload) > 100_000:
                logger.warning("Cloud read exceeded response limit: resource=%s", resource)
                return json.dumps({"error": "This result is too large. Ask about a smaller set of information."})
            return payload.decode("utf-8")
    except HTTPError as error:
        logger.warning("Cloud read failed: resource=%s status=%s", resource, error.code)
        if error.code in {401, 403, 404}:
            return json.dumps({"error": "This information is not available to your account. Sign in again if your session expired."})
        return json.dumps({"error": "Cloud information is temporarily unavailable. Please try again."})
    except (URLError, TimeoutError, UnicodeError) as error:
        logger.warning("Cloud read unavailable: resource=%s error_type=%s", resource, type(error).__name__)
        return json.dumps({"error": "Cloud information is temporarily unavailable. Please try again."})


registry.register(
    name="cloud_read",
    toolset="kosmo-cloud-customer",
    schema={
        "name": "cloud_read",
        "description": "Read your AI Kosmo properties, one property's details, or its saved knowledge. Knowledge returns its first page. Never changes data. Ask which property when unclear.",
        "parameters": {
            "type": "object",
            "properties": {
                "resource": {"type": "string", "enum": ["properties", "property", "knowledge"]},
                "slug": {"type": "string", "description": "Property slug from the current page or properties read; required for property and knowledge."},
            },
            "required": ["resource"],
            "additionalProperties": False,
        },
    },
    handler=cloud_read,
    description="Caller-bound customer Cloud reads",
)


_PDF_RENDER_TIMEOUT_SECONDS = 60
# Each render may use up to kosmo_pdf_pages.MEMORY_LIMIT_BYTES beside the gateway: one at a time.
_pdf_render_slot = threading.Lock()
# A waiting turn occupies one of the gateway's concurrent runs, so it gives up soon; a render takes about a second.
_PDF_RENDER_SLOT_WAIT_SECONDS = 3
_PROTECTED = ("This file is protected with a password, so it cannot be opened. Tell the customer that, and ask for a "
              "copy without a password.")
_DAMAGED = ("This file is damaged or incomplete, so it cannot be opened. Tell the customer that, and ask them to export "
            "or save it again and upload the new copy.")

_UNREADABLE_SCAN = ("This PDF contains scanned pages (pictures without text) and could NOT be read. Tell the customer that, "
                    "and ask for the original document with selectable text or for the text itself.")
_PAGES_NOT_SHOWN = ("The pages of this PDF could NOT be shown as images. Read its text by calling again without page. What is "
                    "missing there was not read: tell the customer that, and ask for that part as selectable text.")


def _pdf_pages(path: Path, first_page: int, not_shown: str):
    """Pages of a PDF as images for the model: because it asked for them, or because the text cannot be extracted.

    One scanned page makes the extractor refuse the whole document, so every page in range is shown, not
    only the scanned ones. Returns the multimodal tool result, or the error to report. ``not_shown`` is the
    error when there are no images, also for a model without image input: it must say what was NOT read."""
    if not _pdf_render_slot.acquire(timeout=_PDF_RENDER_SLOT_WAIT_SECONDS):
        return json.dumps({"error": "Other documents are being read right now. Try this one again in a minute."})
    try:
        completed = subprocess.run(
            [sys.executable, "-I", str(Path(__file__).with_name("kosmo_pdf_pages.py")), str(path), str(first_page)],
            env={}, capture_output=True, text=True, stdin=subprocess.DEVNULL,
            timeout=_PDF_RENDER_TIMEOUT_SECONDS, check=True)
        result = json.loads(completed.stdout)
    except (subprocess.SubprocessError, ValueError) as error:
        logger.warning("Customer PDF pages could not be rendered: %s", type(error).__name__)
        return json.dumps({"error": not_shown})
    finally:
        _pdf_render_slot.release()
    if "error" in result:
        logger.warning("Customer PDF could not be opened: %s", result["error"])
        return json.dumps({"error": _PROTECTED if result["error"] == "protected" else _DAMAGED})
    total, first, last = result["total"], result["first"], result["last"]
    if first > total:
        return json.dumps({"error": f"This document has {total} pages."})
    shown = f"page {first}" if first == last else f"pages {first} to {last}"
    note = f"Below: {shown} of {total} of this PDF, as images. Read them there."
    if last < total:
        note += f" The rest is NOT shown yet: call again with page={last + 1}."
    # Hermes may resend this without its images when a route turns out not to take them.
    note += (" If you see no page images here, the pages were NOT read: say so and ask for selectable text. Say so too "
             "if something is not legible, instead of guessing.")
    images = [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{page}"}} for page in result["pages"]]
    return {
        "_multimodal": True,
        "content": [{"type": "text", "text": note}, *images],
        "text_summary": json.dumps({"error": not_shown}),
    }


# The whole answer as the model receives it. Above the result limit (100,000), or as the largest of one batch
# above the turn budget (200,000), Hermes replaces it by a short preview that points to a tool customers do not
# have. A message takes 5 uploads: all of them, read at once, stay below that budget.
_ATTACHMENT_MAX_ANSWER_CHARS = 38_000
_ATTACHMENT_ENVELOPE_CHARS = 500  # keys, counts and the hint around the content


def _attachment_answer(result: dict, offset: int) -> str:
    """The lines that fit, and where to go on. A line always fits: the per-line cap is far below the limit."""
    from tools.file_operations_common import normalize_read_pagination
    answer = {key: result[key] for key in ("content", "total_lines", "truncated", "next_offset", "hint") if key in result}
    lines = result.get("content", "").split("\n")
    room, shown = _ATTACHMENT_MAX_ANSWER_CHARS - _ATTACHMENT_ENVELOPE_CHARS, 0
    for line in lines:
        room -= len(json.dumps(line + "\n", ensure_ascii=False)) - 2
        if room < 0:
            break
        shown += 1
    if shown < len(lines):
        next_offset = int(lines[shown].split("|", 1)[0])  # its own line number
    elif result.get("truncated"):
        next_offset = result.get("next_offset") or sum(normalize_read_pagination(offset))
    else:
        return json.dumps(answer, ensure_ascii=False)
    answer.update(content="\n".join(lines[:shown]), truncated=True, next_offset=next_offset, hint=(
        f"NOT the whole document: lines {offset} to {next_offset - 1} of {result['total_lines']}. "
        f"Call again with offset={next_offset} to go on."))
    return json.dumps(answer, ensure_ascii=False)


def cloud_read_attachment(args, **kwargs):
    root = kosmo_attachment_root.get()
    if not root or not kosmo_cli_access_token.get():
        return json.dumps({"error": "Attachments are not available in this conversation."})
    path = args.get("path")
    offset = args.get("offset", 1)
    page = args.get("page", 1)
    if not isinstance(path, str) or not path or type(offset) is not int or offset < 1 or type(page) is not int or page < 1:
        return json.dumps({"error": "Choose an attached file and a positive line offset or page."})
    try:
        candidate = Path(path)
        resolved = candidate.resolve()
        if candidate.is_symlink() or resolved.parent != Path(root).resolve() or not resolved.is_file():
            return json.dumps({"error": "This file is not an attachment in this conversation."})
        is_pdf = resolved.suffix.lower() == ".pdf"
        if "page" in args:
            if not is_pdf:
                return json.dumps({"error": "page is for PDFs only. Read this file without page; offset goes on in it."})
            return _pdf_pages(resolved, page, _PAGES_NOT_SHOWN)
        from tools.file_tools import read_file_tool
        from tools.file_tools_read_tracking import programmatic_file_read
        # A repeated read answers with the text again, not with read_file's "unchanged" stub or its block: a customer
        # comes back to a file, and an answer the turn budget replaced must stay readable.
        with programmatic_file_read():
            result = json.loads(read_file_tool(str(resolved), offset=offset, task_id=kwargs.get("task_id", "default")))
        if "error" in result:
            # The extractor's reason names its exception type; the file name and content stay out of the log.
            reason = re.search(r"\b(\w+Error): ", result["error"])
            logger.warning("Customer attachment extraction failed: %s", reason.group(1) if reason else "unknown")
            if is_pdf:
                return _pdf_pages(resolved, 1, _UNREADABLE_SCAN)
            if reason and reason.group(1) == "EncryptedError":
                return json.dumps({"error": _PROTECTED})
            if reason and reason.group(1) == "MalformedError":
                return json.dumps({"error": _DAMAGED})
            return json.dumps({"error": "This attachment could not be read. Try a text version or a different file."})
        return _attachment_answer(result, offset)
    except (OSError, ValueError):
        logger.warning("Customer attachment read failed", exc_info=True)
        return json.dumps({"error": "This attachment could not be read. Try uploading it again."})


registry.register(
    name="cloud_read_attachment",
    toolset="kosmo-cloud-customer",
    schema={
        "name": "cloud_read_attachment",
        "description": "Read a document uploaded in this conversation. Use the path from its attached-file reference. Supports text, PDF and Office documents; images are visible directly. Only this conversation's uploads can be read. Never changes files. Follow pagination hints for large documents. A PDF comes back as text; one with scanned pages comes back as page images, a few pages per call. When the text of a PDF has gaps or a warning that pages have no text, call again with page to see those pages as images: that is the only way here, other tools such a warning names are not available.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path from the uploaded document's @file reference."},
                "offset": {"type": "integer", "minimum": 1, "description": "First line to read, starting at 1."},
                "page": {"type": "integer", "minimum": 1, "description": "PDF only: show pages as images instead of text, from this page on, starting at 1. Leave it out to read the text."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    handler=cloud_read_attachment,
    description="Read documents uploaded in the current Cloud conversation",
)


# ---------------------------------------------------------------------------
# kosmo_cli: the staff CLI, pinned to the customer's own properties.
#
# No shell is involved: the command line is split into argv and `bun kosmo-cli`
# is spawned directly, in the customer profile (REST-only, caller-authenticated,
# hotel-guarded; see apps/backend/scripts/kosmo-cli/profile.ts). The process
# environment is rebuilt from an allowlist so the run's own credential and
# hotel scope are the only caller-specific values, and local paths are limited
# to this conversation's uploads.
# ---------------------------------------------------------------------------

_KOSMO_CLI_TIMEOUT_SECONDS = 600
_KOSMO_CLI_MAX_OUTPUT_CHARS = 60_000
# Non-secret host settings the CLI needs to boot and reach the API.
_KOSMO_CLI_PASSTHROUGH_ENV = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "NODE_ENV",
    "BUN_INSTALL",
    "BUN_INSTALL_BIN",
    "BUN_RUNTIME_TRANSPILER_CACHE_PATH",
    # dotenvx needs the production key to decrypt the checked-in env file; the
    # customer profile never prints configuration and has no shell to read it.
    "DOTENV_PRIVATE_KEY_PRODUCTION",
    "KOSMO_CLI_INTERNAL_API_BASE_URL",
    "KOSMO_CLI_STAFF_API_BASE_URL",
)
# Flags whose value kosmo-cli reads (or, for -o, writes) as a local file.
_PATH_FLAGS = {
    "--content-file", "--value-file", "--answer-file", "--question-file", "--request-file", "--upload", "-o", "--output",
}
_OUTPUT_FLAGS = {"-o", "--output"}
# Search snapshots: files named by the value under the CLI's home, a staff debugging aid.
_SNAPSHOT_FLAGS = {"--save", "--diff"}
# Flags whose value is free text, a page URL or a site path, never a local file: `--new "/rooms ..."` or
# `--include /apartments/` must not be mistaken for a file reference.
_TEXT_FLAGS = {
    "--old", "--new", "--description", "-q", "--question", "-a", "--answer", "--summary", "--quote",
    "--subject", "--details", "--contains", "--message-search", "--search", "--url", "--include", "--exclude",
}
# Commands whose fifth word is a page of the hotel's own website (`/apartments/` or a full URL), resolved by
# the backend against the hotel's site: `hotel <slug> website read <url-or-path>`,
# `hotel <slug> sources refresh <url-or-path>`.
_WEBSITE_PAGE_COMMANDS = {("website", "read"), ("sources", "refresh")}
_JWT_LIKE = re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")


def _kosmo_cli_repo() -> str:
    return os.environ.get("HERMES_CWD") or os.environ.get("KOSMO_CLI_REPO", "/data/repo")


_FLAG = re.compile(r"^--?[A-Za-z]")


def _split_inline_flag(token: str) -> list[str]:
    """`--content-file=/x` is `--content-file /x` to the CLI's parsers, so the guard reads it the same way."""
    if "=" in token and _FLAG.match(token):
        return token.split("=", 1)
    return [token]


def _names_local_file(cwd: str, token: str) -> bool:
    """A bare word the CLI would open as a file (`upload .env.production`) from its working directory."""
    joined = os.path.join(cwd, token)
    return os.path.isfile(joined) or os.path.islink(joined)


def _kosmo_cli_reject_paths(argv: list[str], attachment_root: str | None, cwd: str) -> str | None:
    """Only this conversation's uploads may be referenced as local files.

    Relative paths resolve against `cwd`, the directory kosmo-cli runs in, as the CLI itself resolves them.
    """
    allowed_root = Path(attachment_root).resolve() if attachment_root else None
    tokens = [part for token in argv for part in _split_inline_flag(token)]
    website_page = 4 if tokens[:1] == ["hotel"] and tuple(tokens[2:4]) in _WEBSITE_PAGE_COMMANDS else None
    for index, token in enumerate(tokens):
        previous = tokens[index - 1] if index > 0 else ""
        if previous in _OUTPUT_FLAGS:
            return "Saving to files is not available in this conversation."
        if token in _SNAPSHOT_FLAGS and previous not in _TEXT_FLAGS:
            return "Search snapshots are not available in this conversation."
        if previous in _PATH_FLAGS:
            # `--upload <field>=<source>`: only an attached image; a URL stays refused (the backend would fetch it).
            candidate = token.split("=", 1)[1] if previous == "--upload" and "=" in token else token
        elif previous in _TEXT_FLAGS or index == website_page:
            continue
        elif token.startswith(("/", "./", "../", "~")) or (not _FLAG.match(token) and _names_local_file(cwd, token)):
            candidate = token
        else:
            continue
        path = Path(cwd, Path(candidate).expanduser())
        try:
            resolved = path.resolve()
        except (OSError, RuntimeError):
            return "That file is not an attachment in this conversation."
        if (
            allowed_root is None
            or path.is_symlink()
            or resolved.parent != allowed_root
            or not resolved.is_file()
        ):
            return "That file is not an attachment in this conversation. Upload it here first."
    return None


def _kosmo_cli_env(token: str, slugs: tuple[str, ...], home: str) -> dict[str, str]:
    env = {key: os.environ[key] for key in _KOSMO_CLI_PASSTHROUGH_ENV if os.environ.get(key)}
    env.update(
        {
            "HOME": home,
            "NO_COLOR": "1",
            "FORCE_COLOR": "0",
            "I18NEXT_NO_SUPPORT_NOTICE": "1",
            "KOSMO_CLI_PROFILE": "customer",
            "KOSMO_CLI_AUTH_ACCESS_TOKEN": token,
            "KOSMO_CLI_RESTRICTED_HOTEL_SLUGS": ",".join(slugs),
        }
    )
    return env


def kosmo_cli(args, **kwargs):
    token = kosmo_cli_access_token.get()
    slugs = kosmo_cli_restricted_hotel_slugs.get()
    if not token or slugs is None:
        return json.dumps({"error": "Please sign in to Cloud again."})
    if not slugs:
        return json.dumps({"error": "No property is linked to this account yet. Contact AI Kosmo support."})
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        return json.dumps({"error": "Give the kosmo-cli command to run, e.g. `hotel <slug> knowledge`."})
    try:
        argv = shlex.split(command)
    except ValueError:
        return json.dumps({"error": "That command line could not be parsed. Check the quotes."})
    # Accept the documented spelling as well as bare arguments.
    if argv[:2] == ["bun", "kosmo-cli"]:
        argv = argv[2:]
    elif argv[:1] == ["kosmo-cli"]:
        argv = argv[1:]
    if not argv:
        return json.dumps({"error": "Give the kosmo-cli command to run, e.g. `hotel <slug> knowledge`."})
    if any("\x00" in token_ for token_ in argv):
        return json.dumps({"error": "Invalid command."})
    repo = _kosmo_cli_repo()
    rejection = _kosmo_cli_reject_paths(argv, kosmo_attachment_root.get(), repo)
    if rejection:
        return json.dumps({"error": rejection})
    with tempfile.TemporaryDirectory(prefix="kosmi-customer-cli-") as home:
        try:
            completed = subprocess.run(
                # --silent: bun echoes the script's command line (every argument, multi-line values
                # included) to stderr, which reached the customer's output after the CLI's own answer.
                ["bun", "run", "--silent", "kosmo-cli", *argv],
                cwd=repo,
                env=_kosmo_cli_env(token, slugs, home),
                capture_output=True,
                text=True,
                timeout=_KOSMO_CLI_TIMEOUT_SECONDS,
                stdin=subprocess.DEVNULL,
                check=False,  # the exit code is part of the result the model reads
            )
        except subprocess.TimeoutExpired:
            logger.warning("Customer kosmo-cli timed out: %s", argv[:2])
            return json.dumps({"error": "This request took too long. Try a narrower question."})
        except OSError:
            logger.warning("Customer kosmo-cli could not start", exc_info=True)
            return json.dumps({"error": "The property tools are temporarily unavailable. Please try again."})
    output = _scrub_kosmo_cli_output((completed.stdout or "") + ("\n" + completed.stderr if completed.stderr else ""))
    truncated = len(output) > _KOSMO_CLI_MAX_OUTPUT_CHARS
    if truncated:
        output = output[:_KOSMO_CLI_MAX_OUTPUT_CHARS]
    return json.dumps(
        {
            "exit_code": completed.returncode,
            "output": output.strip(),
            **({"truncated": True, "hint": "Narrow the command (add --limit, a query, or --json) to see the rest."} if truncated else {}),
        }
    )


_NOISE_LINES = (
    "[MISSING_ENV_FILE]",
    "[dotenvx@",
    "i18next is made possible",
    "[VoiceConfig]",
    "Command failed with exit code",
    'error: script "kosmo-cli" exited',
)


def _scrub_kosmo_cli_output(text: str) -> str:
    lines = [line for line in text.splitlines() if not any(marker in line for marker in _NOISE_LINES)]
    return _JWT_LIKE.sub("[redacted]", "\n".join(lines))


registry.register(
    name="kosmo_cli",
    toolset="kosmo-cloud-customer",
    schema={
        "name": "kosmo_cli",
        "description": (
            "Run one AI Kosmo property command for this customer (their properties only). "
            "Start with `help` to see the available commands, then read (`hotel <slug> knowledge`, `hotel <slug> chats`, "
            "`skills show <slug> <name>` ...) before changing anything (`hotel <slug> kosmo-web --set ...`, `skills patch ...`, "
            "`qa-documents add ...`, `hotel <slug> knowledge source upload <attachment path>`). Add --json for machine-readable output. "
            "Never describe the command itself to the customer; explain the outcome in their terms."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Arguments after `bun kosmo-cli`, e.g. `hotel my-hotel knowledge` or `skills patch my-hotel my-hotel/pets --old \"...\" --new \"...\"`.",
                }
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
    handler=kosmo_cli,
    description="Run kosmo-cli for the customer's own properties",
)
