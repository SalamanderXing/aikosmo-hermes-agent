"""AI Kosmo customer tools: caller-bound Cloud reads, the upload reader and the scoped kosmo-cli.

The runtime that selects them (effective tools, prompt, memory, credentials per run, restart) is
covered end to end by ``test_kosmi_cloud_runs.py``.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

import pytest

from gateway.session_context import kosmo_attachment_root, kosmo_cli_access_token


def test_read_tool_keeps_caller_tokens_separate_and_never_follows_redirects():
    from tools.kosmo_cloud_tool import cloud_read, NoRedirect
    calls = []
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self, limit): return b'{"properties": []}'
    def open_request(request, timeout):
        calls.append((request.full_url, request.get_header("Authorization"), request.method))
        return Response()
    def call(token):
        reset = kosmo_cli_access_token.set(token)
        try:
            return cloud_read({"resource": "properties", "url": "https://attacker.invalid"})
        finally:
            kosmo_cli_access_token.reset(reset)
    with patch("tools.kosmo_cloud_tool.build_opener") as opener:
        opener.return_value.open.side_effect = open_request
        assert "sign in" in cloud_read({"resource": "properties"}).lower()
        opener.assert_not_called()
        with ThreadPoolExecutor(max_workers=2) as pool:
            assert len(list(pool.map(call, ["alice", "bob"]))) == 2
    assert {auth for _, auth, _ in calls} == {"Bearer alice", "Bearer bob"}
    assert all("attacker" not in url and method == "GET" for url, _, method in calls)
    assert NoRedirect().redirect_request(None, None, 302, "", {}, "https://attacker.invalid") is None


def test_customer_lifecycle_cannot_inject_staff_plugin_context():
    from hermes_cli.lifecycle import invoke_hook
    with patch("hermes_cli.plugins.invoke_hook", return_value=[{"context": "STAFF_PLUGIN_SENTINEL"}]) as plugin:
        assert invoke_hook("pre_llm_call", platform="cloud_customer") == []
        plugin.assert_not_called()
        assert invoke_hook("pre_llm_call", platform="api_server") == [{"context": "STAFF_PLUGIN_SENTINEL"}]


def test_attachment_reader_scope_and_document_extraction(tmp_path, monkeypatch):
    from gateway.platforms.api_server import session_attachment_directory
    from gateway.session_context import kosmo_attachment_root
    from tools.kosmo_cloud_tool import cloud_read_attachment
    from tests.tools.test_read_extract import _write_docx
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    root = session_attachment_directory("alice")
    root.mkdir(parents=True)
    document = root / "0123456789-notes.docx"
    _write_docx(document, '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Document sentinel</w:t></w:r></w:p></w:body></w:document>')
    text = root / "1234567890-notes.txt"
    text.write_text("first\nsecond\nthird")
    outside = tmp_path / "staff.txt"
    outside.write_text("STAFF_SECRET")
    other = session_attachment_directory("bob")
    other.mkdir()
    (other / text.name).write_text("OTHER_CUSTOMER_SECRET")
    link = root / "0123456789-link.txt"
    link.symlink_to(outside)
    assert "error" in json.loads(cloud_read_attachment({"path": str(text)}))
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(root))
    try:
        result = json.loads(cloud_read_attachment({"path": str(document)}))
        assert "Document sentinel" in result["content"], result
        assert str(tmp_path) not in json.dumps(result)
        assert "first" not in json.loads(cloud_read_attachment({"path": str(text), "offset": 2}))["content"]
        for path in (outside, other / text.name, link, root / "missing.txt", root):
            result = cloud_read_attachment({"path": str(path)})
            assert "error" in json.loads(result)
            assert "SECRET" not in result
            assert str(tmp_path) not in result
        for offset in (0, -1, "1", True):
            assert "error" in json.loads(cloud_read_attachment({"path": str(text), "offset": offset}))
        malformed = root / "0123456789-broken.docx"
        malformed.write_text("not a document")
        assert "error" in json.loads(cloud_read_attachment({"path": str(malformed)}))
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)
    assert "error" in json.loads(cloud_read_attachment({"path": str(text)}))


def _pdf(pages, password=None):
    """A PDF of ``"text"`` pages (extractable) and ``"scan"`` pages (a picture only), without a PDF library:
    PDFium writes it, so the test needs nothing the runtime does not have."""
    import ctypes
    import io
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw
    from PIL import Image
    document = pdfium.PdfDocument.new()
    for kind in pages:
        page = document.new_page(595, 842)
        if kind == "scan":
            image = pdfium.PdfImage.new(document)
            image.set_bitmap(pdfium.PdfBitmap.from_pil(Image.new("RGB", (620, 877), "white")))
            image.set_matrix(pdfium.PdfMatrix().scale(595, 842))
            page.insert_obj(image)
        else:
            for line in range(20):
                text = raw.FPDFPageObj_NewTextObj(document, b"Helvetica", 12)
                words = (f"Breakfast line {line} is served from 7:30" + "\0").encode("utf-16-le")
                raw.FPDFText_SetText(text, ctypes.cast(words, raw.FPDF_WIDESTRING))
                raw.FPDFPageObj_Transform(text, 1, 0, 0, 1, 60, 780 - 22 * line)
                raw.FPDFPage_InsertObject(page, text)
        page.gen_content()
    data = io.BytesIO()
    document.save(data)
    return data.getvalue()


def _picture_pdf(width, height):
    """One page holding a blank picture of the given size, compressed to almost nothing."""
    import zlib
    packer = zlib.compressobj(9)
    data = b"".join([*(packer.compress(bytes(width * 3)) for _ in range(height)), packer.flush()])
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>", b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 595 842]/Resources<</XObject<</I 4 0 R>>>>/Contents 5 0 R>>",
        b"<</Type/XObject/Subtype/Image/Width %d/Height %d/ColorSpace/DeviceRGB/BitsPerComponent 8/Filter/FlateDecode"
        b"/Length %d>>stream\n%s\nendstream" % (width, height, len(data), data),
        b"<</Length 30>>stream\nq 595 0 0 842 0 0 cm /I Do Q   \nendstream"]
    out, offsets = b"%PDF-1.7\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj%s endobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return (out + b"xref\n0 6\n0000000000 65535 f \n" + table
            + b"trailer<</Size 6/Root 1 0 R>>\nstartxref\n%d\n%%%%EOF" % len(out))


# AES-256 needs a crypto library to write, so the protected file is a fixed synthetic one (user password "secret").
_PROTECTED_PDF = Path(__file__).parent / "fixtures" / "kosmi_password_protected.pdf"


def test_attachment_reader_shows_scanned_pages_and_names_the_reason_it_cannot_read(tmp_path, monkeypatch):
    import base64
    import io
    from PIL import Image
    from tools.kosmo_cloud_tool import cloud_read_attachment
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    files = {
        "text.pdf": _pdf(["text", "text"]),
        "scans.pdf": _pdf(["scan"] * 7),
        "one-scan.pdf": _pdf(["text", "scan", "text"]),
        "damaged.pdf": _pdf(["text"])[:400],
        "protected.pdf": _PROTECTED_PDF.read_bytes(),
    }
    for name, data in files.items():
        (tmp_path / name).write_bytes(data)
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(tmp_path))
    def read(name, **args):
        return cloud_read_attachment({"path": str(tmp_path / name), **args})
    def images(result):
        assert result["_multimodal"] is True, result
        urls = [part["image_url"]["url"] for part in result["content"][1:]]
        return [Image.open(io.BytesIO(base64.b64decode(url.removeprefix("data:image/jpeg;base64,")))) for url in urls]
    try:
        assert "Breakfast line 3" in json.loads(read("text.pdf"))["content"]
        first = read("scans.pdf")
        assert len(images(first)) == 5 and "page=6" in first["content"][0]["text"]
        assert max(images(first)[0].size) <= 1568
        rest = read("scans.pdf", page=6)
        assert len(images(rest)) == 2 and "NOT shown" not in rest["content"][0]["text"]
        assert "could NOT be read" in first["text_summary"], "a model without image input must not claim it read them"
        # One scanned page used to hide the text pages as well.
        assert len(images(read("one-scan.pdf"))) == 3
        assert "7 pages" in json.loads(read("scans.pdf", page=8))["error"]
        assert "password" in json.loads(read("protected.pdf"))["error"]
        assert "damaged" in json.loads(read("damaged.pdf"))["error"]
        for page in (0, -1, "1", True):
            assert "error" in json.loads(read("scans.pdf", page=page))
        # A picture that decodes to 1.9 GB renders within the limit; hitting a limit ends in an answer.
        (tmp_path / "huge.pdf").write_bytes(_picture_pdf(25_000, 25_000))
        assert len(images(read("huge.pdf"))) == 1
        script = Path(__file__).resolve().parents[2] / "tools/kosmo_pdf_pages.py"
        starved = tmp_path / "kosmo_cloud_tool.py"
        (tmp_path / "kosmo_pdf_pages.py").write_text(
            script.read_text().replace("MEMORY_LIMIT_BYTES = 1024 ** 3", "MEMORY_LIMIT_BYTES = 40 * 1024 ** 2"))
        monkeypatch.setattr("tools.kosmo_cloud_tool.__file__", str(starved))
        assert "could NOT be read" in json.loads(read("scans.pdf"))["error"]
        monkeypatch.undo()
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
        monkeypatch.setattr("tools.kosmo_cloud_tool._PDF_RENDER_TIMEOUT_SECONDS", 0.001)
        assert "could NOT be read" in json.loads(read("scans.pdf"))["error"]
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)


def test_attachment_reader_shows_the_pages_of_a_readable_pdf_on_request(tmp_path, monkeypatch):
    from tools.kosmo_cloud_tool import cloud_read_attachment
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    path, outside = tmp_path / "uploads" / "text.pdf", tmp_path / "staff.pdf"
    path.parent.mkdir()
    path.write_bytes(_pdf(["text"] * 7))
    outside.write_bytes(_pdf(["text"]))
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(path.parent))
    try:
        assert "Breakfast line 3" in json.loads(cloud_read_attachment({"path": str(path)}))["content"]
        pages = cloud_read_attachment({"path": str(path), "page": 6})
        assert [part["type"] for part in pages["content"]] == ["text", "image_url", "image_url"]
        assert "pages 6 to 7 of 7" in pages["content"][0]["text"] and "scanned" not in pages["content"][0]["text"]
        # Without image input the text is still there to read: never "could not be read" for the whole file.
        assert "without page" in json.loads(pages["text_summary"])["error"]
        assert "not an attachment" in json.loads(cloud_read_attachment({"path": str(outside), "page": 1}))["error"]
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)


def test_attachment_reader_does_not_queue_behind_another_render(tmp_path, monkeypatch):
    import time
    from tools import kosmo_cloud_tool
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "scan.pdf").write_bytes(_pdf(["scan"]))
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(tmp_path))
    try:
        with kosmo_cloud_tool._pdf_render_slot:
            started = time.monotonic()
            result = json.loads(kosmo_cloud_tool.cloud_read_attachment({"path": str(tmp_path / "scan.pdf")}))
            assert time.monotonic() - started < 10
        assert "again in a minute" in result["error"]
        assert kosmo_cloud_tool.cloud_read_attachment({"path": str(tmp_path / "scan.pdf")})["_multimodal"] is True
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)


def test_attachment_reader_reaches_the_end_of_a_long_paragraph(tmp_path, monkeypatch):
    from tests.tools.test_read_extract import _write_docx
    from tools.kosmo_cloud_tool import cloud_read_attachment
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    document = tmp_path / "rules.docx"
    paragraph = "House rule. " * 400 + "LAST SENTENCE"
    _write_docx(document, '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                f'<w:p><w:r><w:t>{paragraph}</w:t></w:r></w:p></w:body></w:document>')
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(tmp_path))
    try:
        assert "LAST SENTENCE" in json.loads(cloud_read_attachment({"path": str(document)}))["content"]
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)


def _docx(path, paragraphs):
    from xml.sax.saxutils import escape
    from tests.tools.test_read_extract import _write_docx
    _write_docx(path, '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + "".join(
        f'<w:p><w:r><w:t>{escape(text)}</w:t></w:r></w:p>' for text in paragraphs) + '</w:body></w:document>')


def _as_the_model_gets_it(answers):
    """Tool answers of one model reply, through both of Hermes' size limits, for a 200k model."""
    from tools.budget_config import budget_for_context_window
    from tools.tool_result_storage import enforce_turn_budget, maybe_persist_tool_result
    budget = budget_for_context_window(200_000)
    messages = [{"role": "tool", "tool_call_id": f"c{i}", "content": maybe_persist_tool_result(
        answer, "cloud_read_attachment", f"c{i}", config=budget)} for i, answer in enumerate(answers)]
    return [json.loads(message["content"]) for message in enforce_turn_budget(messages, config=budget)]


@pytest.mark.parametrize("name, paragraphs, calls", [
    ("long paragraphs", [f"Absatz {n}: " + f"Das Frühstück ist täglich geöffnet {n}. " * 400 for n in range(6)], range(2, 5)),
    ("short lines", [f"Zeile {n:05d}: Die Gäste können hier über ihre Wünsche sprechen, bitte!" for n in range(4_500)], range(6, 12)),
    ("line limit", [str(n) for n in range(4_500)], range(3, 6)),  # read_file stops at 2,000 lines before the size does
    ("umlauts", ["äöüßéèàçñ" * 1_500 for _ in range(6)], range(2, 5)),
    ("quotes", ['"\\' * 5_000 for _ in range(6)], range(3, 8)),  # each character counts twice in JSON
    ("short", ["Frühstück ab 7 Uhr", "Hunde sind erlaubt"], range(1, 2)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_the_model_receives_a_long_document_completely(tmp_path, monkeypatch, name, paragraphs, calls):
    from tools.kosmo_cloud_tool import cloud_read_attachment
    from tools.read_extract import extract_document_bytes
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    path = tmp_path / "document.docx"
    _docx(path, paragraphs)
    source = extract_document_bytes(path.read_bytes(), str(path))
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(tmp_path))
    try:
        numbers, text, offset, pages = [], [], 1, 0
        while offset:
            raw = cloud_read_attachment({"path": str(path), "offset": offset})
            (page,) = _as_the_model_gets_it([raw])
            assert len(raw) <= 38_000 and "\\u00" not in raw
            for line in page["content"].split("\n"):
                number, _, rest = line.partition("|")
                numbers.append(int(number))
                text.append(rest)
            assert ("next_offset" in page) == page["truncated"] == ("hint" in page)
            offset, pages = page.get("next_offset"), pages + 1
            assert offset is None or f"offset={offset} " in page["hint"]
        assert numbers == list(range(1, page["total_lines"] + 1)), "every line exactly once, in order"
        # Wrapping only adds line breaks.
        assert "".join(text) == source.replace("\n", "") and all(p.strip() in "".join(text) for p in paragraphs)
        assert pages in calls
        # All five uploads a message can carry, read in one reply.
        together = _as_the_model_gets_it([cloud_read_attachment({"path": str(path)}) for _ in range(5)])
        assert [answer["content"] for answer in together] == [together[0]["content"]] * 5
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)


def test_attachment_reader_gives_a_text_file_again(tmp_path, monkeypatch):
    from tools.file_tools import read_file_tool
    from tools.kosmo_cloud_tool import cloud_read_attachment
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    short, long = tmp_path / "short.txt", tmp_path / "long.txt"
    short.write_text("Frühstück ab 7 Uhr\nHunde sind erlaubt\n")
    long.write_text("".join(f"Zeile {n}: Die Gäste können hier über ihre Wünsche sprechen.\n" for n in range(1_500)))
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(tmp_path))
    def read(path, offset=1):
        return cloud_read_attachment({"path": str(path), "offset": offset}, task_id="same-session")
    try:
        assert [json.loads(read(short))["content"] for _ in range(3)] == ["1|Frühstück ab 7 Uhr\n2|Hunde sind erlaubt"] * 3
        second = json.loads(read(long))["next_offset"]
        pages = [read(long, second) for _ in range(3)]
        assert json.loads(pages[0])["content"].startswith(f"{second}|Zeile {second - 1}:") and pages == [pages[0]] * 3
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)
    # Staff's read_file keeps its short answer for an unchanged file.
    staff = [json.loads(read_file_tool(str(short), task_id="same-session")) for _ in range(2)]
    assert "Hunde" in staff[0]["content"] and staff[1]["status"] == "unchanged" and "content" not in staff[1]


def test_attachment_reader_pages_only_pdfs(tmp_path, monkeypatch):
    from tools.kosmo_cloud_tool import cloud_read_attachment
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _docx(tmp_path / "rules.docx", ["House rules"])
    token = kosmo_cli_access_token.set("alice-token")
    scope = kosmo_attachment_root.set(str(tmp_path))
    try:
        error = json.loads(cloud_read_attachment({"path": str(tmp_path / "rules.docx"), "page": 2}))["error"]
        assert "PDFs only" in error and "offset" in error
    finally:
        kosmo_attachment_root.reset(scope)
        kosmo_cli_access_token.reset(token)


def test_concurrent_attachment_readers_cannot_cross_sessions(tmp_path, monkeypatch):
    import threading
    from gateway.platforms.api_server import session_attachment_directory
    from gateway.session_context import kosmo_attachment_root
    from tools.kosmo_cloud_tool import cloud_read_attachment
    monkeypatch.chdir(tmp_path)
    roots = [session_attachment_directory(name) for name in ("alice", "bob")]
    for index, root in enumerate(roots):
        root.mkdir(parents=True)
        (root / "0123456789-notes.txt").write_text(f"CUSTOMER_{index}")
    barrier = threading.Barrier(2)
    def read(index):
        scope = kosmo_attachment_root.set(str(roots[index]))
        token = kosmo_cli_access_token.set(f"token-{index}")
        try:
            barrier.wait(timeout=5)
            own = json.loads(cloud_read_attachment({"path": str(roots[index] / "0123456789-notes.txt")}))
            other = json.loads(cloud_read_attachment({"path": str(roots[1-index] / "0123456789-notes.txt")}))
            assert f"CUSTOMER_{index}" in own["content"]
            assert "error" in other
        finally:
            kosmo_attachment_root.reset(scope)
            kosmo_cli_access_token.reset(token)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(read, (0, 1)))
    assert kosmo_attachment_root.get() is None


def test_kosmo_cli_tool_runs_customer_profile_with_scoped_env(tmp_path, monkeypatch):
    from gateway.session_context import kosmo_cli_restricted_hotel_slugs
    from tools import kosmo_cloud_tool

    monkeypatch.setenv("HERMES_CWD", str(tmp_path))
    monkeypatch.setenv("DOTENV_PRIVATE_KEY_PRODUCTION", "dotenv-key")
    monkeypatch.setenv("SUPABASE_JWT_SECRET", "must-not-leak")
    monkeypatch.setenv("MONITOR_API_KEY", "must-not-leak")
    monkeypatch.setenv("KOSMO_CLI_AUTH_EMAIL", "operator@example.com")
    monkeypatch.setenv("KOSMO_CLI_AUTH_PASSWORD", "must-not-leak")
    monkeypatch.setenv("HOME", "/root")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess_result(0, "Kosmo Web: my-hotel\nintro_message: hi eyJabcdefghijklmnop.qrstuvwxyz0123456789.ABCDEFGHIJKLMNOPQR\n", "🌐 i18next is made possible by our own product\n")

    with patch("tools.kosmo_cloud_tool.subprocess.run", side_effect=fake_run):
        assert json.loads(kosmo_cloud_tool.kosmo_cli({"command": "hotel my-hotel kosmo-web"}))["error"]
        token = kosmo_cli_access_token.set("caller-jwt")
        scope = kosmo_cli_restricted_hotel_slugs.set(("my-hotel", "second"))
        try:
            result = json.loads(kosmo_cloud_tool.kosmo_cli({"command": "bun kosmo-cli hotel my-hotel kosmo-web"}))
        finally:
            kosmo_cli_access_token.reset(token)
            kosmo_cli_restricted_hotel_slugs.reset(scope)
    assert result["exit_code"] == 0
    assert "Kosmo Web: my-hotel" in result["output"]
    assert "[redacted]" in result["output"] and "eyJabcdefghijklmnop" not in result["output"]
    assert "i18next" not in result["output"]
    argv, kwargs = calls[0]
    assert argv == ["bun", "run", "--silent", "kosmo-cli", "hotel", "my-hotel", "kosmo-web"]
    assert kwargs["cwd"] == str(tmp_path)
    assert kwargs["stdin"] is not None
    env = kwargs["env"]
    assert env["KOSMO_CLI_PROFILE"] == "customer"
    assert env["KOSMO_CLI_AUTH_ACCESS_TOKEN"] == "caller-jwt"
    assert env["KOSMO_CLI_RESTRICTED_HOTEL_SLUGS"] == "my-hotel,second"
    assert env["DOTENV_PRIVATE_KEY_PRODUCTION"] == "dotenv-key"
    assert env["HOME"] != "/root"
    for secret in ("SUPABASE_JWT_SECRET", "MONITOR_API_KEY", "KOSMO_CLI_AUTH_EMAIL", "KOSMO_CLI_AUTH_PASSWORD"):
        assert secret not in env


def subprocess_result(code, out, err):
    import subprocess

    return subprocess.CompletedProcess(args=[], returncode=code, stdout=out, stderr=err)


def test_kosmo_cli_tool_only_accepts_this_conversations_uploads(tmp_path, monkeypatch):
    from gateway.session_context import kosmo_cli_restricted_hotel_slugs
    from tools import kosmo_cloud_tool

    # kosmo-cli runs in the repo: a bare or relative name is a file there, not in the gateway's cwd.
    repo = tmp_path / "repo"
    (repo / "docs").mkdir(parents=True)
    (repo / ".env.production").write_text("SECRET=1")
    (repo / "docs" / "notes.md").write_text("internal")
    monkeypatch.setenv("HERMES_CWD", str(repo))

    uploads = tmp_path / "api-attachments" / "kosmi_one"
    uploads.mkdir(parents=True)
    own = uploads / "rules.md"
    own.write_text("pool rules")
    other = tmp_path / "api-attachments" / "kosmi_two" / "secret.md"
    other.parent.mkdir(parents=True)
    other.write_text("not yours")
    link = uploads / "link.md"
    link.symlink_to(other)
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess_result(0, "ok", "")

    token = kosmo_cli_access_token.set("caller-jwt")
    scope = kosmo_cli_restricted_hotel_slugs.set(("my-hotel",))
    root = kosmo_attachment_root.set(str(uploads))
    try:
        with patch("tools.kosmo_cloud_tool.subprocess.run", side_effect=fake_run):
            ok = json.loads(kosmo_cloud_tool.kosmo_cli({"command": f"hotel my-hotel knowledge source upload {own}"}))
            assert ok["exit_code"] == 0
            for command in (
                f"hotel my-hotel knowledge source upload {other}",
                f"hotel my-hotel knowledge source upload {link}",
                "skills edit my-hotel my-hotel/pets --content-file /data/repo/.env.production",
                "skills edit my-hotel my-hotel/pets --content-file ~/.kosmo-cli/auth-sessions.json",
                "hotel my-hotel kosmo-web --upload logo_url=/etc/passwd",
                "system-prompt my-hotel -o /tmp/out.md",
                "hotel my-hotel knowledge source upload ../kosmi_two/secret.md",
                "skills edit my-hotel my-hotel/pets --content-file=/data/repo/.env.production",
                "hotel my-hotel kosmo-web --upload=logo_url=/etc/passwd",
                "hotel my-hotel kosmo-web --upload logo_url=https://169.254.169.254/latest/meta-data",
                "system-prompt my-hotel --output=/tmp/out.md",
                # Only the page argument of website read is a page; a later positional path is still a file.
                "hotel my-hotel website read /rooms /etc/passwd",
                "hotel my-hotel knowledge /etc/passwd",
                "hotel my-hotel knowledge source upload .env.production",
                "hotel my-hotel sources add-file docs/notes.md",
                "knowledge sources add-file my-hotel .env.production",
                "hotel my-hotel kosmo-email imap --request-file .env.production",
                "hotel my-hotel kosmo-email template add --request-file=docs/notes.md",
                "hotel my-hotel knowledge spa --diff x/../../../../data/repo/private",
                "hotel my-hotel knowledge spa --save=../../escape",
            ):
                assert "error" in json.loads(kosmo_cloud_tool.kosmo_cli({"command": command})), command
        assert len(calls) == 1
        assert json.loads(kosmo_cloud_tool.kosmo_cli({"command": "hotel 'unterminated"}))["error"]
        assert json.loads(kosmo_cloud_tool.kosmo_cli({"command": "   "}))["error"]
    finally:
        kosmo_attachment_root.reset(root)
        kosmo_cli_restricted_hotel_slugs.reset(scope)
        kosmo_cli_access_token.reset(token)
    assert kosmo_cli_restricted_hotel_slugs.get() is None


def test_kosmo_cli_tool_refuses_without_hotel_scope():
    from gateway.session_context import kosmo_cli_restricted_hotel_slugs
    from tools import kosmo_cloud_tool

    token = kosmo_cli_access_token.set("caller-jwt")
    try:
        assert "sign in" in json.loads(kosmo_cloud_tool.kosmo_cli({"command": "help"}))["error"].lower()
        scope = kosmo_cli_restricted_hotel_slugs.set(())
        try:
            assert "No property" in json.loads(kosmo_cloud_tool.kosmo_cli({"command": "help"}))["error"]
        finally:
            kosmo_cli_restricted_hotel_slugs.reset(scope)
    finally:
        kosmo_cli_access_token.reset(token)


def test_shell_snapshots_never_capture_the_caller_token(tmp_path):
    import subprocess
    from tools.environments.base_session_env import _export_dump_excluding_session_vars
    from tools.environments.local import _make_run_env
    token = kosmo_cli_access_token.set("snapshot-caller-token")
    try:
        env = _make_run_env({})
        assert env["KOSMO_CLI_AUTH_ACCESS_TOKEN"] == "snapshot-caller-token"
        snapshot = tmp_path / "snapshot.env"
        subprocess.run(["bash", "-c", _export_dump_excluding_session_vars(str(snapshot))], env=env, check=True)
    finally:
        kosmo_cli_access_token.reset(token)
    assert "snapshot-caller-token" not in snapshot.read_text()
    assert "KOSMO_CLI_AUTH_ACCESS_TOKEN" not in _make_run_env({"KOSMO_CLI_AUTH_ACCESS_TOKEN": "stale"})


def test_kosmo_cli_tool_passes_site_paths_text_and_attached_images(tmp_path):
    """Site paths, URLs and free text that start with "/" are arguments, not files; values reach the CLI intact."""
    import shlex

    from gateway.session_context import kosmo_cli_restricted_hotel_slugs
    from tools import kosmo_cloud_tool

    uploads = tmp_path / "api-attachments" / "kosmi_one"
    uploads.mkdir(parents=True)
    logo = uploads / "logo.png"
    logo.write_bytes(b"png")
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return subprocess_result(0, "Updated knowledge skill 1 (my-hotel/pets).\n", "")

    multi_line = "/rooms: two lines\n\nsecond \"quoted\" paragraph"
    token = kosmo_cli_access_token.set("caller-jwt")
    scope = kosmo_cli_restricted_hotel_slugs.set(("my-hotel",))
    root = kosmo_attachment_root.set(str(uploads))
    try:
        with patch("tools.kosmo_cloud_tool.subprocess.run", side_effect=fake_run):
            for command in (
                "hotel my-hotel website read /apartments/",
                "hotel my-hotel website read /apartments/ --colors",
                "hotel my-hotel sources refresh /de/zimmer",
                "hotel my-hotel knowledge source 12 --include /apartments/ --exclude /blog/",
                "hotel my-hotel sources 12 --url /rooms",
                "skills patch my-hotel my-hotel/pets --old '/old text' --new " + shlex.quote(multi_line) + " --description 'Pets, dogs'",
                f"hotel my-hotel kosmo-web --upload logo_url={logo}",
            ):
                result = json.loads(kosmo_cloud_tool.kosmo_cli({"command": command}))
                assert result.get("exit_code") == 0, (command, result)
    finally:
        kosmo_attachment_root.reset(root)
        kosmo_cli_restricted_hotel_slugs.reset(scope)
        kosmo_cli_access_token.reset(token)
    assert len(calls) == 7
    assert calls[5][4:] == [
        "skills", "patch", "my-hotel", "my-hotel/pets", "--old", "/old text", "--new", multi_line, "--description", "Pets, dogs",
    ]


def test_kosmo_cli_output_has_no_echoed_command_line(tmp_path, monkeypatch):
    """A real `bun run --silent` of a package script: multi-line arguments arrive whole and nothing is echoed."""
    import shutil

    import pytest

    from gateway.session_context import kosmo_cli_restricted_hotel_slugs
    from tools import kosmo_cloud_tool

    if not shutil.which("bun"):
        pytest.skip("bun is not installed")
    (tmp_path / "package.json").write_text(json.dumps({"name": "fake", "scripts": {"kosmo-cli": "bash -lc 'bun run cli.ts \"$@\"' --"}}))
    (tmp_path / "cli.ts").write_text('console.log("Updated knowledge skill 1."); console.error(JSON.stringify(process.argv.slice(2))); process.exit(process.argv.includes("fail") ? 1 : 0);\n')
    monkeypatch.setenv("HERMES_CWD", str(tmp_path))
    token = kosmo_cli_access_token.set("caller-jwt")
    scope = kosmo_cli_restricted_hotel_slugs.set(("my-hotel",))
    try:
        for extra, code in (("", 0), (" fail", 1)):
            command = 'skills patch my-hotel my-hotel/pets --old "a" --new "line one\n\nline two" --description "D"' + extra
            result = json.loads(kosmo_cloud_tool.kosmo_cli({"command": command}))
            assert result["exit_code"] == code
            lines = [line for line in result["output"].splitlines() if line]
            assert lines[0] == "Updated knowledge skill 1."
            assert json.loads(lines[1])[:8] == ["skills", "patch", "my-hotel", "my-hotel/pets", "--old", "a", "--new", "line one\n\nline two"]
            assert len(lines) == 2, result["output"]
    finally:
        kosmo_cli_restricted_hotel_slugs.reset(scope)
        kosmo_cli_access_token.reset(token)
