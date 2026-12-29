"""AI Kosmo: render pages of one uploaded PDF to JPEG, as its own process.

Customers upload any file and PDFium is native code that is not thread-safe: a crash, a page that never
finishes or two readers at once must not take down the gateway that serves every chat. The parent
(``tools.kosmo_cloud_tool``) runs ``python -I kosmo_pdf_pages.py <file> <first page>`` with an empty
environment, a time limit and, set below, a memory limit. Prints one JSON object: ``{"total", "first", "last", "pages": [base64]}`` or
``{"error": "protected" | "damaged"}``."""
import base64
import io
import json
import resource
import sys

# A small file can hold a huge compressed picture, which PDFium decodes in full before scaling it.
MEMORY_LIMIT_BYTES = 1024 ** 3
PAGES_PER_CALL = 5
LONG_EDGE_PX = 1568
JPEG_QUALITY = 70


def render(path: str, first: int) -> dict:
    import pypdfium2 as pdfium
    try:
        document = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        return {"error": "protected" if "password" in str(error).lower() else "damaged"}
    total = len(document)
    last = min(first + PAGES_PER_CALL - 1, total)
    pages = []
    try:
        for number in range(first, last + 1):
            page = document[number - 1]
            # Never above 200 dpi: a small page gains nothing from more pixels.
            scale = min(LONG_EDGE_PX / max(page.get_width(), page.get_height(), 1), 200 / 72)
            jpeg = io.BytesIO()
            page.render(scale=scale).to_pil().convert("RGB").save(jpeg, "JPEG", quality=JPEG_QUALITY)
            pages.append(base64.b64encode(jpeg.getvalue()).decode())
    except pdfium.PdfiumError:
        return {"error": "damaged"}
    return {"total": total, "first": first, "last": last, "pages": pages}


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # it reads one file and writes none
    print(json.dumps(render(sys.argv[1], int(sys.argv[2]))))
