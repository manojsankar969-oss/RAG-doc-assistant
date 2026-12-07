def create_text_pdf(page_texts: list[str]) -> bytes:
    """Create a small PDF containing the supplied page text."""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    page_references = []

    for index, text in enumerate(page_texts):
        page_number = 4 + index * 2
        content_number = page_number + 1
        page_references.append(f"{page_number} 0 R".encode("ascii"))
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 100] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_number} 0 R >>".encode("ascii")
        )
        content = f"BT /F1 12 Tf 10 50 Td ({text}) Tj ET".encode("ascii")
        objects.append(
            f"<< /Length {len(content)} >>\nstream\n".encode("ascii")
            + content
            + b"\nendstream"
        )

    objects[1] = (
        b"<< /Type /Pages /Kids ["
        + b" ".join(page_references)
        + f"] /Count {len(page_texts)} >>".encode("ascii")
    )
    pdf_data = bytearray(b"%PDF-1.4\n")
    object_offsets = [0]

    for object_number, body in enumerate(objects, start=1):
        object_offsets.append(len(pdf_data))
        pdf_data.extend(
            f"{object_number} 0 obj\n".encode("ascii") + body + b"\nendobj\n"
        )

    xref_offset = len(pdf_data)
    pdf_data.extend(
        f"xref\n0 {len(object_offsets)}\n0000000000 65535 f \n".encode("ascii")
    )
    for offset in object_offsets[1:]:
        pdf_data.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    pdf_data.extend(
        f"trailer\n<< /Size {len(object_offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    return bytes(pdf_data)
