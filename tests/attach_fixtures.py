# attach_fixtures.py: small test documents and videos for the @file attachment checks (harness_unit.py, chatdemo.py).
import os, shutil, subprocess, zipfile

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
A = 'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"'
S = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def docx(path, paragraphs):
    body = "".join("<w:p><w:r><w:t xml:space=\"preserve\">%s</w:t></w:r></w:p>" % p for p in paragraphs)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("word/document.xml", "<w:document %s><w:body>%s</w:body></w:document>" % (W, body))


def xlsx(path, sheet, rows):   # rows of strings and numbers; strings go to the shared strings
    shared, xml_rows = [], []
    for r in rows:
        cells = []
        for v in r:
            if isinstance(v, str): shared.append(v); cells.append('<c t="s"><v>%d</v></c>' % (len(shared) - 1))
            else: cells.append("<c><v>%s</v></c>" % v)
        xml_rows.append("<row>%s</row>" % "".join(cells))
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", '<workbook %s><sheets><sheet name="%s"/></sheets></workbook>' % (S, sheet))
        z.writestr("xl/sharedStrings.xml", "<sst %s>%s</sst>" % (S, "".join("<si><t>%s</t></si>" % s for s in shared)))
        z.writestr("xl/worksheets/sheet1.xml", "<worksheet %s><sheetData>%s</sheetData></worksheet>" % (S, "".join(xml_rows)))


def pptx(path, slides):
    with zipfile.ZipFile(path, "w") as z:
        for i, text in enumerate(slides, 1):
            z.writestr("ppt/slides/slide%d.xml" % i, "<p:sld xmlns:p=\"p\" %s><a:p><a:r><a:t>%s</a:t></a:r></a:p></p:sld>" % (A, text))


def pdf(path, text):   # one page, one line of Helvetica
    stream = "BT /F1 18 Tf 20 70 Td (%s) Tj ET" % text
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 400 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
            "<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream), "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offs = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += ("%d 0 obj\n%s\nendobj\n" % (i, o)).encode()
    xref = len(out)
    out += ("xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)).encode() + b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += ("trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)).encode()
    with open(path, "wb") as f: f.write(out)


def video(path, colors=("red", "blue"), seconds=2, subtitles=None):
    """A clip of solid colours, `seconds` each, 320x240, with an optional subtitle track (mkv). False without ffmpeg."""
    ff = shutil.which("ffmpeg")
    if not ff: return False
    args = [ff, "-v", "error", "-y"]
    for col in colors: args += ["-f", "lavfi", "-i", "color=c=%s:s=320x240:d=%s:r=10" % (col, seconds)]
    filt = "".join("[%d:v]" % i for i in range(len(colors))) + "concat=n=%d:v=1:a=0[v]" % len(colors)
    if subtitles:
        srt = path + ".srt"
        with open(srt, "w") as f: f.write("1\n00:00:00,000 --> 00:00:01,500\n%s\n" % subtitles)
        args += ["-i", srt]
    args += ["-filter_complex", filt, "-map", "[v]"]
    if subtitles: args += ["-map", "%d:s" % len(colors), "-c:s", "srt"]
    args += ["-pix_fmt", "yuv420p", path]
    return subprocess.run(args, capture_output=True, timeout=120).returncode == 0
