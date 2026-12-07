"""Doxygen input filter: the headers use plain // comments; this prints a header with
them as Doxygen comments.

    python doxygen_filter.py <header>

A comment on its own lines describes what follows it; a comment after code describes that
code, with its continuation lines. Indented comment lines become verbatim blocks. TODO
notes and decorative lines are dropped.
"""
import re
import sys

SPECIAL = re.compile(r"([\\@<>#%&$~\"])")


def split_comment(line):
    """(code, comment) of a line; comment is None without one."""
    quoted = False
    for i, c in enumerate(line):
        if c == '"' and (i == 0 or line[i - 1] != "\\"):
            quoted = not quoted
        if not quoted and line.startswith("//", i):
            return line[:i], line[i + 2:]
    return line, None


def escape(text):
    return SPECIAL.sub(r"\\\1", text)


def block(lines, mark, first):
    """One comment as Doxygen lines. lines: the text after //."""
    text = []
    for s in lines:
        s = s.rstrip()
        if s.lstrip().startswith("TODO"):
            break
        if re.fullmatch(r"\s*[-=*]{3,}.*", s):  # ---- titles and rules
            s = ""
        text.append(s[1:] if s.startswith(" ") else s)
    out, verbatim = [], False
    for s in text:
        indented = s.startswith("  ")
        if indented and not verbatim and mark == "///":
            out.append("@code{.unparsed}")
            verbatim = True
        elif verbatim and s and not indented:
            out.append("@endcode")
            verbatim = False
        out.append(s if verbatim else escape(s.strip()))
    if verbatim:
        out.append("@endcode")
    while out and not out[-1]:
        out.pop()
    if not any(out):
        return [""] * len(lines)
    if first:
        out.insert(0, "@file")
    return [mark + " " + s for s in out]


def convert(source):
    out, i, seen_code = [], 0, False
    first = True
    while i < len(source):
        code, comment = split_comment(source[i])
        if code.strip().startswith("bool local "):  # doxygen takes `local` for a keyword: left out
            i += 1
            continue
        if comment is None:
            seen_code = seen_code or (bool(code.strip()) and not code.startswith("#pragma"))
            out.append(code)
            i += 1
        elif not code.strip():  # a comment of its own
            lines = []
            while i < len(source) and source[i].lstrip().startswith("//"):
                lines.append(split_comment(source[i])[1])
                i += 1
            out += block(lines, "///", first and not seen_code)
            if first and not seen_code:
                out.append("")  # the file comment
            first = False
        else:  # after code: with its continuation lines, further right
            lines = [comment]
            i += 1
            while i < len(source):
                c, more = split_comment(source[i])
                if more is None or c.strip() or len(c) <= len(code) - len(code.lstrip()) + 4:
                    break
                lines.append(more)
                i += 1
            seen_code = True
            is_member = code.rstrip().endswith((";", ",", "}")) or re.search(r"[\w)]\s*$", code)
            if is_member and not code.lstrip().startswith(("#", "{", "}", "return", "if", "for", "namespace")):
                text = block(lines, "///<", False)
                out.append(code + text[0])
                out += text[1:]
            else:
                out.append(code)
    return out


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as f:
        sys.stdout.buffer.write("\n".join(convert(f.read().split("\n"))).encode("utf-8"))
