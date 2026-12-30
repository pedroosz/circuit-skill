"""Reads the circuit's files (RON): a record becomes a dict, `(1, 2)` a tuple, `Band(side: Left)` a Named, `Some(x)` just x. It needs nothing, for Blender's own
Python reads them with it too."""

import re
from dataclasses import dataclass


@dataclass
class Named:
    tag: str
    value: object = None


WORD = re.compile(r'(?:\s|//[^\n]*|/\*.*?\*/)*(?:([()\[\]{},:])|"((?:[^"\\]|\\.)*)"|([-+]?\.?\d[\d_]*(?:\.[\d_]*)?(?:[eE][-+]?\d+)?)|([A-Za-z_][\w-]*)|($))', re.S)


def parse(text):
    words, at = [], 0
    while True:
        m = WORD.match(text, at)
        if not m:
            raise ValueError(f"line {text.count(chr(10), 0, at) + 1}: this is not RON: {text[at:at + 30]!r}")
        words.append((m.lastindex, m[m.lastindex]))
        at = m.end()
        if m.lastindex == 5:
            break
    i = 0

    def take(sign=None):
        nonlocal i
        kind, v = words[i]
        if sign and (kind, v) != (1, sign):
            raise ValueError(f"{sign} was expected, not {v!r}")
        i += 1
        return kind, v

    def rest(end, one):
        out = []
        while words[i] != (1, end):
            out.append(one())
            if words[i] != (1, ","):
                break
            take()
        take(end)
        return out

    def pair():
        k = take()[1]
        take(":")
        return k, value()

    def value():
        kind, v = take()
        if kind == 2:
            return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t", "r": "\r"}.get(m[1], m[1]), v, flags=re.S)
        if kind == 3:
            v = v.replace("_", "")
            return float(v) if re.search("[.eE]", v) else int(v)
        if kind == 4:
            if v in ("true", "false", "None"):
                return {"true": True, "false": False, "None": None}[v]
            inner = value() if words[i] == (1, "(") else None
            if v == "Some":
                return inner[0] if isinstance(inner, tuple) and len(inner) == 1 else inner
            return Named(v, inner)
        if v == "[":
            return rest("]", value)
        if v == "{":
            return dict(rest("}", pair))
        if v == "(":
            if words[i] == (1, ")"):
                take()
                return {}
            named = words[i][0] == 4 and words[i + 1] == (1, ":")
            return dict(rest(")", pair)) if named else tuple(rest(")", value))
        raise ValueError(f"{v!r} was not expected")

    return value()
