"""A board's custom design rules (.kicad_dru), evaluated as KiCad's DRC evaluates them.

KiCad's Python (9 and 10) and its IPC API (11) give no way to ask the DRC engine for
the clearance between two items, so this reads the rules file and evaluates it the
way drc_engine.cpp does (KiCad 9):

- the implicit rules come first: the board minimums, then the net classes (of two
  items, the larger class clearance);
- then the file's rules, in order: the last one whose condition holds wins, and a
  rule sets only the values it names (min, opt, max);
- a condition is tried with A and B both ways round;
- a pad's (or its footprint's) own clearance beats every rule; the board minimum
  clearance is the floor of all;
- a file that doesn't parse is ignored as a whole, as KiCad does.

Strings compare without case, with * and ? as wildcards when the rule has them. A
property an item doesn't have is "undefined": == and != with it are both false.

Conditions this can't decide (inside an area or a courtyard, sheets, groups, fields)
are "unknown": such a rule may or may not apply, and the result is the strictest of
the two (for a clearance: the larger), so the router never goes below what KiCad
will ask. Each object is a dict:

    {"type": "Track"|"Via"|"Pad"|"Zone"|"Graphic"|..., "net": name or None,
     "netclass": "Default" (composite: "A,B"), "pad_type": "SMD"|"Through-hole"|...,
     "via_type": "Through", "ref": footprint reference, "layers": [names],
     "plated": bool, "override": its own clearance (pads) or None}
"""
import re

UNKNOWN = object()          # a value or truth that can't be decided here
UNDEF = object()            # a property the item doesn't have (KiCad: VT_UNDEFINED)

ROUTING = ("clearance", "hole_clearance", "edge_clearance", "hole_to_hole", "track_width", "via_diameter",
           "hole_size")
CONNECTED = ("Pad", "Track", "Via", "Zone")      # items with a net (and so a net class)
UNITS = {"mm": 1.0, "mil": 0.0254, "mils": 0.0254, "thou": 0.0254, "in": 25.4, "um": 0.001,
         "nm": 1e-6, "deg": 1.0, "ns": 1.0, "ps": 0.001, "": 1.0}


# ---- the file: s-expressions ----
def _sexp(text):
    toks = re.findall(r'"(?:[^"\\]|\\.)*"|\(|\)|[^\s()"]+', re.sub(r"(?m)^\s*#.*$", "", text))
    stack = [[]]
    for t in toks:
        if t == "(":
            stack.append([])
        elif t == ")":
            if len(stack) < 2:
                raise ValueError("unbalanced )")
            x = stack.pop()
            stack[-1].append(x)
        elif t.startswith('"'):
            stack[-1].append(("str", t[1:-1].replace('\\"', '"').replace("\\\\", "\\")))
        else:
            stack[-1].append(t)
    if len(stack) != 1:
        raise ValueError("unbalanced (")
    return stack[0]


def _num(s):
    s = s[1] if isinstance(s, tuple) else s
    m = re.fullmatch(r"\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*([a-zA-Z]*)\s*", s)
    if not m or m.group(2).lower() not in UNITS:
        raise ValueError("not a value: %r" % s)
    return float(m.group(1)) * UNITS[m.group(2).lower()]


def _layers(spec):
    """A rule's (layer ...): a predicate on layer names."""
    s = spec[1] if isinstance(spec, tuple) else spec
    if s == "outer":
        return lambda l: l in ("F.Cu", "B.Cu")
    if s == "inner":
        return lambda l: l.startswith("In") and l.endswith(".Cu")
    return lambda l, s=s: _match(l, s)


class Rule:
    def __init__(self, name, cond, layer, constraints, severity):
        self.name, self.cond, self.layer, self.constraints, self.severity = name, cond, layer, constraints, severity


def parse(text):
    """The rules of a .kicad_dru: [Rule]. Raises ValueError on a file KiCad wouldn't load."""
    rules = []
    for top in _sexp(text):
        if not isinstance(top, list) or not top:
            raise ValueError("stray %r" % (top,))
        if top[0] == "version":
            continue
        if top[0] != "rule":
            raise ValueError("unknown %r" % top[0])
        name = top[1][1] if isinstance(top[1], tuple) else top[1]
        cond, layer, cons, sev = None, None, {}, None
        for part in top[2:]:
            if not isinstance(part, list) or not part:
                raise ValueError("rule %s: stray %r" % (name, part))
            if part[0] == "condition":
                expr = part[1][1] if isinstance(part[1], tuple) else part[1]
                try:
                    cond = Expr(expr) if expr.strip() else None
                except (ValueError, IndexError):
                    cond = Unreadable(expr)     # KiCad would drop just this rule's test: may match
            elif part[0] == "layer":
                layer = _layers(part[1])
            elif part[0] == "severity":
                sev = part[1]
            elif part[0] == "constraint":
                kind, val = part[1], {}
                for v in part[2:]:
                    if isinstance(v, list) and v and v[0] in ("min", "max", "opt"):
                        val[v[0]] = _num(v[1])
                    elif kind == "disallow" and isinstance(v, str):
                        val.setdefault("what", set()).add(v)
                    elif kind == "zone_connection" and isinstance(v, str):
                        val["connection"] = v
                    elif kind == "min_resolved_spokes" and isinstance(v, str):
                        val["min"] = float(v)
                    elif kind == "assertion":
                        pass
                    elif isinstance(v, list) and v and v[0] == "within_diff_pairs":
                        pass
                cons.setdefault(kind, []).append(val)
            else:
                raise ValueError("rule %s: unknown %r" % (name, part[0]))
        rules.append(Rule(name, cond, layer, cons, sev))
    return rules


# ---- conditions ----
_TOK = re.compile(r"\s*(?:(?P<num>\d+\.?\d*(?:[eE][-+]?\d+)?\s*(?:mm|mils?|thou|in|um|nm|deg|ns|ps)?(?![A-Za-z_]))"
                  r"|(?P<str>'(?:[^'\\]|\\.)*')|(?P<op>&&|\|\||==|!=|<=|>=|[<>!+\-*/(),.])"
                  r"|(?P<id>[A-Za-z_][A-Za-z0-9_]*))")


def _tokens(s):
    out, i = [], 0
    s = s.strip()
    while i < len(s):
        m = _TOK.match(s, i)
        if not m or m.end() == i:
            raise ValueError("can't read condition at %r" % s[i:i + 20])
        i = m.end()
        if m.group("num") is not None:
            out.append(("num", _num(m.group("num").replace(" ", ""))))
        elif m.group("str") is not None:
            raw = m.group("str")[1:-1]
            out.append(("str", raw.replace("\\'", "'")))
        elif m.group("op") is not None:
            out.append(("op", m.group("op")))
        else:
            out.append(("id", m.group("id")))
    return out


class Expr:
    """A rule condition, parsed once; .eval(A, B, layer) -> True, False or UNKNOWN."""

    def __init__(self, text):
        self.text = text
        self.t = _tokens(text)
        self.i = 0
        self.literals = set()
        self.tree = self._or()
        if self.i != len(self.t):
            raise ValueError("condition %r: stray %r" % (text, self.t[self.i]))
        self.unknowns = set()

    # recursive descent: || < && < comparisons < + - < * / < unary
    def _peek(self, v=None):
        if self.i < len(self.t) and (v is None or self.t[self.i][1] == v):
            return self.t[self.i]
        return None

    def _take(self, v):
        if not self._peek(v):
            raise ValueError("condition %r: expected %r" % (self.text, v))
        self.i += 1

    def _or(self):
        x = self._and()
        while self._peek("||"):
            self.i += 1
            x = ("or", x, self._and())
        return x

    def _and(self):
        x = self._cmp()
        while self._peek("&&"):
            self.i += 1
            x = ("and", x, self._cmp())
        return x

    def _cmp(self):
        x = self._add()
        while self._peek() and self._peek()[1] in ("==", "!=", "<", ">", "<=", ">="):
            op = self.t[self.i][1]
            self.i += 1
            x = ("cmp", op, x, self._add())
        return x

    def _add(self):
        x = self._mul()
        while self._peek() and self._peek()[0] == "op" and self._peek()[1] in "+-":
            op = self.t[self.i][1]
            self.i += 1
            x = ("arith", op, x, self._mul())
        return x

    def _mul(self):
        x = self._un()
        while self._peek() and self._peek()[0] == "op" and self._peek()[1] in "*/":
            op = self.t[self.i][1]
            self.i += 1
            x = ("arith", op, x, self._un())
        return x

    def _un(self):
        if self._peek("!"):
            self.i += 1
            return ("not", self._un())
        if self._peek("-"):
            self.i += 1
            return ("arith", "-", ("lit", 0.0), self._un())
        return self._atom()

    def _atom(self):
        k, v = self.t[self.i] if self.i < len(self.t) else (None, None)
        if v == "(" and k == "op":
            self.i += 1
            x = self._or()
            self._take(")")
            return x
        if k == "num":
            self.i += 1
            return ("lit", v)
        if k == "str":
            self.i += 1
            self.literals.add(v)
            return ("str", v)
        if k == "id":
            self.i += 1
            obj = v
            if self._peek("."):
                self.i += 1
                name = self.t[self.i][1]
                self.i += 1
            else:
                obj, name = None, v
            if self._peek("("):
                self.i += 1
                args = []
                while not self._peek(")"):
                    args.append(self._or())
                    if self._peek(","):
                        self.i += 1
                self._take(")")
                return ("call", obj, name, args)
            if obj is None:
                return ("var", name, None)
            return ("var", obj, name)
        raise ValueError("condition %r: unexpected %r" % (self.text, v))

    # ---- evaluation ----
    def eval(self, a, b, layer):
        r = self._ev(self.tree, a, b, layer)
        if r is UNKNOWN:
            return UNKNOWN
        if r is UNDEF:
            return False
        if isinstance(r, str):
            return r != ""
        return bool(r)

    def _ev(self, n, a, b, layer):
        op = n[0]
        if op == "lit":
            return n[1]
        if op == "str":
            return ("lit", n[1])                 # a literal string (may hold wildcards)
        if op == "or":
            x = _truth(self._ev(n[1], a, b, layer))
            if x is True:
                return True
            y = _truth(self._ev(n[2], a, b, layer))
            if y is True:
                return True
            return UNKNOWN if UNKNOWN in (x, y) else False
        if op == "and":
            x = _truth(self._ev(n[1], a, b, layer))
            if x is False:
                return False
            y = _truth(self._ev(n[2], a, b, layer))
            if y is False:
                return False
            return UNKNOWN if UNKNOWN in (x, y) else True
        if op == "not":
            x = _truth(self._ev(n[1], a, b, layer))
            return UNKNOWN if x is UNKNOWN else (not x)
        if op == "cmp":
            return _compare(n[1], self._ev(n[2], a, b, layer), self._ev(n[3], a, b, layer))
        if op == "arith":
            x, y = self._ev(n[2], a, b, layer), self._ev(n[3], a, b, layer)
            if UNKNOWN in (x, y):
                return UNKNOWN
            if not isinstance(x, float) or not isinstance(y, float):
                return UNDEF
            return {"+": x + y, "-": x - y, "*": x * y, "/": x / y if y else 0.0}[n[1]]
        if op == "var":
            return self._var(n[1], n[2], a, b, layer)
        if op == "call":
            return self._call(n[1], n[2], [self._ev(x, a, b, layer) for x in n[3]], a, b, layer)
        return UNKNOWN

    def _var(self, obj, name, a, b, layer):
        if name is None:
            if obj == "L":
                return ("layer", layer)
            return UNKNOWN
        it = a if obj in ("A", "AB") else b if obj == "B" else None
        if obj not in ("A", "B", "AB"):
            return UNKNOWN
        if it is None:
            return UNDEF
        key = name.lower().replace("_", " ")
        if key == "type":
            return it["type"]
        if key in ("netname", "net name", "net"):
            return ("net", it) if it["type"] in CONNECTED else UNDEF      # no net: ""
        if key in ("netclass", "net class"):
            return ("netclass", it) if it["type"] in CONNECTED else UNDEF
        if key == "pad type":
            return it.get("pad_type", UNDEF) if it["type"] == "Pad" else UNDEF
        if key == "via type":
            return it.get("via_type", "Through") if it["type"] == "Via" else UNDEF
        if key == "layer":
            ls = it.get("layers") or []
            return ("layer", ls[0]) if len(ls) == 1 else UNKNOWN
        self.unknowns.add("%s.%s" % (obj, name))
        return UNKNOWN

    def _call(self, obj, fn, args, a, b, layer):
        it = a if obj in ("A", "AB", None) else b if obj == "B" else None
        f = fn.lower()
        arg = args[0][1] if args and isinstance(args[0], tuple) and args[0][0] == "lit" else None
        if it is None:
            return False
        if f in ("hasnetclass", "hasexactnetclass") and arg is not None:
            if it["type"] not in CONNECTED:
                return False
            full = it.get("netclass") or "Default"
            if f == "hasexactnetclass":
                return full.lower() == arg.lower()
            parts = [full] + full.split(",")
            return any(_match(p.strip(), arg) for p in parts)
        if f == "isplated":
            return bool(it.get("plated")) if it["type"] in ("Pad", "Via") else False
        if f == "existsonlayer" and arg is not None:
            return any(_match(l, arg) for l in (it.get("layers") or []))
        if f == "memberoffootprint" and arg is not None:
            return it.get("ref") is not None and _match(it["ref"], arg)
        if f == "ismicrovia":
            return it["type"] == "Via" and it.get("via_type") == "Micro"
        if f == "isblindburiedvia":
            return it["type"] == "Via" and it.get("via_type") == "Blind/buried"
        if f == "indiffpair" and arg is not None:
            nm = it.get("net")
            if nm is None:
                return False
            base = _diff_base(nm)
            return base is not None and _match(base, arg.rstrip("+-PN") if arg.endswith(("+", "-")) else arg)
        self.unknowns.add("%s()" % fn)
        return UNKNOWN


class Unreadable:
    """A condition that can't be read here: it may or may not hold."""

    def __init__(self, text):
        self.text, self.literals, self.unknowns = text, set(), {"unreadable"}

    def eval(self, a, b, layer):
        return UNKNOWN


def _truth(x):
    if x is UNKNOWN:
        return UNKNOWN
    if x is UNDEF:
        return False
    if isinstance(x, tuple):
        return True
    if isinstance(x, str):
        return x != ""
    return bool(x)


def _wild(value, pattern):
    """KiCad's WildCompareString: * and ? only (no [ ] classes), no case."""
    rx = "".join(".*" if c == "*" else "." if c == "?" else re.escape(c) for c in pattern)
    return re.fullmatch(rx, value, re.I | re.S) is not None


def _match(value, pattern):
    """KiCad's string ==: no case, wildcards when the pattern has them."""
    if any(c in pattern for c in "*?"):
        return _wild(value, pattern)
    return value.lower() == pattern.lower()


def _net_id(it):
    return it.get("net_id") or (it.get("net") or "")


def _diff_base(net):
    for p, q in (("+", "-"), ("P", "N"), ("_P", "_N")):
        if net.endswith(p) or net.endswith(q):
            return net[:-len(p)]
    return None


def _as_str(v):
    """(kind, text) of a value for string comparison; None: not a string."""
    if isinstance(v, str):
        return v
    if isinstance(v, tuple):
        if v[0] == "lit":
            return v[1]
        if v[0] == "net":
            return v[1].get("net") or ""
        if v[0] == "layer":
            return v[1]
    return None


def _compare(op, x, y):
    if UNKNOWN in (x, y):
        return UNKNOWN
    if UNDEF in (x, y):
        return False                     # KiCad: == and != with an undefined value are both false
    if op in ("==", "!="):
        eq = _equal(x, y)
        if eq is UNKNOWN:
            return UNKNOWN
        return eq if op == "==" else not eq
    if isinstance(x, float) and isinstance(y, float):
        return {"<": x < y, ">": x > y, "<=": x <= y, ">=": x >= y}[op]
    return False


def _equal(x, y):
    # net against net: the same net; net class against a name: any of its classes
    if isinstance(x, tuple) and isinstance(y, tuple) and x[0] == y[0] == "net":
        return _net_id(x[1]) == _net_id(y[1])
    for p, q in ((x, y), (y, x)):
        if isinstance(p, tuple) and p[0] == "netclass":
            full = p[1].get("netclass") or "Default"
            s = _as_str(q)
            if s is None:
                if isinstance(q, tuple) and q[0] == "netclass":
                    return full.lower() == (q[1].get("netclass") or "Default").lower()
                return False
            return any(_match(c.strip(), s) for c in [full] + full.split(","))
    if isinstance(x, float) and isinstance(y, float):
        return x == y
    sx, sy = _as_str(x), _as_str(y)
    if sx is None or sy is None:
        return False
    # the literal (the right side, usually) may hold wildcards
    if isinstance(y, tuple) and y[0] == "lit":
        return _match(sx, sy)
    if isinstance(x, tuple) and x[0] == "lit":
        return _match(sy, sx)
    return sx.lower() == sy.lower()


# ---- the engine ----
class Rules:
    """The board's rules: the implicit ones (board minimums, net classes) and the file's."""

    def __init__(self, text, board_rules, netclasses, log=None):
        """text: the .kicad_dru (or None); board_rules: the dump's "rules"; netclasses:
        {name: {"clearance", "width", "via_d", "via_drill"}}."""
        self.board = board_rules
        self.netclasses = netclasses
        self.rules = []
        self.error = None
        if text and text.strip():
            try:
                self.rules = parse(text)
            except (ValueError, IndexError) as e:
                self.error = str(e)
                self.rules = []
                if log:
                    log("  custom rules: can't read the .kicad_dru (%s): KiCad doesn't use it either" % e)
        self.unknown_rules = set()
        self.literals = sorted({s for r in self.rules if r.cond for s in r.cond.literals})
        self.uses_ref = any("memberoffootprint" in r.cond.text.lower() for r in self.rules if r.cond)
        self._cache = {}

    def net_key(self, net, netclass):
        """What the rules can tell of a net: nets with the same key are alike to them."""
        return (netclass, tuple(_match(net, s) for s in self.literals), _diff_base(net) is not None)

    def okey(self, it):
        """An item, as far as the rules can tell it from others (for the cache)."""
        if it is None:
            return None
        nm = it.get("net")
        return (it["type"], it.get("netclass"), it.get("pad_type"), it.get("via_type"), it.get("plated"),
                it.get("override"), tuple(it.get("layers") or ()), it.get("ref") if self.uses_ref else None,
                None if nm is None else self.net_key(nm, it.get("netclass"))[1:], nm is None)

    def __bool__(self):
        """Whether any rule bears on the routing (clearances, widths, via sizes)."""
        return any(k in ROUTING for r in self.rules for k in r.constraints)

    def _class_value(self, it, key):
        """The item's net class value; a connected item of no net has the Default class."""
        if it is None or it["type"] not in CONNECTED:
            return None
        full = it.get("netclass") or "Default"
        nc = self.netclasses.get(full) or self.netclasses.get(full.split(",")[0]) or self.netclasses.get("Default")
        return nc.get(key) if nc else None

    def _apply(self, kind, a, b, layer, start):
        """The constraint values KiCad could end up with: a list of dicts (several when
        an unknown condition leaves a rule open)."""
        outs = [dict(start)]
        for r in self.rules:
            if kind not in r.constraints:
                continue
            if r.layer is not None and layer is not None and not r.layer(layer):
                continue
            if r.cond is None:
                m = True
            else:
                m = r.cond.eval(a, b, layer)
                if m is not True and b is not None:
                    m2 = r.cond.eval(b, a, layer)
                    m = True if m2 is True else (UNKNOWN if UNKNOWN in (m, m2) else False)
                if m is UNKNOWN:
                    self.unknown_rules.add(r.name)
            if m is False:
                continue
            for c in r.constraints[kind]:
                if m is True:
                    for o in outs:
                        o.update({k: v for k, v in c.items() if k in ("min", "opt", "max", "what", "connection")})
                else:
                    outs = outs + [dict(o, **{k: v for k, v in c.items()
                                              if k in ("min", "opt", "max", "what", "connection")}) for o in outs]
        return outs

    def clearance(self, a, b, layer):
        """KiCad's copper clearance between items a and b on a layer (mm): the largest
        it could be."""
        key = ("c", self.okey(a), self.okey(b), layer, _net_id(a) == _net_id(b))
        if key not in self._cache:
            self._cache[key] = self._clearance(a, b, layer)
        return self._cache[key]

    def _clearance(self, a, b, layer):
        mn = self.board.get("min_clearance") or 0.0
        # a pad's or its footprint's own clearance beats every rule (not the board minimum)
        ov = [x.get("override") for x in (a, b) if x is not None and x.get("override") is not None]
        if ov and max(ov) > 0:
            return max(max(ov), mn)
        start = {}
        cs = [self._class_value(x, "clearance") for x in (a, b)]
        cs = [c for c in cs if c is not None]
        if cs:
            start["min"] = max(cs)
        outs = self._apply("clearance", a, b, layer, start)
        return max(max(o.get("min", 0.0) for o in outs), mn)

    def single(self, kind, a, layer, start):
        """A one-item constraint (track_width, via_diameter, hole_size, ...): the
        possible values (dicts of min, opt, max)."""
        return self.pair(kind, a, None, layer, start)

    def pair(self, kind, a, b, layer, start):
        key = (kind, self.okey(a), self.okey(b), layer, b is not None and _net_id(a) == _net_id(b),
               tuple(sorted(start.items())))
        if key not in self._cache:
            self._cache[key] = self._apply(kind, a, b, layer, start)
        return [dict(o) for o in self._cache[key]]
