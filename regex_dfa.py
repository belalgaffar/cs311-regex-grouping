"""
Regex-to-DFA Automata Compiler for Deep Packet Inspection (DPI).

Implements a complete pure-Python automata pipeline:
1. Recursive-descent regex parser supporting literals, `.`, `*`, `+`, `?`, `|`,
   `(...)`, character classes (`[...]`, `[^...]`), hex escapes (`\\xHH`),
   bounded repetitions (`{m}`, `{m,}`, `{m,n}`), and leading `^` anchor.
2. Thompson's Construction (AST -> NFA with epsilon transitions).
3. Subset Construction using character equivalence classes / minterms (NFA -> DFA).
4. Hopcroft's Partition Refinement (DFA minimization preserving multi-rule labels).
5. O(1) per-byte Deep Packet Inspection payload matching (`match_payload`).

Reference:
    Xu C, Su J, Chen S (2018) Exploring efficient grouping algorithms in regular
    expression matching. PLoS ONE 13(10): e0206068.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Sequence

ALL_BYTES_MASK: int = (1 << 256) - 1


# ---------------------------------------------------------------------------
# Regex Abstract Syntax Tree (AST)
# ---------------------------------------------------------------------------


class RegexNode:
    """Base class for regular expression AST nodes."""


@dataclass(frozen=True)
class EpsilonNode(RegexNode):
    """Matches the empty string (epsilon)."""


@dataclass(frozen=True)
class CharSetNode(RegexNode):
    """Matches any single byte whose bit is set in `mask` (256-bit integer)."""

    mask: int


@dataclass(frozen=True)
class ConcatNode(RegexNode):
    """Concatenation of `left` followed by `right`."""

    left: RegexNode
    right: RegexNode


@dataclass(frozen=True)
class AltNode(RegexNode):
    """Alternation (`left | right`)."""

    left: RegexNode
    right: RegexNode


@dataclass(frozen=True)
class StarNode(RegexNode):
    """Kleene closure (`child*`)."""

    child: RegexNode


def _single_byte_mask(byte_val: int) -> int:
    return 1 << byte_val


def _range_mask(start: int, end: int) -> int:
    if start > end:
        raise ValueError(f"Invalid character range: {start} > {end}")
    mask = 0
    for b in range(start, end + 1):
        mask |= 1 << b
    return mask


_DIGIT_MASK = _range_mask(ord("0"), ord("9"))
_WORD_MASK = (
    _range_mask(ord("a"), ord("z"))
    | _range_mask(ord("A"), ord("Z"))
    | _DIGIT_MASK
    | _single_byte_mask(ord("_"))
)
_SPACE_MASK = (
    _single_byte_mask(ord(" "))
    | _single_byte_mask(ord("\t"))
    | _single_byte_mask(ord("\n"))
    | _single_byte_mask(ord("\r"))
    | _single_byte_mask(ord("\f"))
    | _single_byte_mask(ord("\v"))
)

_SIMPLE_ESCAPES = {
    "n": _single_byte_mask(ord("\n")),
    "r": _single_byte_mask(ord("\r")),
    "t": _single_byte_mask(ord("\t")),
    "f": _single_byte_mask(ord("\f")),
    "v": _single_byte_mask(ord("\v")),
    "0": _single_byte_mask(0),
    "d": _DIGIT_MASK,
    "D": ALL_BYTES_MASK ^ _DIGIT_MASK,
    "w": _WORD_MASK,
    "W": ALL_BYTES_MASK ^ _WORD_MASK,
    "s": _SPACE_MASK,
    "S": ALL_BYTES_MASK ^ _SPACE_MASK,
}


class RegexParser:
    """Recursive-descent parser converting a regex string into an AST."""

    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self.pos = 0
        self.length = len(pattern)

    def parse(self) -> RegexNode:
        """Parse the full pattern, wrapping unanchored rules with `.*`."""
        anchored = False
        if self.pos < self.length and self.pattern[self.pos] == "^":
            anchored = True
            self.pos += 1

        node = self._parse_alternation()
        if self.pos != self.length:
            raise ValueError(
                f"Unexpected character {self.pattern[self.pos]!r} at index {self.pos} "
                f"in pattern {self.pattern!r}"
            )

        if not anchored:
            # Unanchored DPI signatures match anywhere in the payload stream.
            dot_star = StarNode(CharSetNode(ALL_BYTES_MASK))
            node = ConcatNode(dot_star, node)
        return node

    def _parse_alternation(self) -> RegexNode:
        branches = [self._parse_concatenation()]
        while self.pos < self.length and self.pattern[self.pos] == "|":
            self.pos += 1
            branches.append(self._parse_concatenation())
        node = branches[0]
        for branch in branches[1:]:
            node = AltNode(node, branch)
        return node

    def _parse_concatenation(self) -> RegexNode:
        items: list[RegexNode] = []
        while self.pos < self.length:
            ch = self.pattern[self.pos]
            if ch in (")", "|"):
                break
            items.append(self._parse_quantified())
        if not items:
            return EpsilonNode()
        node = items[0]
        for item in items[1:]:
            node = ConcatNode(node, item)
        return node

    def _parse_quantified(self) -> RegexNode:
        atom = self._parse_atom()
        while self.pos < self.length:
            ch = self.pattern[self.pos]
            if ch == "*":
                self.pos += 1
                atom = StarNode(atom)
            elif ch == "+":
                self.pos += 1
                atom = ConcatNode(atom, StarNode(atom))
            elif ch == "?":
                self.pos += 1
                atom = AltNode(atom, EpsilonNode())
            elif ch == "{":
                atom = self._apply_bounded_repetition(atom)
            else:
                break
        return atom

    def _apply_bounded_repetition(self, atom: RegexNode) -> RegexNode:
        """Parse `{m}`, `{m,}`, or `{m,n}` and expand into AST nodes."""
        start_pos = self.pos
        self.pos += 1  # consume '{'

        min_count = self._read_digits()
        if min_count is None:
            raise ValueError(
                f"Malformed bounded repetition at index {start_pos} in {self.pattern!r}"
            )

        max_count: int | None = min_count
        if self.pos < self.length and self.pattern[self.pos] == ",":
            self.pos += 1
            if self.pos < self.length and self.pattern[self.pos] == "}":
                max_count = None
            else:
                max_count = self._read_digits()
                if max_count is None:
                    raise ValueError(
                        f"Malformed upper bound at index {start_pos} in {self.pattern!r}"
                    )

        if self.pos >= self.length or self.pattern[self.pos] != "}":
            raise ValueError(
                f"Unclosed '{{' at index {start_pos} in {self.pattern!r}"
            )
        self.pos += 1  # consume '}'

        if max_count is not None and max_count < min_count:
            raise ValueError(
                f"Invalid repetition range {{{min_count},{max_count}}} in {self.pattern!r}"
            )

        parts: list[RegexNode] = [atom for _ in range(min_count)]
        if max_count is None:
            parts.append(StarNode(atom))
        else:
            for _ in range(max_count - min_count):
                parts.append(AltNode(atom, EpsilonNode()))

        if not parts:
            return EpsilonNode()
        node = parts[0]
        for part in parts[1:]:
            node = ConcatNode(node, part)
        return node

    def _read_digits(self) -> int | None:
        start = self.pos
        while self.pos < self.length and self.pattern[self.pos].isdigit():
            self.pos += 1
        if self.pos == start:
            return None
        return int(self.pattern[start : self.pos])

    def _parse_atom(self) -> RegexNode:
        ch = self.pattern[self.pos]
        if ch == "(":
            self.pos += 1
            # Support optional non-capturing group prefix `(?:...)`.
            if self.pattern[self.pos : self.pos + 2] == "?:":
                self.pos += 2
            inner = self._parse_alternation()
            if self.pos >= self.length or self.pattern[self.pos] != ")":
                raise ValueError(f"Unclosed '(' in pattern {self.pattern!r}")
            self.pos += 1
            return inner
        if ch == "[":
            return CharSetNode(self._parse_char_class())
        if ch == ".":
            self.pos += 1
            return CharSetNode(ALL_BYTES_MASK)
        if ch == "\\":
            return CharSetNode(self._parse_escape_mask())
        if ch in ("*", "+", "?", "{"):
            raise ValueError(
                f"Dangling quantifier {ch!r} at index {self.pos} in {self.pattern!r}"
            )
        self.pos += 1
        return CharSetNode(_single_byte_mask(ord(ch) & 0xFF))

    def _parse_escape_mask(self) -> int:
        self.pos += 1  # consume '\'
        if self.pos >= self.length:
            raise ValueError(f"Trailing backslash in pattern {self.pattern!r}")
        esc = self.pattern[self.pos]
        self.pos += 1
        if esc == "x":
            if self.pos + 2 > self.length:
                raise ValueError(f"Incomplete hex escape in {self.pattern!r}")
            hex_digits = self.pattern[self.pos : self.pos + 2]
            try:
                byte_val = int(hex_digits, 16)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid hex escape \\x{hex_digits} in {self.pattern!r}"
                ) from exc
            self.pos += 2
            return _single_byte_mask(byte_val)
        if esc in _SIMPLE_ESCAPES:
            return _SIMPLE_ESCAPES[esc]
        return _single_byte_mask(ord(esc) & 0xFF)

    def _parse_class_item(self) -> tuple[int, int | None]:
        """Return `(mask, single_byte_or_None)` for an element inside `[...]`."""
        ch = self.pattern[self.pos]
        if ch == "\\":
            mask = self._parse_escape_mask()
            # Check if the escape represents a single concrete byte (for ranges).
            if mask.bit_count() == 1:
                return mask, mask.bit_length() - 1
            return mask, None
        self.pos += 1
        b = ord(ch) & 0xFF
        return _single_byte_mask(b), b

    def _parse_char_class(self) -> int:
        start_pos = self.pos
        self.pos += 1  # consume '['
        negated = False
        if self.pos < self.length and self.pattern[self.pos] == "^":
            negated = True
            self.pos += 1

        mask = 0
        first = True
        while self.pos < self.length:
            if self.pattern[self.pos] == "]" and not first:
                self.pos += 1
                return (ALL_BYTES_MASK ^ mask) if negated else mask
            first = False

            item_mask, single_start = self._parse_class_item()
            if (
                single_start is not None
                and self.pos + 1 < self.length
                and self.pattern[self.pos] == "-"
                and self.pattern[self.pos + 1] != "]"
            ):
                self.pos += 1  # consume '-'
                end_mask, single_end = self._parse_class_item()
                if single_end is None:
                    raise ValueError(
                        f"Invalid character range in class at {start_pos} of {self.pattern!r}"
                    )
                mask |= _range_mask(single_start, single_end)
            else:
                mask |= item_mask

        raise ValueError(f"Unclosed '[' at index {start_pos} in {self.pattern!r}")


def parse_regex(pattern: str) -> RegexNode:
    """Parse a regular expression pattern string into an AST."""
    return RegexParser(pattern).parse()


# ---------------------------------------------------------------------------
# Thompson's Construction (AST -> NFA)
# ---------------------------------------------------------------------------


class NFA:
    """Nondeterministic Finite Automaton with byte-mask and epsilon transitions."""

    def __init__(self) -> None:
        self.eps_transitions: list[list[int]] = []
        self.char_transitions: list[list[tuple[int, int]]] = []
        self.accept_rules: dict[int, frozenset[int]] = {}
        self.start: int = self.new_state()

    def new_state(self) -> int:
        state_id = len(self.eps_transitions)
        self.eps_transitions.append([])
        self.char_transitions.append([])
        return state_id

    def add_eps(self, src: int, dst: int) -> None:
        self.eps_transitions[src].append(dst)

    def add_char(self, src: int, mask: int, dst: int) -> None:
        if mask:
            self.char_transitions[src].append((mask, dst))

    def build_fragment(self, node: RegexNode) -> tuple[int, int]:
        """Recursively construct a Thompson NFA fragment `(start, end)`."""
        if isinstance(node, EpsilonNode):
            s = self.new_state()
            e = self.new_state()
            self.add_eps(s, e)
            return s, e

        if isinstance(node, CharSetNode):
            s = self.new_state()
            e = self.new_state()
            self.add_char(s, node.mask, e)
            return s, e

        if isinstance(node, ConcatNode):
            s1, e1 = self.build_fragment(node.left)
            s2, e2 = self.build_fragment(node.right)
            self.add_eps(e1, s2)
            return s1, e2

        if isinstance(node, AltNode):
            s = self.new_state()
            e = self.new_state()
            s1, e1 = self.build_fragment(node.left)
            s2, e2 = self.build_fragment(node.right)
            self.add_eps(s, s1)
            self.add_eps(s, s2)
            self.add_eps(e1, e)
            self.add_eps(e2, e)
            return s, e

        if isinstance(node, StarNode):
            s = self.new_state()
            e = self.new_state()
            s1, e1 = self.build_fragment(node.child)
            self.add_eps(s, s1)
            self.add_eps(s, e)
            self.add_eps(e1, s1)
            self.add_eps(e1, e)
            return s, e

        raise TypeError(f"Unsupported AST node: {type(node).__name__}")


# ---------------------------------------------------------------------------
# Subset Construction (NFA -> DFA with Minterms) & Hopcroft Minimization
# ---------------------------------------------------------------------------


def _compute_minterms(masks: Iterable[int]) -> tuple[list[int], tuple[int, ...]]:
    """
    Partition the 256-byte alphabet into disjoint equivalence classes (minterms).

    Bytes in the same minterm trigger the exact same NFA transitions, reducing
    the effective alphabet from 256 symbols to typically 5-25 classes.
    """
    partition = [ALL_BYTES_MASK]
    seen_masks: set[int] = set()
    for mask in masks:
        if mask == 0 or mask == ALL_BYTES_MASK or mask in seen_masks:
            continue
        seen_masks.add(mask)
        next_partition: list[int] = []
        inv_mask = ALL_BYTES_MASK ^ mask
        for block in partition:
            inside = block & mask
            outside = block & inv_mask
            if inside:
                next_partition.append(inside)
            if outside:
                next_partition.append(outside)
        partition = next_partition

    byte_to_class = [0] * 256
    for cls_idx, block in enumerate(partition):
        m = block
        while m:
            lsb = m & -m
            byte_to_class[lsb.bit_length() - 1] = cls_idx
            m ^= lsb
    return partition, tuple(byte_to_class)


def _compute_epsilon_closures(nfa: NFA) -> list[int]:
    """Compute epsilon-closure of each NFA state as an integer bitmask."""
    num_states = len(nfa.eps_transitions)
    closures: list[int] = [0] * num_states
    for start in range(num_states):
        visited = 1 << start
        stack = [start]
        while stack:
            curr = stack.pop()
            for nxt in nfa.eps_transitions[curr]:
                bit = 1 << nxt
                if not (visited & bit):
                    visited |= bit
                    stack.append(nxt)
        closures[start] = visited
    return closures


def _subset_construction(
    nfa: NFA,
) -> tuple[int, list[list[int]], list[frozenset[int]], tuple[int, ...], int]:
    """Convert an NFA to an unminimized DFA using minterm equivalence classes."""
    all_masks = (mask for trans in nfa.char_transitions for mask, _ in trans)
    minterms, byte_to_class = _compute_minterms(all_masks)
    num_classes = len(minterms)
    num_nfa = len(nfa.eps_transitions)

    eps_closures = _compute_epsilon_closures(nfa)

    # Precompute epsilon-closed target mask for every (nfa_state, minterm_class).
    trans_closure: list[list[int]] = [[0] * num_classes for _ in range(num_nfa)]
    for s in range(num_nfa):
        for mask, dst in nfa.char_transitions[s]:
            dst_closure = eps_closures[dst]
            for c_idx, c_mask in enumerate(minterms):
                if mask & c_mask:
                    trans_closure[s][c_idx] |= dst_closure

    nfa_accept = nfa.accept_rules
    start_mask = eps_closures[nfa.start]

    state_map: dict[int, int] = {start_mask: 0}
    queue: deque[int] = deque([start_mask])
    transitions: list[list[int]] = []
    accepting: list[frozenset[int]] = []

    while queue:
        curr_mask = queue.popleft()

        # Extract active NFA states once per DFA state to compute both
        # accepted rules and outgoing transitions across all minterms.
        matched_rules: set[int] = set()
        active_rows: list[list[int]] = []
        m = curr_mask
        while m:
            lsb = m & -m
            s_idx = lsb.bit_length() - 1
            active_rows.append(trans_closure[s_idx])
            if s_idx in nfa_accept:
                matched_rules.update(nfa_accept[s_idx])
            m ^= lsb
        accepting.append(frozenset(matched_rules))

        row = [0] * num_classes
        for c_idx in range(num_classes):
            next_mask = 0
            for t_row in active_rows:
                next_mask |= t_row[c_idx]
            nxt_id = state_map.get(next_mask)
            if nxt_id is None:
                nxt_id = len(state_map)
                state_map[next_mask] = nxt_id
                queue.append(next_mask)
            row[c_idx] = nxt_id
        transitions.append(row)

    return 0, transitions, accepting, byte_to_class, num_classes


def _hopcroft_minimize(
    start_state: int,
    transitions: list[list[int]],
    accepting: list[frozenset[int]],
    num_classes: int,
) -> tuple[int, tuple[tuple[int, ...], ...], tuple[frozenset[int], ...]]:
    """
    Minimize a DFA via Hopcroft's partition refinement algorithm.

    Initial partitions group states by their exact `frozenset` of accepted
    rule IDs so multi-pattern rule identification remains exact.
    """
    num_states = len(transitions)
    if num_states <= 1:
        return (
            0,
            tuple(tuple(row) for row in transitions),
            tuple(accepting),
        )

    # Initial partition by accepted rule set.
    groups_by_accept: dict[frozenset[int], list[int]] = {}
    for s, acc in enumerate(accepting):
        groups_by_accept.setdefault(acc, []).append(s)

    partitions: list[list[int]] = list(groups_by_accept.values())
    if len(partitions) == num_states:
        # Every state has a distinct accepting set; already minimal.
        return (
            start_state,
            tuple(tuple(row) for row in transitions),
            tuple(accepting),
        )

    block_of = [0] * num_states
    for b_id, block in enumerate(partitions):
        for s in block:
            block_of[s] = b_id

    # Build inverse transitions: inv[target][class] -> list of source states.
    inv: list[list[list[int]]] = [
        [[] for _ in range(num_classes)] for _ in range(num_states)
    ]
    for src, row in enumerate(transitions):
        for c_idx, dst in enumerate(row):
            inv[dst][c_idx].append(src)

    # Seed worklist with all blocks except the largest one (Hopcroft optimization).
    largest_b = max(range(len(partitions)), key=lambda i: len(partitions[i]))
    worklist: deque[int] = deque()
    in_worklist: list[bool] = [False] * len(partitions)
    for b_id in range(len(partitions)):
        if b_id != largest_b or len(partitions) == 1:
            worklist.append(b_id)
            in_worklist[b_id] = True

    while worklist:
        splitter_id = worklist.popleft()
        in_worklist[splitter_id] = False
        splitter = partitions[splitter_id]

        for c_idx in range(num_classes):
            affected_by_block: dict[int, list[int]] = {}
            for target in splitter:
                for src in inv[target][c_idx]:
                    b_id = block_of[src]
                    affected_by_block.setdefault(b_id, []).append(src)

            for b_id, in_x in affected_by_block.items():
                block = partitions[b_id]
                if len(in_x) == len(block):
                    continue
                in_x_set = set(in_x)
                y1 = in_x
                y2 = [s for s in block if s not in in_x_set]
                if not y1 or not y2:
                    continue

                # Keep the larger half in `b_id` and allocate a new block for the smaller half.
                if len(y1) >= len(y2):
                    keep, split = y1, y2
                else:
                    keep, split = y2, y1

                partitions[b_id] = keep
                new_id = len(partitions)
                partitions.append(split)
                in_worklist.append(False)
                for s in split:
                    block_of[s] = new_id

                if in_worklist[b_id] or len(split) <= len(keep):
                    worklist.append(new_id)
                    in_worklist[new_id] = True
                else:
                    worklist.append(b_id)
                    in_worklist[b_id] = True

    # Re-index blocks cleanly so the minimized start state is always 0.
    start_block = block_of[start_state]
    block_order = [start_block] + [i for i in range(len(partitions)) if i != start_block]
    old_to_new = [0] * len(partitions)
    for new_idx, old_idx in enumerate(block_order):
        old_to_new[old_idx] = new_idx

    min_transitions: list[tuple[int, ...]] = []
    min_accepting: list[frozenset[int]] = []
    for old_idx in block_order:
        rep = partitions[old_idx][0]
        min_accepting.append(accepting[rep])
        min_transitions.append(
            tuple(old_to_new[block_of[dst]] for dst in transitions[rep])
        )

    return 0, tuple(min_transitions), tuple(min_accepting)


# ---------------------------------------------------------------------------
# Public DFA Class & Multi-Pattern Compilation / DPI Matching
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DFA:
    """Minimized Deterministic Finite Automaton supporting multi-rule DPI matching."""

    num_states: int
    start_state: int
    transitions: tuple[tuple[int, ...], ...]
    byte_to_class: tuple[int, ...]
    accepting_rules: tuple[frozenset[int], ...]
    rule_patterns: dict[int, str]

    def match_payload(self, payload: bytes | bytearray | str) -> set[int]:
        """
        Scan `payload` byte-by-byte in O(1) time per byte.

        Returns the set of rule IDs whose signatures matched anywhere during
        traversal (following DPI semantics from Xu et al., 2018).
        """
        data = _coerce_payload_bytes(payload)
        state = self.start_state
        matched: set[int] = set()
        acc = self.accepting_rules
        if acc[state]:
            matched.update(acc[state])

        transitions = self.transitions
        b2c = self.byte_to_class
        for byte_val in data:
            state = transitions[state][b2c[byte_val]]
            rules = acc[state]
            if rules:
                matched.update(rules)
        return matched


def _coerce_payload_bytes(payload: bytes | bytearray | str) -> bytes:
    if isinstance(payload, (bytes, bytearray)):
        return bytes(payload)
    if isinstance(payload, str):
        try:
            return payload.encode("latin-1")
        except UnicodeEncodeError:
            return payload.encode("utf-8")
    raise TypeError(f"Expected bytes or str payload, got {type(payload).__name__}")


def compile_rules_to_dfa(
    rules: Sequence[str] | Sequence[tuple[int, str]],
) -> DFA:
    """
    Compile one or more regular expression rules into a single minimized DFA.

    Args:
        rules: Either a sequence of regex strings (assigned rule IDs 0..n-1)
               or a sequence of `(rule_id, pattern)` pairs so grouped DFAs
               preserve the original global rule IDs.

    Returns:
        A minimized `DFA` instance.
    """
    indexed_rules: list[tuple[int, str]] = []
    for idx, item in enumerate(rules):
        if isinstance(item, tuple):
            indexed_rules.append((int(item[0]), str(item[1])))
        else:
            indexed_rules.append((idx, str(item)))

    if not indexed_rules:
        return DFA(
            num_states=1,
            start_state=0,
            transitions=((0,),),
            byte_to_class=(0,) * 256,
            accepting_rules=(frozenset(),),
            rule_patterns={},
        )

    nfa = NFA()
    rule_patterns: dict[int, str] = {}
    for rule_id, pattern in indexed_rules:
        rule_patterns[rule_id] = pattern
        ast = parse_regex(pattern)
        frag_start, frag_end = nfa.build_fragment(ast)
        nfa.add_eps(nfa.start, frag_start)
        prev = nfa.accept_rules.get(frag_end, frozenset())
        nfa.accept_rules[frag_end] = prev | frozenset((rule_id,))

    start_state, transitions, accepting, byte_to_class, num_classes = (
        _subset_construction(nfa)
    )
    min_start, min_transitions, min_accepting = _hopcroft_minimize(
        start_state, transitions, accepting, num_classes
    )

    return DFA(
        num_states=len(min_transitions),
        start_state=min_start,
        transitions=min_transitions,
        byte_to_class=byte_to_class,
        accepting_rules=min_accepting,
        rule_patterns=rule_patterns,
    )


def match_payload(
    dfas: DFA | Sequence[DFA], payload: bytes | bytearray | str
) -> set[int]:
    """
    Match `payload` against a single DFA or a collection of grouped DFAs.

    Scanning across k grouped DFAs returns the union of matched rule IDs,
    matching the exact semantics of a single composite DFA.
    """
    if isinstance(dfas, DFA):
        return dfas.match_payload(payload)
    matched: set[int] = set()
    for dfa in dfas:
        matched.update(dfa.match_payload(payload))
    return matched
