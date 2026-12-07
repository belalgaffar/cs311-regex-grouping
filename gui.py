"""
Interactive Tkinter Desktop GUI for CS311 Regex Rule Grouping & DPI Matching.

Built using Python's built-in `tkinter` standard library only.
Provides:
1. Preset rule-set selector ("Paper Figure 2: 8 Rules", "Dot-Star: 4 Rules",
   "Custom Rules"), editable regex editor, and group count `k` spinbox.
2. "Run Grouping & Compare" action comparing Ungrouped DFA, Random Grouping,
   HI Only, OSG (Random Init), and HI + OSG with resulting rule partitions.
3. "Live DPI Payload Tester" comparing matched rules across grouped DFAs vs.
   the single composite ungrouped DFA.
"""

from __future__ import annotations

import codecs
import ctypes
import threading
import time
import tkinter as tk
from dataclasses import dataclass
from tkinter import messagebox, scrolledtext, ttk
from typing import Sequence

from grouping_algorithms import (
    compile_grouped_dfas,
    compute_cutsize,
    compute_interaction_matrix,
    heuristic_initialization,
    one_step_greedy,
    random_grouping,
    total_grouped_states,
)
from regex_dfa import DFA, compile_rules_to_dfa, match_payload

# ---------------------------------------------------------------------------
# Presets & Dark Theme Palette
# ---------------------------------------------------------------------------

PRESETS: dict[str, tuple[int, list[str]]] = {
    "Paper Figure 2: 8 Rules": (
        3,
        [
            "ab.*cd.*ef",
            "helloword",
            "gh.*ij.*kl",
            "mn.*op",
            r"HOST\x3A[^\r]*Server",
            "FROM.*TO:",
            "^mailmsg.*qq.com",
            r"\xFE.{3}\x02",
        ],
    ),
    "Dot-Star: 4 Rules": (
        2,
        [
            "ab.*cd",
            "ef.*gh",
            "ij.*kl",
            "mn.*op",
        ],
    ),
    "Custom Rules": (
        2,
        [
            r"^GET\x20[^\r]*HTTP/1\.[01]",
            r"Host\x3A[^\r]*\.com",
            "SELECT.*FROM",
            r"\xFE.{3}\x02",
        ],
    ),
}

THEME = {
    "bg": "#0f172a",          # Deep slate background
    "card": "#1e293b",        # Elevated card surface
    "input": "#0b1120",       # Text/input field background
    "border": "#334155",      # Subtle border
    "fg": "#f8fafc",          # Primary text
    "muted": "#94a3b8",       # Secondary text
    "accent": "#38bdf8",      # Sky-blue primary accent
    "accent_hover": "#0ea5e9",
    "btn_alt": "#334155",
    "success": "#22c55e",     # Emerald green
    "warning": "#f59e0b",     # Amber
    "danger": "#ef4444",      # Red
    "select": "#1d4ed8",      # Treeview selection
}


@dataclass
class MethodRow:
    """Summary metrics for a single DFA compilation/grouping strategy."""

    name: str
    states_display: str
    states_value: float
    reduction_pct: float
    cutsize_display: str
    time_ms: float


@dataclass
class ComparisonOutput:
    """Complete result bundle produced by `run_all_methods`."""

    rules: list[str]
    k: int
    rows: list[MethodRow]
    ungrouped_dfa: DFA
    hi_groups: list[list[int]]
    hi_dfas: list[DFA]
    osg_groups: list[list[int]]
    osg_dfas: list[DFA]
    hi_osg_groups: list[list[int]]
    hi_osg_dfas: list[DFA]
    matrix_time_ms: float


def run_all_methods(
    rules: Sequence[str], k: int, trials: int = 10
) -> ComparisonOutput:
    """
    Execute Ungrouped DFA, Random, HI Only, OSG (Random Init), and HI + OSG
    using functions imported from `grouping_algorithms.py` and `regex_dfa.py`.
    """
    rule_list = list(rules)
    n = len(rule_list)
    if n == 0:
        raise ValueError("Please enter at least one regular expression rule.")
    if k <= 0:
        raise ValueError("Number of groups k must be at least 1.")

    # 1. Ungrouped Single Composite DFA
    t0 = time.perf_counter()
    ungrouped_dfa = compile_rules_to_dfa(rule_list)
    ungrouped_ms = (time.perf_counter() - t0) * 1000.0
    ungrouped_states = ungrouped_dfa.num_states

    # Pairwise Interaction Matrix I_{ij}
    t_mat = time.perf_counter()
    single_states, matrix = compute_interaction_matrix(rule_list)
    matrix_ms = (time.perf_counter() - t_mat) * 1000.0

    # 2. Random Grouping (averaged across `trials` seeded runs)
    rand_states: list[int] = []
    rand_cuts: list[int] = []
    t0 = time.perf_counter()
    for seed in range(trials):
        grp = random_grouping(n, k, seed=seed)
        dfas = compile_grouped_dfas(rule_list, grp)
        rand_states.append(total_grouped_states(dfas))
        rand_cuts.append(compute_cutsize(grp, matrix))
    rand_ms = ((time.perf_counter() - t0) / trials) * 1000.0
    rand_avg_states = sum(rand_states) / trials
    rand_avg_cut = sum(rand_cuts) / trials

    # 3. HI Only (deterministic)
    t0 = time.perf_counter()
    hi_groups = heuristic_initialization(single_states, matrix, k)
    hi_dfas = compile_grouped_dfas(rule_list, hi_groups)
    hi_ms = (time.perf_counter() - t0) * 1000.0
    hi_states = total_grouped_states(hi_dfas)
    hi_cut = compute_cutsize(hi_groups, matrix)

    # 4. OSG with Random Initialization (averaged across `trials` runs)
    osg_states_list: list[int] = []
    osg_cuts: list[int] = []
    rep_osg_groups: list[list[int]] = []
    rep_osg_dfas: list[DFA] = []
    t0 = time.perf_counter()
    for seed in range(trials):
        grp = one_step_greedy(matrix, k, seed=seed)
        dfas = compile_grouped_dfas(rule_list, grp)
        osg_states_list.append(total_grouped_states(dfas))
        osg_cuts.append(compute_cutsize(grp, matrix))
        if seed == 0:
            rep_osg_groups = grp
            rep_osg_dfas = dfas
    osg_ms = ((time.perf_counter() - t0) / trials) * 1000.0
    osg_avg_states = sum(osg_states_list) / trials
    osg_avg_cut = sum(osg_cuts) / trials

    # 5. HI + OSG (deterministic)
    t0 = time.perf_counter()
    hi_init = heuristic_initialization(single_states, matrix, k)
    hi_osg_groups = one_step_greedy(matrix, k, initial_groups=hi_init)
    hi_osg_dfas = compile_grouped_dfas(rule_list, hi_osg_groups)
    hi_osg_ms = (time.perf_counter() - t0) * 1000.0
    hi_osg_states = total_grouped_states(hi_osg_dfas)
    hi_osg_cut = compute_cutsize(hi_osg_groups, matrix)

    def _reduction(val: float) -> float:
        return (1.0 - val / ungrouped_states) * 100.0 if ungrouped_states else 0.0

    rows = [
        MethodRow(
            name="Ungrouped DFA",
            states_display=f"{ungrouped_states}",
            states_value=float(ungrouped_states),
            reduction_pct=0.0,
            cutsize_display="0",
            time_ms=ungrouped_ms,
        ),
        MethodRow(
            name=f"Random ({trials}-run avg)",
            states_display=f"{rand_avg_states:.1f}",
            states_value=rand_avg_states,
            reduction_pct=_reduction(rand_avg_states),
            cutsize_display=f"{rand_avg_cut:.1f}",
            time_ms=rand_ms,
        ),
        MethodRow(
            name="HI Only",
            states_display=f"{hi_states}",
            states_value=float(hi_states),
            reduction_pct=_reduction(hi_states),
            cutsize_display=f"{hi_cut}",
            time_ms=hi_ms,
        ),
        MethodRow(
            name=f"OSG (Random, {trials}-run avg)",
            states_display=f"{osg_avg_states:.1f}",
            states_value=osg_avg_states,
            reduction_pct=_reduction(osg_avg_states),
            cutsize_display=f"{osg_avg_cut:.1f}",
            time_ms=osg_ms,
        ),
        MethodRow(
            name="HI + OSG",
            states_display=f"{hi_osg_states}",
            states_value=float(hi_osg_states),
            reduction_pct=_reduction(hi_osg_states),
            cutsize_display=f"{hi_osg_cut}",
            time_ms=hi_osg_ms,
        ),
    ]

    return ComparisonOutput(
        rules=rule_list,
        k=k,
        rows=rows,
        ungrouped_dfa=ungrouped_dfa,
        hi_groups=hi_groups,
        hi_dfas=hi_dfas,
        osg_groups=rep_osg_groups,
        osg_dfas=rep_osg_dfas,
        hi_osg_groups=hi_osg_groups,
        hi_osg_dfas=hi_osg_dfas,
        matrix_time_ms=matrix_ms,
    )


def decode_payload_input(raw_text: str, interpret_escapes: bool) -> bytes:
    """Convert GUI payload text (optionally decoding \\xHH, \\r, \\n) into bytes."""
    if interpret_escapes:
        decoded = codecs.decode(raw_text, "unicode_escape")
        return decoded.encode("latin-1", errors="replace")
    try:
        return raw_text.encode("latin-1")
    except UnicodeEncodeError:
        return raw_text.encode("utf-8")


# ---------------------------------------------------------------------------
# Tkinter Desktop Application
# ---------------------------------------------------------------------------


class RegexGroupingApp:
    """Modern dark-themed Tkinter desktop UI for CS311 rule grouping."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("CS311 — Regular Expression Rule Grouping & DPI Studio")
        self.root.geometry("1120x780")
        self.root.minsize(960, 680)
        self.root.configure(bg=THEME["bg"])

        self._latest_result: ComparisonOutput | None = None
        self._is_running = False

        self._configure_styles()
        self._build_layout()
        self._apply_preset("Paper Figure 2: 8 Rules")

    def _configure_styles(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")

        style.configure("App.TFrame", background=THEME["bg"])
        style.configure("Card.TFrame", background=THEME["card"])
        style.configure(
            "Title.TLabel",
            background=THEME["bg"],
            foreground=THEME["fg"],
            font=("Segoe UI", 16, "bold"),
        )
        style.configure(
            "Subtitle.TLabel",
            background=THEME["bg"],
            foreground=THEME["muted"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "CardTitle.TLabel",
            background=THEME["card"],
            foreground=THEME["accent"],
            font=("Segoe UI", 11, "bold"),
        )
        style.configure(
            "CardBody.TLabel",
            background=THEME["card"],
            foreground=THEME["fg"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "Muted.TLabel",
            background=THEME["card"],
            foreground=THEME["muted"],
            font=("Segoe UI", 9),
        )
        style.configure(
            "Dark.TCombobox",
            fieldbackground=THEME["input"],
            background=THEME["card"],
            foreground=THEME["fg"],
            arrowcolor=THEME["accent"],
            bordercolor=THEME["border"],
            lightcolor=THEME["border"],
            darkcolor=THEME["border"],
        )
        style.map(
            "Dark.TCombobox",
            fieldbackground=[("readonly", THEME["input"])],
            foreground=[("readonly", THEME["fg"])],
            selectbackground=[("readonly", THEME["select"])],
            selectforeground=[("readonly", THEME["fg"])],
        )
        style.configure(
            "Dark.TCheckbutton",
            background=THEME["card"],
            foreground=THEME["muted"],
            font=("Segoe UI", 9),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", THEME["card"])],
            foreground=[("active", THEME["fg"])],
        )
        style.configure(
            "Dark.Treeview",
            background=THEME["input"],
            fieldbackground=THEME["input"],
            foreground=THEME["fg"],
            bordercolor=THEME["border"],
            rowheight=28,
            font=("Consolas", 10),
        )
        style.configure(
            "Dark.Treeview.Heading",
            background=THEME["card"],
            foreground=THEME["accent"],
            bordercolor=THEME["border"],
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            "Dark.Treeview",
            background=[("selected", THEME["select"])],
            foreground=[("selected", THEME["fg"])],
        )

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, style="App.TFrame", padding=16)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=5)
        outer.columnconfigure(1, weight=7)
        outer.rowconfigure(1, weight=1)

        # Header
        header = ttk.Frame(outer, style="App.TFrame")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 12))
        header.columnconfigure(0, weight=1)

        ttk.Label(
            header,
            text="Regex Grouping & Deep Packet Inspection Studio",
            style="Title.TLabel",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="Xu, Su & Chen (PLOS ONE 2018)  •  Heuristic Initialization (HI) & One-Step Greedy (OSG)  •  CS311",
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(2, 0))

        self.status_var = tk.StringVar(value="Ready")
        self.status_label = tk.Label(
            header,
            textvariable=self.status_var,
            bg=THEME["card"],
            fg=THEME["accent"],
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=5,
            bd=1,
            relief="solid",
            highlightthickness=0,
        )
        self.status_label.grid(row=0, column=1, rowspan=2, sticky="e")

        # Left Pane: Rules Input & Controls
        left_card = tk.Frame(
            outer,
            bg=THEME["card"],
            bd=1,
            highlightbackground=THEME["border"],
            highlightthickness=1,
            padx=14,
            pady=14,
        )
        left_card.grid(row=1, column=0, sticky="nsew", padx=(0, 10))
        left_card.columnconfigure(0, weight=1)
        left_card.rowconfigure(3, weight=1)

        ttk.Label(
            left_card, text="1. Rule Set Configuration", style="CardTitle.TLabel"
        ).grid(row=0, column=0, sticky="w", pady=(0, 10))

        controls_row = ttk.Frame(left_card, style="Card.TFrame")
        controls_row.grid(row=1, column=0, sticky="ew", pady=(0, 10))
        controls_row.columnconfigure(1, weight=1)

        ttk.Label(controls_row, text="Preset:", style="CardBody.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 8)
        )
        self.preset_var = tk.StringVar(value="Paper Figure 2: 8 Rules")
        self.preset_combo = ttk.Combobox(
            controls_row,
            textvariable=self.preset_var,
            values=list(PRESETS.keys()),
            state="readonly",
            style="Dark.TCombobox",
        )
        self.preset_combo.grid(row=0, column=1, sticky="ew", padx=(0, 12))
        self.preset_combo.bind("<<ComboboxSelected>>", self._on_preset_selected)

        ttk.Label(controls_row, text="Groups (k):", style="CardBody.TLabel").grid(
            row=0, column=2, sticky="w", padx=(0, 6)
        )
        self.k_var = tk.IntVar(value=3)
        self.k_spinbox = tk.Spinbox(
            controls_row,
            from_=1,
            to=32,
            width=5,
            textvariable=self.k_var,
            bg=THEME["input"],
            fg=THEME["fg"],
            buttonbackground=THEME["card"],
            insertbackground=THEME["fg"],
            relief="flat",
            highlightbackground=THEME["border"],
            highlightthickness=1,
            font=("Consolas", 10, "bold"),
        )
        self.k_spinbox.grid(row=0, column=3, sticky="e")

        ttk.Label(
            left_card,
            text="Regex Rules (one pattern per line; supports ., *, +, ?, |, (), [^...], \\xHH, {n}):",
            style="Muted.TLabel",
            wraplength=420,
        ).grid(row=2, column=0, sticky="w", pady=(0, 6))

        self.rules_text = scrolledtext.ScrolledText(
            left_card,
            bg=THEME["input"],
            fg=THEME["fg"],
            insertbackground=THEME["accent"],
            selectbackground=THEME["select"],
            font=("Consolas", 10),
            relief="flat",
            highlightbackground=THEME["border"],
            highlightthickness=1,
            padx=8,
            pady=8,
            wrap="none",
        )
        self.rules_text.grid(row=3, column=0, sticky="nsew", pady=(0, 12))
        self.rules_text.bind("<KeyRelease>", self._on_rules_edited)

        self.run_btn = tk.Button(
            left_card,
            text="Run Grouping & Compare",
            command=self._on_run_clicked,
            bg=THEME["accent"],
            fg="#0b1120",
            activebackground=THEME["accent_hover"],
            activeforeground="#0b1120",
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            cursor="hand2",
            pady=9,
        )
        self.run_btn.grid(row=4, column=0, sticky="ew")

        # Right Pane: Comparison Table, Groups & Live DPI Tester
        right_pane = ttk.Frame(outer, style="App.TFrame")
        right_pane.grid(row=1, column=1, sticky="nsew")
        right_pane.columnconfigure(0, weight=1)
        right_pane.rowconfigure(0, weight=3)
        right_pane.rowconfigure(1, weight=2)

        # Top Right Card: Comparison Table + Resulting Rule Groups
        results_card = tk.Frame(
            right_pane,
            bg=THEME["card"],
            bd=1,
            highlightbackground=THEME["border"],
            highlightthickness=1,
            padx=14,
            pady=14,
        )
        results_card.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        results_card.columnconfigure(0, weight=1)
        results_card.rowconfigure(3, weight=1)

        top_bar = ttk.Frame(results_card, style="Card.TFrame")
        top_bar.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        top_bar.columnconfigure(0, weight=1)
        ttk.Label(
            top_bar,
            text="2. DFA State Reduction Comparison",
            style="CardTitle.TLabel",
        ).grid(row=0, column=0, sticky="w")
        self.matrix_time_var = tk.StringVar(value="")
        ttk.Label(
            top_bar, textvariable=self.matrix_time_var, style="Muted.TLabel"
        ).grid(row=0, column=1, sticky="e")

        columns = ("method", "states", "reduction", "cutsize", "time_ms")
        self.tree = ttk.Treeview(
            results_card,
            columns=columns,
            show="headings",
            height=5,
            style="Dark.Treeview",
        )
        self.tree.heading("method", text="Method", anchor="w")
        self.tree.heading("states", text="Total States", anchor="e")
        self.tree.heading("reduction", text="Reduction", anchor="e")
        self.tree.heading("cutsize", text="Cutsize", anchor="e")
        self.tree.heading("time_ms", text="Time (ms)", anchor="e")

        self.tree.column("method", width=210, anchor="w")
        self.tree.column("states", width=105, anchor="e")
        self.tree.column("reduction", width=95, anchor="e")
        self.tree.column("cutsize", width=85, anchor="e")
        self.tree.column("time_ms", width=95, anchor="e")
        self.tree.grid(row=1, column=0, sticky="ew", pady=(0, 10))

        ttk.Label(
            results_card,
            text="Resulting Rule Groups & Per-Group DFA Sizes:",
            style="Muted.TLabel",
        ).grid(row=2, column=0, sticky="w", pady=(0, 4))

        self.groups_text = scrolledtext.ScrolledText(
            results_card,
            bg=THEME["input"],
            fg=THEME["fg"],
            selectbackground=THEME["select"],
            font=("Consolas", 9),
            relief="flat",
            highlightbackground=THEME["border"],
            highlightthickness=1,
            padx=8,
            pady=8,
            height=7,
            state="disabled",
        )
        self.groups_text.grid(row=3, column=0, sticky="nsew")

        # Bottom Right Card: Live DPI Payload Tester
        dpi_card = tk.Frame(
            right_pane,
            bg=THEME["card"],
            bd=1,
            highlightbackground=THEME["border"],
            highlightthickness=1,
            padx=14,
            pady=14,
        )
        dpi_card.grid(row=1, column=0, sticky="nsew")
        dpi_card.columnconfigure(0, weight=1)
        dpi_card.rowconfigure(3, weight=1)

        dpi_header = ttk.Frame(dpi_card, style="Card.TFrame")
        dpi_header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        dpi_header.columnconfigure(0, weight=1)
        ttk.Label(
            dpi_header, text="3. Live DPI Payload Tester", style="CardTitle.TLabel"
        ).grid(row=0, column=0, sticky="w")

        self.escape_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            dpi_header,
            text="Interpret escapes (\\xHH, \\r, \\n)",
            variable=self.escape_var,
            style="Dark.TCheckbutton",
        ).grid(row=0, column=1, sticky="e")

        payload_row = ttk.Frame(dpi_card, style="Card.TFrame")
        payload_row.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        payload_row.columnconfigure(0, weight=1)

        self.payload_entry = tk.Entry(
            payload_row,
            bg=THEME["input"],
            fg=THEME["fg"],
            insertbackground=THEME["accent"],
            selectbackground=THEME["select"],
            relief="flat",
            highlightbackground=THEME["border"],
            highlightthickness=1,
            font=("Consolas", 10),
        )
        self.payload_entry.insert(
            0, r"mailmsg_sys@qq.com ab11cd22ef HOST:EdgeServer \xFE123\x02"
        )
        self.payload_entry.grid(row=0, column=0, sticky="ew", ipady=6, padx=(0, 10))
        self.payload_entry.bind("<Return>", lambda _e: self._on_scan_clicked())

        self.scan_btn = tk.Button(
            payload_row,
            text="Scan Packet",
            command=self._on_scan_clicked,
            bg=THEME["success"],
            fg="#052e16",
            activebackground="#16a34a",
            activeforeground="#052e16",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            cursor="hand2",
            padx=16,
            pady=6,
        )
        self.scan_btn.grid(row=0, column=1, sticky="e")

        self.dpi_badge_var = tk.StringVar(
            value="Click 'Run Grouping & Compare' first, then 'Scan Packet'."
        )
        self.dpi_badge = tk.Label(
            dpi_card,
            textvariable=self.dpi_badge_var,
            bg=THEME["card"],
            fg=THEME["muted"],
            font=("Segoe UI", 9, "bold"),
            anchor="w",
        )
        self.dpi_badge.grid(row=2, column=0, sticky="ew", pady=(0, 6))

        self.dpi_text = scrolledtext.ScrolledText(
            dpi_card,
            bg=THEME["input"],
            fg=THEME["fg"],
            selectbackground=THEME["select"],
            font=("Consolas", 9),
            relief="flat",
            highlightbackground=THEME["border"],
            highlightthickness=1,
            padx=8,
            pady=8,
            height=5,
            state="disabled",
        )
        self.dpi_text.grid(row=3, column=0, sticky="nsew")

    # ------------------------------------------------------------------
    # Event Handlers
    # ------------------------------------------------------------------

    def _apply_preset(self, name: str) -> None:
        default_k, rules = PRESETS[name]
        self.k_var.set(default_k)
        self.rules_text.delete("1.0", "end")
        self.rules_text.insert("1.0", "\n".join(rules))

    def _on_preset_selected(self, _event: tk.Event) -> None:
        self._apply_preset(self.preset_var.get())

    def _on_rules_edited(self, _event: tk.Event) -> None:
        current = self.preset_var.get()
        if current == "Custom Rules":
            return
        _, preset_rules = PRESETS[current]
        typed = [
            line.strip()
            for line in self.rules_text.get("1.0", "end").splitlines()
            if line.strip()
        ]
        if typed != preset_rules:
            self.preset_var.set("Custom Rules")

    def _read_inputs(self) -> tuple[list[str], int]:
        rules = [
            line.strip()
            for line in self.rules_text.get("1.0", "end").splitlines()
            if line.strip()
        ]
        if not rules:
            raise ValueError("Please enter at least one regex rule.")
        try:
            k = int(self.k_var.get())
        except (ValueError, tk.TclError) as exc:
            raise ValueError("Number of groups k must be a positive integer.") from exc
        if k < 1:
            raise ValueError("Number of groups k must be at least 1.")
        return rules, k

    def _set_busy(self, busy: bool, status: str) -> None:
        self._is_running = busy
        self.status_var.set(status)
        state = "disabled" if busy else "normal"
        self.run_btn.configure(state=state)
        self.scan_btn.configure(state=state)
        self.status_label.configure(
            fg=THEME["warning"] if busy else THEME["accent"]
        )

    def _on_run_clicked(self) -> None:
        if self._is_running:
            return
        try:
            rules, k = self._read_inputs()
        except ValueError as exc:
            messagebox.showerror("Invalid Input", str(exc))
            return

        self._set_busy(True, f"Compiling {len(rules)} rules & grouping (k={k})...")

        def worker() -> None:
            try:
                result = run_all_methods(rules, k)
            except Exception as exc:  # noqa: BLE001
                self.root.after(0, lambda err=exc: self._on_run_error(err))
                return
            self.root.after(0, lambda res=result: self._on_run_complete(res))

        threading.Thread(target=worker, daemon=True).start()

    def _on_run_error(self, exc: Exception) -> None:
        self._set_busy(False, "Error")
        messagebox.showerror("Compilation Error", str(exc))

    def _on_run_complete(self, result: ComparisonOutput) -> None:
        self._latest_result = result
        self._set_busy(False, f"Done ({len(result.rules)} rules, k={result.k})")
        self.matrix_time_var.set(
            f"Interaction Matrix: {result.matrix_time_ms:.2f} ms"
        )

        # Populate comparison table
        for item_id in self.tree.get_children():
            self.tree.delete(item_id)
        for row in result.rows:
            self.tree.insert(
                "",
                "end",
                values=(
                    row.name,
                    row.states_display,
                    f"{row.reduction_pct:.2f}%",
                    row.cutsize_display,
                    f"{row.time_ms:.2f}",
                ),
            )

        # Populate resulting groups
        lines: list[str] = []
        for label, groups, dfas in (
            ("HI + OSG (Recommended Deterministic)", result.hi_osg_groups, result.hi_osg_dfas),
            ("HI Only", result.hi_groups, result.hi_dfas),
            ("OSG (Random Init, seed=0)", result.osg_groups, result.osg_dfas),
        ):
            total_st = total_grouped_states(dfas)
            lines.append(f"=== {label} | Total States: {total_st} ===")
            for g_idx, (grp, dfa) in enumerate(zip(groups, dfas)):
                rule_tags = ", ".join(
                    f"r{idx}({result.rules[idx]})" for idx in sorted(grp)
                )
                lines.append(
                    f"  Group {g_idx} [{dfa.num_states:>3} states]: {rule_tags or '(empty)'}"
                )
            lines.append("")

        self._set_readonly_text(self.groups_text, "\n".join(lines).rstrip())
        self._on_scan_clicked()

    def _on_scan_clicked(self) -> None:
        if self._latest_result is None:
            messagebox.showinfo(
                "Compile Required",
                "Click 'Run Grouping & Compare' first to compile the DFAs.",
            )
            return

        raw_payload = self.payload_entry.get()
        try:
            payload_bytes = decode_payload_input(raw_payload, self.escape_var.get())
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Invalid Escape Sequence", str(exc))
            return

        res = self._latest_result
        ungrouped_hits = sorted(match_payload(res.ungrouped_dfa, payload_bytes))
        grouped_hits = sorted(match_payload(res.hi_osg_dfas, payload_bytes))
        equivalent = ungrouped_hits == grouped_hits

        if equivalent:
            self.dpi_badge_var.set(
                f"EQUIVALENT: Grouped HI+OSG DFAs and Ungrouped DFA matched {len(grouped_hits)} rule(s)."
            )
            self.dpi_badge.configure(fg=THEME["success"])
        else:
            self.dpi_badge_var.set("MISMATCH between grouped and ungrouped DFAs!")
            self.dpi_badge.configure(fg=THEME["danger"])

        def _fmt(hits: list[int]) -> str:
            if not hits:
                return "None"
            return ", ".join(f"r{idx}: {res.rules[idx]}" for idx in hits)

        report = (
            f"Payload ({len(payload_bytes)} bytes): {payload_bytes!r}\n"
            f"Ungrouped DFA matched : {ungrouped_hits} -> {_fmt(ungrouped_hits)}\n"
            f"Grouped DFAs matched  : {grouped_hits} -> {_fmt(grouped_hits)}"
        )
        self._set_readonly_text(self.dpi_text, report)

    @staticmethod
    def _set_readonly_text(widget: scrolledtext.ScrolledText, content: str) -> None:
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", content)
        widget.configure(state="disabled")


def _enable_windows_dpi_awareness() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:  # noqa: BLE001
        pass


def main() -> None:
    _enable_windows_dpi_awareness()
    root = tk.Tk()
    RegexGroupingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
