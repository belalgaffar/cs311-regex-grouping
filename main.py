"""
CS311 Phase 2 Benchmark & Live DPI Demonstration Script.

Compares five regular-expression DFA compilation/grouping strategies:
1. Ungrouped DFA (Single Composite DFA)
2. Random Grouping
3. Heuristic Initialization (HI Only)
4. One-Step Greedy with Random Initialization (OSG - Random Init)
5. Heuristic Initialization + One-Step Greedy (HI + OSG)

Evaluates across three datasets:
- Case 1: 4 dot-star interaction patterns (k = 2)
- Case 2: Exact 8-rule dataset from Figures 2 & 3 of Xu et al. (2018) (k = 3)
- Case 3: 12-rule mixed DPI/NIDS signature dataset (k = 4)

Finally demonstrates live Deep Packet Inspection (DPI) payload matching to
prove exact semantic equivalence between ungrouped and grouped DFAs.
"""

from __future__ import annotations

import time
from typing import Sequence

from grouping_algorithms import (
    compile_grouped_dfas,
    compute_cutsize,
    compute_expansion_power,
    compute_interaction_matrix,
    heuristic_initialization,
    one_step_greedy,
    random_grouping,
    total_grouped_states,
)
from regex_dfa import DFA, compile_rules_to_dfa, match_payload


def _format_groups(groups: Sequence[Sequence[int]]) -> str:
    return " | ".join(
        "{" + ",".join(str(idx) for idx in sorted(grp)) + "}" for grp in groups
    )


def _print_matrix(
    rules: Sequence[str],
    single_states: Sequence[int],
    matrix: Sequence[Sequence[int]],
    ep: Sequence[float],
) -> None:
    n = len(rules)
    print("\n  Rule Index, Single-Rule DFA States (S_i), and Expansion Power (EP_i):")
    for i, rule in enumerate(rules):
        print(f"    r{i}: S_{i}={single_states[i]:>2}, EP_{i}={ep[i]:>5.2f}  | {rule}")

    print("\n  Pairwise Interaction Matrix I_{ij} = S_{ij} - S_i - S_j:")
    header = "       " + "".join(f"   r{j:<2}" for j in range(n))
    print(header)
    for i in range(n):
        row_str = "".join(f"{matrix[i][j]:>6}" for j in range(n))
        print(f"    r{i:<2} {row_str}")


def run_benchmark_case(
    title: str,
    rules: Sequence[str],
    k: int,
    trials: int = 10,
    show_matrix: bool = False,
) -> tuple[DFA, list[DFA]]:
    """Run all 5 methods on `rules` with `k` groups and print comparison table."""
    print("=" * 84)
    print(f"{title} (n={len(rules)} rules, k={k} groups)")
    print("=" * 84)

    # 1. Ungrouped Single Composite DFA
    t0 = time.perf_counter()
    ungrouped_dfa = compile_rules_to_dfa(rules)
    ungrouped_time_ms = (time.perf_counter() - t0) * 1000.0
    ungrouped_states = ungrouped_dfa.num_states

    # Precompute interaction matrix once (shared preprocessing for HI & OSG).
    t_mat_start = time.perf_counter()
    single_states, matrix = compute_interaction_matrix(rules)
    ep = compute_expansion_power(single_states, matrix)
    mat_time_ms = (time.perf_counter() - t_mat_start) * 1000.0

    if show_matrix:
        _print_matrix(rules, single_states, matrix, ep)

    # 2. Random Grouping (averaged over `trials` seeded runs)
    rand_states_list: list[int] = []
    rand_cuts: list[int] = []
    t0 = time.perf_counter()
    rep_rand_groups: list[list[int]] = []
    for seed in range(trials):
        grp = random_grouping(len(rules), k, seed=seed)
        dfas = compile_grouped_dfas(rules, grp)
        rand_states_list.append(total_grouped_states(dfas))
        rand_cuts.append(compute_cutsize(grp, matrix))
        if seed == 0:
            rep_rand_groups = grp
    rand_time_ms = ((time.perf_counter() - t0) / trials) * 1000.0
    rand_avg_states = sum(rand_states_list) / trials
    rand_avg_cut = sum(rand_cuts) / trials

    # 3. HI Only (deterministic)
    t0 = time.perf_counter()
    hi_groups = heuristic_initialization(single_states, matrix, k)
    hi_dfas = compile_grouped_dfas(rules, hi_groups)
    hi_time_ms = (time.perf_counter() - t0) * 1000.0
    hi_states = total_grouped_states(hi_dfas)
    hi_cut = compute_cutsize(hi_groups, matrix)

    # 4. OSG with Random Initialization (averaged over `trials` seeded runs)
    osg_states_list: list[int] = []
    osg_cuts: list[int] = []
    t0 = time.perf_counter()
    for seed in range(trials):
        grp = one_step_greedy(matrix, k, seed=seed)
        dfas = compile_grouped_dfas(rules, grp)
        osg_states_list.append(total_grouped_states(dfas))
        osg_cuts.append(compute_cutsize(grp, matrix))
    osg_time_ms = ((time.perf_counter() - t0) / trials) * 1000.0
    osg_avg_states = sum(osg_states_list) / trials
    osg_avg_cut = sum(osg_cuts) / trials

    # 5. HI + OSG (deterministic)
    t0 = time.perf_counter()
    hi_init = heuristic_initialization(single_states, matrix, k)
    hi_osg_groups = one_step_greedy(matrix, k, initial_groups=hi_init)
    hi_osg_dfas = compile_grouped_dfas(rules, hi_osg_groups)
    hi_osg_time_ms = (time.perf_counter() - t0) * 1000.0
    hi_osg_states = total_grouped_states(hi_osg_dfas)
    hi_osg_cut = compute_cutsize(hi_osg_groups, matrix)

    print(f"\n  Interaction Matrix Computation Time: {mat_time_ms:.2f} ms")
    print(
        f"  {'Method':<28} {'Total States':>13} {'Reduction':>10} {'Cutsize':>9} {'Time (ms)':>11}"
    )
    print("  " + "-" * 75)

    def _row(
        name: str, states_val: float, cut_val: float, time_val: float, is_avg: bool = False
    ) -> None:
        reduction = (1.0 - states_val / ungrouped_states) * 100.0
        st_str = f"{states_val:>10.1f}" if is_avg else f"{int(states_val):>10d}"
        cut_str = f"{cut_val:>9.1f}" if is_avg else f"{int(cut_val):>9d}"
        print(
            f"  {name:<28} {st_str:>13} {reduction:>9.2f}% {cut_str:>9} {time_val:>11.2f}"
        )

    _row("Ungrouped DFA", ungrouped_states, 0, ungrouped_time_ms)
    _row(
        f"Random Grouping ({trials}-run avg)",
        rand_avg_states,
        rand_avg_cut,
        rand_time_ms,
        is_avg=True,
    )
    _row("HI Only", hi_states, hi_cut, hi_time_ms)
    _row(
        f"OSG (Random, {trials}-run avg)",
        osg_avg_states,
        osg_avg_cut,
        osg_time_ms,
        is_avg=True,
    )
    _row("HI + OSG", hi_osg_states, hi_osg_cut, hi_osg_time_ms)

    print("\n  Deterministic Grouping Partitions & Per-Group DFA States:")
    print(f"    Random (seed=0): {_format_groups(rep_rand_groups)} -> {rand_states_list[0]} states")
    print(
        f"    HI Only:         {_format_groups(hi_groups)} -> "
        f"{[d.num_states for d in hi_dfas]} (sum={hi_states})"
    )
    print(
        f"    HI + OSG:        {_format_groups(hi_osg_groups)} -> "
        f"{[d.num_states for d in hi_osg_dfas]} (sum={hi_osg_states})"
    )
    print()
    return ungrouped_dfa, hi_osg_dfas


def demonstrate_live_dpi(
    rules: Sequence[str],
    ungrouped_dfa: DFA,
    grouped_dfas: Sequence[DFA],
) -> None:
    """Demonstrate O(1)/byte DPI matching equivalence on sample packet payloads."""
    print("=" * 84)
    print("Live DPI Payload Matching Equivalence Check (Case 2: 8 Paper Rules, k=3)")
    print("=" * 84)

    sample_payloads = [
        ("Clean HTTP traffic", b"GET /index.html HTTP/1.1\r\nAccept: */*\r\n"),
        ("HTTP Host header", b"GET / HTTP/1.1\r\nHOST: api.service.local Server\r\n"),
        ("Anchored mailmsg + mn.*op", b"mailmsg_alert@qq.com payload mn123op"),
        ("Unanchored mailmsg (no match)", b"fwd: mailmsg_alert@qq.com"),
        ("Binary framing signature", b"\x11\x22\xFE\xAA\xBB\xCC\x02\x99"),
        (
            "Multi-signature stream",
            b"mailmsg_sys@qq.com ab11cd22ef HOST:EdgeServer FROM:a@x TO:b@y \xFE123\x02",
        ),
    ]

    for label, payload in sample_payloads:
        single_matched = sorted(match_payload(ungrouped_dfa, payload))
        grouped_matched = sorted(match_payload(grouped_dfas, payload))
        if single_matched != grouped_matched:
            raise AssertionError(
                f"Equivalence failure on {label}: {single_matched} != {grouped_matched}"
            )
        matched_desc = (
            ", ".join(f"r{idx}({rules[idx]})" for idx in grouped_matched)
            if grouped_matched
            else "None"
        )
        print(f"  [{label}]")
        print(f"    Ungrouped DFA matched : {single_matched}")
        print(f"    Grouped DFAs matched  : {grouped_matched}  [EQUIVALENT]")
        print(f"    Matched Signatures    : {matched_desc}")


def main() -> None:
    case1_rules = ["ab.*cd", "ef.*gh", "ij.*kl", "mn.*op"]

    # Exact 8-rule dataset from Figures 2 & 3 of Xu, Su, and Chen (2018).
    case2_rules = [
        "ab.*cd.*ef",
        "helloword",
        "gh.*ij.*kl",
        "mn.*op",
        r"HOST\x3A[^\r]*Server",
        "FROM.*TO:",
        "^mailmsg.*qq.com",
        r"\xFE.{3}\x02",
    ]

    # 12-rule mixed DPI / NIDS signature dataset (HTTP, FTP, SQLi, XSS, Binary, SSH, SMTP).
    case3_rules = [
        r"^GET\x20[^\r]*HTTP/1\.[01]",
        r"^POST\x20[^\r]*HTTP/1\.[01]",
        r"USER\x20[^\r]*\r\n",
        r"Host\x3A\x20[^\r]*\.com",
        r"SELECT.*FROM",
        r"UNION.*SELECT",
        r"<script.*>.*</script>",
        r"\x00\x01.{2}\xFF",
        r"^SSH-[12]\.[0-9]+",
        r"ehlo.*mail",
        r"cmd\.exe",
        r"/etc/passwd",
    ]

    run_benchmark_case(
        "Case 1: Dot-Star Interaction Patterns",
        case1_rules,
        k=2,
        show_matrix=True,
    )
    case2_ungrouped, case2_grouped = run_benchmark_case(
        "Case 2: Paper Benchmark Dataset (Figures 2 & 3)",
        case2_rules,
        k=3,
        show_matrix=True,
    )
    run_benchmark_case(
        "Case 3: Mixed DPI / NIDS Signature Dataset",
        case3_rules,
        k=4,
        show_matrix=False,
    )

    demonstrate_live_dpi(case2_rules, case2_ungrouped, case2_grouped)


if __name__ == "__main__":
    main()
