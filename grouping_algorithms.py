"""
Rule Grouping Algorithms for Regular Expression Matching.

Implements the methodology of Xu, Su, and Chen (2018):
- Pairwise Interaction Matrix (Eq. 1): I_{ij} = S_{ij} - S_i - S_j
- Expansion Power (Eq. 6): EP_i = (1/n) * sum_{j=1}^n (I_{ij} / S_j)
- Heuristic Initialization (HI, Algorithm 1)
- One-Step Greedy (OSG, Algorithm 2) for the NP-hard Maximum k-Cut problem
- Baselines: Random Grouping and Single Composite DFA (Ungrouped)

Reference:
    Xu C, Su J, Chen S (2018) Exploring efficient grouping algorithms in regular
    expression matching. PLoS ONE 13(10): e0206068.
    https://doi.org/10.1371/journal.pone.0206068
"""

from __future__ import annotations

import random
from typing import Sequence

from regex_dfa import DFA, compile_rules_to_dfa


def compute_interaction_matrix(
    rules: Sequence[str],
) -> tuple[list[int], list[list[int]]]:
    """
    Compute single-rule DFA state counts S_i and pairwise interaction matrix I_{ij}.

    Implements Eq. (1):
        I_{ij} = S_{ij} - S_i - S_j   for i != j, and I_{ii} = 0.

    Returns:
        (single_states, interaction_matrix) where `single_states[i]` is S_i and
        `interaction_matrix[i][j]` is I_{ij}.
    """
    n = len(rules)
    single_states = [compile_rules_to_dfa([rule]).num_states for rule in rules]
    interaction_matrix = [[0] * n for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            pair_states = compile_rules_to_dfa([rules[i], rules[j]]).num_states
            interaction = pair_states - single_states[i] - single_states[j]
            interaction_matrix[i][j] = interaction
            interaction_matrix[j][i] = interaction

    return single_states, interaction_matrix


def compute_expansion_power(
    single_states: Sequence[int],
    interaction_matrix: Sequence[Sequence[int]],
) -> list[float]:
    """
    Compute the Expansion Power EP_i for every rule using Eq. (6):
        EP_i = (1 / n) * sum_{j=1}^{n} (I_{ij} / S_j).
    """
    n = len(single_states)
    if n == 0:
        return []
    return [
        sum(interaction_matrix[i][j] / single_states[j] for j in range(n)) / n
        for i in range(n)
    ]


def heuristic_initialization(
    single_states: Sequence[int],
    interaction_matrix: Sequence[Sequence[int]],
    k: int,
) -> list[list[int]]:
    """
    Heuristic Initialization (HI) algorithm (Algorithm 1, Xu et al., 2018).

    Steps:
        1. Compute EP_i for each rule using Eq. (6).
        2. Sort rules by EP_i in descending order (tie-break by rule index).
        3. Place the top k rules into k separate groups.
        4. Assign each remaining rule sequentially to the group with the
           lowest cumulative EP, updating that group's total EP.

    Returns:
        List of k groups, where each group is a sorted list of rule indices.
    """
    if k <= 0:
        raise ValueError(f"Number of groups k must be positive, got {k}")
    n = len(single_states)
    groups: list[list[int]] = [[] for _ in range(k)]
    if n == 0:
        return groups

    ep = compute_expansion_power(single_states, interaction_matrix)
    ordered_rules = sorted(range(n), key=lambda idx: (-ep[idx], idx))

    group_ep = [0.0] * k
    initial_count = min(k, n)
    for g_idx in range(initial_count):
        rule_idx = ordered_rules[g_idx]
        groups[g_idx].append(rule_idx)
        group_ep[g_idx] += ep[rule_idx]

    for pos in range(initial_count, n):
        rule_idx = ordered_rules[pos]
        target_group = min(range(k), key=lambda g: (group_ep[g], g))
        groups[target_group].append(rule_idx)
        group_ep[target_group] += ep[rule_idx]

    for g in groups:
        g.sort()
    return groups


def random_grouping(
    num_rules: int, k: int, seed: int | None = None
) -> list[list[int]]:
    """
    Randomly partition `num_rules` rules into `k` disjoint groups.
    """
    if k <= 0:
        raise ValueError(f"Number of groups k must be positive, got {k}")
    rng = random.Random(seed)
    groups: list[list[int]] = [[] for _ in range(k)]
    for rule_idx in range(num_rules):
        groups[rng.randrange(k)].append(rule_idx)
    return groups


def compute_cutsize(
    groups: Sequence[Sequence[int]],
    interaction_matrix: Sequence[Sequence[int]],
) -> int:
    """
    Compute the Maximum k-Cut objective (sum of edge weights across distinct groups).
    """
    n = len(interaction_matrix)
    group_of = [0] * n
    for g_idx, group in enumerate(groups):
        for rule_idx in group:
            group_of[rule_idx] = g_idx

    cutsize = 0
    for i in range(n):
        gi = group_of[i]
        row = interaction_matrix[i]
        for j in range(i + 1, n):
            if gi != group_of[j]:
                cutsize += row[j]
    return cutsize


def _build_cutsize_matrix(
    group_of: Sequence[int],
    interaction_matrix: Sequence[Sequence[int]],
    k: int,
) -> list[list[int]]:
    """Compute C[i][j] = cutsize gain from moving rule i to group j."""
    n = len(group_of)
    matrix = [[0] * k for _ in range(n)]
    for i in range(n):
        cur_g = group_of[i]
        row_i = interaction_matrix[i]
        group_sums = [0] * k
        for u in range(n):
            if u != i:
                group_sums[group_of[u]] += row_i[u]
        intra = group_sums[cur_g]
        for j in range(k):
            if j != cur_g:
                matrix[i][j] = intra - group_sums[j]
    return matrix


def _update_cutsize_matrix(
    matrix: list[list[int]],
    group_of: Sequence[int],
    interaction_matrix: Sequence[Sequence[int]],
    moved_rule: int,
    old_group: int,
    new_group: int,
) -> None:
    """Incrementally update cutsize-increase matrix C after moving `moved_rule`."""
    n = len(group_of)
    k = len(matrix[0]) if n else 0

    gain = matrix[moved_rule][new_group]
    row_moved = matrix[moved_rule]
    for j in range(k):
        row_moved[j] -= gain

    weights = interaction_matrix[moved_rule]
    for i in range(n):
        if i == moved_rule:
            continue
        w = weights[i]
        if w == 0:
            continue
        gi = group_of[i]
        row_i = matrix[i]
        if gi == old_group:
            for j in range(k):
                if j != gi:
                    row_i[j] -= w
            row_i[new_group] -= w
        elif gi == new_group:
            for j in range(k):
                if j != gi:
                    row_i[j] += w
            row_i[old_group] += w
        else:
            row_i[old_group] += w
            row_i[new_group] -= w


def one_step_greedy(
    interaction_matrix: Sequence[Sequence[int]],
    k: int,
    initial_groups: Sequence[Sequence[int]] | None = None,
    seed: int | None = None,
    return_history: bool = False,
) -> list[list[int]] | tuple[list[list[int]], list[int]]:
    """
    One-Step Greedy (OSG) algorithm for Maximum k-Cut rule grouping (Algorithm 2).

    Repeatedly executes the single-rule move producing the largest positive
    cutsize increase C_{ij} in an inner loop (marking each moved rule once per
    pass), and repeats outer passes until no positive move remains.

    Args:
        interaction_matrix: Symmetric n x n interaction matrix I_{ij}.
        k: Target number of groups.
        initial_groups: Optional initial partition (e.g., from HI). If omitted,
                        a random initial partition is generated.
        seed: Optional RNG seed used when `initial_groups` is None.
        return_history: If True, returns `(groups, cutsize_history)`.

    Returns:
        Final k groups (or `(groups, cutsize_history)` when `return_history=True`).
    """
    if k <= 0:
        raise ValueError(f"Number of groups k must be positive, got {k}")
    n = len(interaction_matrix)
    if n == 0:
        empty = [[] for _ in range(k)]
        return (empty, [0]) if return_history else empty

    if initial_groups is None:
        start_groups = random_grouping(n, k, seed=seed)
    else:
        if len(initial_groups) != k:
            raise ValueError(
                f"Expected {k} initial groups, got {len(initial_groups)}"
            )
        start_groups = [list(g) for g in initial_groups]

    group_of = [0] * n
    seen = set()
    for g_idx, grp in enumerate(start_groups):
        for rule_idx in grp:
            group_of[rule_idx] = g_idx
            seen.add(rule_idx)
    if len(seen) != n:
        raise ValueError("Initial groups must partition all rule indices 0..n-1")

    cutsize = compute_cutsize(start_groups, interaction_matrix)
    history = [cutsize]
    cut_matrix = _build_cutsize_matrix(group_of, interaction_matrix, k)

    while True:
        marked = [False] * n
        improved = False

        while True:
            best_gain = 0
            best_move: tuple[int, int] | None = None
            for i in range(n):
                if marked[i]:
                    continue
                cur_g = group_of[i]
                row = cut_matrix[i]
                for j in range(k):
                    if j != cur_g and row[j] > best_gain:
                        best_gain = row[j]
                        best_move = (i, j)

            if best_move is None:
                break

            rg, gh = best_move
            old_g = group_of[rg]
            group_of[rg] = gh
            marked[rg] = True
            improved = True
            cutsize += best_gain
            history.append(cutsize)
            _update_cutsize_matrix(
                cut_matrix, group_of, interaction_matrix, rg, old_g, gh
            )

            if all(marked):
                break

        if not improved:
            break

    final_groups: list[list[int]] = [[] for _ in range(k)]
    for rule_idx, g_idx in enumerate(group_of):
        final_groups[g_idx].append(rule_idx)

    if return_history:
        return final_groups, history
    return final_groups


def compile_grouped_dfas(
    rules: Sequence[str], groups: Sequence[Sequence[int]]
) -> list[DFA]:
    """
    Compile each group of rule indices into an independent minimized DFA,
    preserving original global rule IDs for DPI matching equivalence.
    """
    dfas: list[DFA] = []
    for grp in groups:
        indexed = [(rule_idx, rules[rule_idx]) for rule_idx in grp]
        dfas.append(compile_rules_to_dfa(indexed))
    return dfas


def total_grouped_states(dfas: Sequence[DFA]) -> int:
    """Return the total number of states summed across all grouped DFAs."""
    return sum(dfa.num_states for dfa in dfas)
