"""
Automated Unit Test Suite for CS311 Regex Grouping Project.

Verifies:
1. Regex parser & Thompson/Subset/Hopcroft DFA state counts (dot-star,
   character classes, hex escapes, bounded repetitions, anchors).
2. Interaction matrix symmetry, zero diagonal, and Eq. (1) correctness.
3. Heuristic Initialization (HI) determinism and top-k dispersion.
4. One-Step Greedy (OSG) cutsize non-decreasing monotonicity.
5. Exact DPI payload matching equivalence between single ungrouped DFA
   and k grouped DFAs across all grouping strategies.
"""

import unittest

from grouping_algorithms import (
    compile_grouped_dfas,
    compute_cutsize,
    compute_expansion_power,
    compute_interaction_matrix,
    heuristic_initialization,
    one_step_greedy,
    random_grouping,
)
from regex_dfa import compile_rules_to_dfa, match_payload


class TestRegexDFA(unittest.TestCase):
    """Tests for regex parsing, DFA minimization, and DPI matching."""

    def test_single_dot_star_dfa_state_counts(self) -> None:
        # From Xu et al. (2018) Fig. 1A and 1B: ab.*cd and ef.*gh each have 5 states.
        dfa_ab = compile_rules_to_dfa(["ab.*cd"])
        dfa_ef = compile_rules_to_dfa(["ef.*gh"])
        self.assertEqual(dfa_ab.num_states, 5)
        self.assertEqual(dfa_ef.num_states, 5)

        # Plain literal string of length 9 ("helloword") has 10 states (0..9).
        dfa_hello = compile_rules_to_dfa(["helloword"])
        self.assertEqual(dfa_hello.num_states, 10)

        # Compiling ab.*cd and ef.*gh together causes state expansion (16 > 5 + 5).
        dfa_pair = compile_rules_to_dfa(["ab.*cd", "ef.*gh"])
        self.assertEqual(dfa_pair.num_states, 16)
        self.assertGreater(dfa_pair.num_states, dfa_ab.num_states + dfa_ef.num_states)

    def test_regex_syntax_features(self) -> None:
        rules = [
            r"HOST\x3A[^\r]*Server",  # hex escape + negated char class
            r"\xFE.{3}\x02",          # hex escapes + bounded repetition
            r"^mailmsg.*qq.com",      # start anchor + dot-star
            r"(GET|POST)\x20.+HTTP",  # grouping + alternation + plus
            r"colou?r",               # optional quantifier
        ]
        dfa = compile_rules_to_dfa(rules)

        self.assertEqual(
            dfa.match_payload(b"HOST: example.org Server"),
            {0},
        )
        # '\r' inside HOST:...Server prevents matching rule 0.
        self.assertEqual(
            dfa.match_payload(b"HOST: example.org\rServer"),
            set(),
        )
        self.assertEqual(
            dfa.match_payload(b"\x00\xFEabc\x02\x99"),
            {1},
        )
        # Rule 2 is anchored with '^', so it matches only at byte offset 0.
        self.assertEqual(
            dfa.match_payload(b"mailmsg_user@qq.com"),
            {2},
        )
        self.assertEqual(
            dfa.match_payload(b"prefix_mailmsg_user@qq.com"),
            set(),
        )
        self.assertEqual(
            dfa.match_payload(b"POST /index HTTP"),
            {3},
        )
        self.assertEqual(
            dfa.match_payload(b"color and colour"),
            {4},
        )


class TestGroupingAlgorithms(unittest.TestCase):
    """Tests for interaction matrix, HI, OSG, and matching equivalence."""

    CASE1_RULES = ["ab.*cd", "ef.*gh", "ij.*kl", "mn.*op"]
    CASE2_RULES = [
        "ab.*cd.*ef",
        "helloword",
        "gh.*ij.*kl",
        "mn.*op",
        r"HOST\x3A[^\r]*Server",
        "FROM.*TO:",
        "^mailmsg.*qq.com",
        r"\xFE.{3}\x02",
    ]

    def test_interaction_matrix_symmetry_and_zero_diagonal(self) -> None:
        single_states, matrix = compute_interaction_matrix(self.CASE1_RULES)
        n = len(self.CASE1_RULES)

        for i in range(n):
            self.assertEqual(matrix[i][i], 0)
            for j in range(n):
                self.assertEqual(matrix[i][j], matrix[j][i])
                if i != j:
                    pair_states = compile_rules_to_dfa(
                        [self.CASE1_RULES[i], self.CASE1_RULES[j]]
                    ).num_states
                    self.assertEqual(
                        matrix[i][j],
                        pair_states - single_states[i] - single_states[j],
                    )
                    self.assertGreater(matrix[i][j], 0)

    def test_heuristic_initialization_determinism(self) -> None:
        single_states, matrix = compute_interaction_matrix(self.CASE2_RULES)
        ep = compute_expansion_power(single_states, matrix)

        run1 = heuristic_initialization(single_states, matrix, k=3)
        run2 = heuristic_initialization(single_states, matrix, k=3)
        self.assertEqual(run1, run2)

        # Verify all 8 rules are partitioned disjointly across the 3 groups.
        flattened = sorted(idx for grp in run1 for idx in grp)
        self.assertEqual(flattened, list(range(len(self.CASE2_RULES))))

        # Top k rules by EP must reside in distinct groups after step 5-7 of Alg. 1.
        top_k = sorted(range(len(ep)), key=lambda i: (-ep[i], i))[:3]
        group_ids = set()
        for r in top_k:
            for g_idx, grp in enumerate(run1):
                if r in grp:
                    group_ids.add(g_idx)
        self.assertEqual(len(group_ids), 3)

    def test_osg_cutsize_non_decreasing_monotonicity(self) -> None:
        single_states, matrix = compute_interaction_matrix(self.CASE2_RULES)

        # Test OSG from multiple random initializations.
        for seed in (1, 7, 42):
            groups, history = one_step_greedy(
                matrix, k=3, seed=seed, return_history=True
            )
            self.assertGreaterEqual(len(history), 1)
            for step in range(len(history) - 1):
                self.assertGreater(
                    history[step + 1],
                    history[step],
                    "Every executed OSG move must strictly increase cutsize",
                )
            self.assertGreaterEqual(history[-1], history[0])
            self.assertEqual(history[-1], compute_cutsize(groups, matrix))

        # Test OSG starting from HI initialization.
        hi_groups = heuristic_initialization(single_states, matrix, k=3)
        groups_hi_osg, history_hi = one_step_greedy(
            matrix, k=3, initial_groups=hi_groups, return_history=True
        )
        for step in range(len(history_hi) - 1):
            self.assertGreater(history_hi[step + 1], history_hi[step])
        self.assertEqual(history_hi[-1], compute_cutsize(groups_hi_osg, matrix))

    def test_grouped_vs_ungrouped_matching_equivalence(self) -> None:
        rules = self.CASE2_RULES
        ungrouped_dfa = compile_rules_to_dfa(rules)
        single_states, matrix = compute_interaction_matrix(rules)

        strategies = {
            "Random": random_grouping(len(rules), k=3, seed=99),
            "HI": heuristic_initialization(single_states, matrix, k=3),
            "OSG(Random)": one_step_greedy(matrix, k=3, seed=42),
            "HI+OSG": one_step_greedy(
                matrix,
                k=3,
                initial_groups=heuristic_initialization(single_states, matrix, k=3),
            ),
        }

        payloads = [
            b"",
            b"clean benign traffic with no signatures",
            b"ab123cd456ef",
            b"prefix helloword suffix",
            b"mailmsg_alert@qq.com and mnXYZop",
            b"not_start mailmsg@qq.com",
            b"HOST: ApacheServer\r\nFROM: alice TO: bob",
            b"\x01\x02\xFE123\x02\xFF",
            b"mailmsg-ab99cd88ef-gh11ij22kl-mn0op-HOST:NginxServer-FROM:aTO:\xFE\x10\x20\x30\x02",
        ]

        compiled_strategies = {
            name: compile_grouped_dfas(rules, groups)
            for name, groups in strategies.items()
        }

        for payload in payloads:
            expected = match_payload(ungrouped_dfa, payload)
            for name, dfas in compiled_strategies.items():
                actual = match_payload(dfas, payload)
                self.assertEqual(
                    actual,
                    expected,
                    f"Mismatch for strategy {name} on payload {payload!r}",
                )


if __name__ == "__main__":
    unittest.main()
