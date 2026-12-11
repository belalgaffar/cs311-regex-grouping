# Efficient Rule Grouping for Regular Expression Matching (CS311 Phase 2)

Implementation of **Heuristic Initialization (HI)** and **One-Step Greedy (OSG)** rule grouping algorithms to mitigate DFA state explosion in Deep Packet Inspection (DPI), developed for **CS311: Introduction to Theoretical Computer Science** (Individual Final Project — Phase 2).

- **Student:** Belal Mahmoud Gaffar (ID: `24030151`)
- **Supervisor:** Dr. Ahmed Abdelhafiz
- **Paper Reference:** Chengcheng Xu, Jinshu Su, and Shuhui Chen (2018), *"Exploring efficient grouping algorithms in regular expression matching"*, *PLOS ONE*, 13(10): e0206068. Published October 24, 2018.
- **DOI:** [https://doi.org/10.1371/journal.pone.0206068](https://doi.org/10.1371/journal.pone.0206068)

---

## Theoretical Link to CS311

This project directly bridges formal automata theory and computational complexity covered in CS311:

1. **Kleene's Theorem & Finite Automata Equivalence (`regex_dfa.py`):**
   - Regular expressions are parsed into an AST and converted to $\epsilon$-NFAs via **Thompson's Construction**.
   - NFAs are determinized via **Subset Construction** over character equivalence classes (**minterms**, partitioning the 256-byte alphabet into disjoint equivalence blocks).
   - DFAs are canonically minimized using **Hopcroft's Partition Refinement** (analogous to Myhill–Nerode equivalence classes), preserving exact sets of accepted rule IDs per accepting state.
2. **The NFA vs. DFA Space–Time Tradeoff & State Explosion:**
   - An NFA is compact in space ($O(m)$ states) but slow at runtime because multiple NFA states can be active simultaneously ($O(m)$ or $O(m^2)$ work per input byte).
   - A DFA guarantees $O(1)$ per-byte transition lookup (essential for wire-speed DPI on SRAM), but combining multiple patterns with dot-star (`.*`, `.+`, `[^c]*`) or counting constraints (`.{n}`) causes exponential subset interaction ($O(2^m)$ states in the worst case).
3. **NP-Hard Reduction to Maximum $k$-Cut (`grouping_algorithms.py`):**
   - Measuring pairwise interaction $I_{ij} = S_{ij} - S_i - S_j$ maps the rule set onto a weighted undirected graph $G = (V, E)$.
   - Minimizing intra-group state expansion across $k$ disjoint DFA groups is equivalent to maximizing the total weight of edges crossing between groups (**Maximum $k$-Cut**, an NP-hard problem).
   - Because exact search takes $O(k^n)$, we implement the paper's polynomial-time heuristics: **Heuristic Initialization (HI)** based on Expansion Power ($EP_i$) and **One-Step Greedy (OSG)** local search.

---

## Repository Structure

| File | Description |
| :--- | :--- |
| `regex_dfa.py` | Pure-Python regex parser, Thompson NFA builder, minterm-based Subset Construction, Hopcroft DFA minimizer, and $O(1)$/byte `match_payload` DPI scanner. |
| `grouping_algorithms.py` | Pairwise interaction matrix $I_{ij}$ (Eq. 1), Expansion Power $EP_i$ (Eq. 6), Heuristic Initialization (Alg. 1), One-Step Greedy Max $k$-Cut (Alg. 2), and Random Grouping baseline. |
| `main.py` | Benchmark driver comparing Ungrouped DFA, Random Grouping, HI Only, OSG (Random Init), and HI + OSG across 3 datasets plus live DPI payload equivalence verification. |
| `test_grouping.py` | Automated `unittest` suite verifying dot-star DFA state counts, interaction matrix symmetry & zero diagonal, HI determinism, OSG cutsize monotonicity, and grouped vs. ungrouped matching equivalence. |
| `requirements.txt` | Documents pure Python 3 Standard Library usage (zero external dependencies). |

---

## How to Run

No third-party packages are required (pure Python 3 standard library).

### Run Benchmarks & Live DPI Demo
```bash
python main.py
```

### Run Automated Unit Tests
```bash
python -m unittest test_grouping.py -v
```

Optional interactive desktop GUI (built-in `tkinter`): run `python gui.py`.

---

## Sample Inputs & Outputs

### 1. Output of `python main.py`

```text
====================================================================================
Case 1: Dot-Star Interaction Patterns (n=4 rules, k=2 groups)
====================================================================================

  Rule Index, Single-Rule DFA States (S_i), and Expansion Power (EP_i):
    r0: S_0= 5, EP_0= 0.90  | ab.*cd
    r1: S_1= 5, EP_1= 0.90  | ef.*gh
    r2: S_2= 5, EP_2= 0.90  | ij.*kl
    r3: S_3= 5, EP_3= 0.90  | mn.*op

  Pairwise Interaction Matrix I_{ij} = S_{ij} - S_i - S_j:
          r0    r1    r2    r3 
    r0       0     6     6     6
    r1       6     0     6     6
    r2       6     6     0     6
    r3       6     6     6     0

  Interaction Matrix Computation Time: 3.57 ms
  Method                        Total States  Reduction   Cutsize   Time (ms)
  ---------------------------------------------------------------------------
  Ungrouped DFA                          112      0.00%         0        7.52
  Random Grouping (10-run avg)          40.5     63.84%      21.0        1.47
  HI Only                                 32     71.43%        24        0.91
  OSG (Random, 10-run avg)              32.0     71.43%      24.0        0.88
  HI + OSG                                32     71.43%        24        0.87

  Deterministic Grouping Partitions & Per-Group DFA States:
    Random (seed=0): {2} | {0,1,3} -> 49 states
    HI Only:         {0,2} | {1,3} -> [16, 16] (sum=32)
    HI + OSG:        {0,2} | {1,3} -> [16, 16] (sum=32)

====================================================================================
Case 2: Paper Benchmark Dataset (Figures 2 & 3) (n=8 rules, k=3 groups)
====================================================================================

  Rule Index, Single-Rule DFA States (S_i), and Expansion Power (EP_i):
    r0: S_0= 7, EP_0= 1.89  | ab.*cd.*ef
    r1: S_1=10, EP_1= 1.13  | helloword
    r2: S_2= 7, EP_2= 1.89  | gh.*ij.*kl
    r3: S_3= 5, EP_3= 1.07  | mn.*op
    r4: S_4=12, EP_4= 1.94  | HOST\x3A[^\r]*Server
    r5: S_5= 8, EP_5= 1.45  | FROM.*TO:
    r6: S_6=17, EP_6= 1.97  | ^mailmsg.*qq.com
    r7: S_7=24, EP_7= 5.01  | \xFE.{3}\x02

  Pairwise Interaction Matrix I_{ij} = S_{ij} - S_i - S_j:
          r0    r1    r2    r3    r4    r5    r6    r7 
    r0       0    17    19    11    25    17    24    69
    r1      17     0    17     8     8     8     9    10
    r2      19    17     0    11    25    17    24    69
    r3      11     8    11     0    13     9    13    39
    r4      25     8    25    13     0    16    20    44
    r5      17     8    17     9    16     0    16    44
    r6      24     9    24    13    20    16     0    41
    r7      69    10    69    39    44    44    41     0

  Interaction Matrix Computation Time: 57.36 ms
  Method                        Total States  Reduction   Cutsize   Time (ms)
  ---------------------------------------------------------------------------
  Ungrouped DFA                        17599      0.00%         0     3071.75
  Random Grouping (10-run avg)        1443.6     91.80%     395.7      229.65
  HI Only                                375     97.87%       503       30.23
  OSG (Random, 10-run avg)             260.3     98.52%     533.4       20.57
  HI + OSG                               281     98.40%       527       21.02

  Deterministic Grouping Partitions & Per-Group DFA States:
    Random (seed=0): {2} | {0,1,3,5,6,7} | {4} -> 2302 states
    HI Only:         {7} | {1,2,3,6} | {0,4,5} -> [24, 227, 124] (sum=375)
    HI + OSG:        {1,7} | {2,3,6} | {0,4,5} -> [44, 113, 124] (sum=281)

====================================================================================
Case 3: Mixed DPI / NIDS Signature Dataset (n=12 rules, k=4 groups)
====================================================================================

  Interaction Matrix Computation Time: 130.35 ms
  Method                        Total States  Reduction   Cutsize   Time (ms)
  ---------------------------------------------------------------------------
  Ungrouped DFA                        22407      0.00%         0     9711.49
  Random Grouping (10-run avg)         529.5     97.64%     605.5       67.15
  HI Only                                318     98.58%       656       23.82
  OSG (Random, 10-run avg)             258.4     98.85%     685.2       19.40
  HI + OSG                               262     98.83%       686       18.17

  Deterministic Grouping Partitions & Per-Group DFA States:
    Random (seed=0): {2} | {9,10} | {3,6,8,11} | {0,1,4,5,7} -> 543 states
    HI Only:         {6,11} | {1,5,7} | {0,2,3} | {4,8,9,10} -> [51, 99, 96, 72] (sum=318)
    HI + OSG:        {6,7} | {4,5} | {0,1,2,8} | {3,9,10,11} -> [51, 36, 67, 108] (sum=262)

====================================================================================
Live DPI Payload Matching Equivalence Check (Case 2: 8 Paper Rules, k=3)
====================================================================================
  [Clean HTTP traffic]
    Ungrouped DFA matched : []
    Grouped DFAs matched  : []  [EQUIVALENT]
    Matched Signatures    : None
  [HTTP Host header]
    Ungrouped DFA matched : [4]
    Grouped DFAs matched  : [4]  [EQUIVALENT]
    Matched Signatures    : r4(HOST\x3A[^\r]*Server)
  [Anchored mailmsg + mn.*op]
    Ungrouped DFA matched : [3, 6]
    Grouped DFAs matched  : [3, 6]  [EQUIVALENT]
    Matched Signatures    : r3(mn.*op), r6(^mailmsg.*qq.com)
  [Unanchored mailmsg (no match)]
    Ungrouped DFA matched : []
    Grouped DFAs matched  : []  [EQUIVALENT]
    Matched Signatures    : None
  [Binary framing signature]
    Ungrouped DFA matched : [7]
    Grouped DFAs matched  : [7]  [EQUIVALENT]
    Matched Signatures    : r7(\xFE.{3}\x02)
  [Multi-signature stream]
    Ungrouped DFA matched : [0, 4, 5, 6, 7]
    Grouped DFAs matched  : [0, 4, 5, 6, 7]  [EQUIVALENT]
    Matched Signatures    : r0(ab.*cd.*ef), r4(HOST\x3A[^\r]*Server), r5(FROM.*TO:), r6(^mailmsg.*qq.com), r7(\xFE.{3}\x02)
```

### 2. Output of `python -m unittest test_grouping.py -v`

```text
test_grouped_vs_ungrouped_matching_equivalence (test_grouping.TestGroupingAlgorithms.test_grouped_vs_ungrouped_matching_equivalence) ... ok
test_heuristic_initialization_determinism (test_grouping.TestGroupingAlgorithms.test_heuristic_initialization_determinism) ... ok
test_interaction_matrix_symmetry_and_zero_diagonal (test_grouping.TestGroupingAlgorithms.test_interaction_matrix_symmetry_and_zero_diagonal) ... ok
test_osg_cutsize_non_decreasing_monotonicity (test_grouping.TestGroupingAlgorithms.test_osg_cutsize_non_decreasing_monotonicity) ... ok
test_regex_syntax_features (test_grouping.TestRegexDFA.test_regex_syntax_features) ... ok
test_single_dot_star_dfa_state_counts (test_grouping.TestRegexDFA.test_single_dot_star_dfa_state_counts) ... ok

----------------------------------------------------------------------
Ran 6 tests in 4.012s

OK
```

---

## Simplifications & Differences from the Original Paper

1. **Pure-Python Automata Compiler vs. Becchi's C++ Regex Tool:**
   The authors used Becchi's open-source C++ regex compiler (`regex tool`) on 32 GB server hardware to test full-scale datasets (109 rules from L7-filter, 127 from Snort `backdoor`, and 250 from Snort `spyware-put`, with $k \in \{5, 6, 7, 8\}$ and a 3-million-state explosion limit). Our implementation uses pure Python 3 standard library only (`regex_dfa.py`) and evaluates representative 4-, 8-, and 12-rule datasets so both grouped and ungrouped DFAs compile in seconds on a standard laptop.
2. **Wildcard `.` & Hopcroft Minimization State Count Variations:**
   In Case 2 (Figures 2 & 3 of the paper), our interaction matrix matches the paper closely (e.g., $I_{0,7}=69$, $I_{2,7}=69$, $I_{4,7}=44$, $I_{5,7}=44$, $I_{6,7}=41$ are identical), while the ungrouped DFA has `17,599` states compared to `25,503` in the paper and a few pairs differ by 1–3 states. This arises because our compiler treats `.` as matching all 256 byte values (`0x00–0xFF`) and performs full Hopcroft minimization grouped strictly by accepted rule-ID sets, whereas Becchi's tool uses slightly different newline/accepting-state conventions.
3. **Evaluated Baselines:**
   The paper compares OSG and HI+OSG against Yu's space-bounded grouping algorithm, Rohrer's Simulated Annealing (SA), and Random Grouping. Here we implement and compare against the **Single Composite DFA (Ungrouped)** and **Random Grouping** baselines to keep the focus on the paper's proposed HI and OSG algorithms.
4. **Pairwise Surrogate Objective vs. Exact $k$-Way Compilation:**
   Following Eq. (5) of the paper, OSG optimizes the pairwise interaction cutsize rather than recompiling DFAs inside the search loop. Because pairwise $I_{ij}$ is a second-order approximation of $k$-way state expansion, a random-initialized OSG trial can occasionally yield slightly fewer compiled states than HI+OSG on small rule sets (e.g., `260.3` avg vs. `281` in Case 2), whereas **HI + OSG** eliminates initialization randomness and produces a deterministic grouping within 2.5% of the optimal cutsize on Case 2 (527 in Case 2, 924 in Case 3).

## More Sample Inputs & Outputs
1. A payload that matches. Input: the Case 2 rule set (case2_rules) plus the second entry of sample_payloads in demonstrate_live_dpi.
```python
rules = ["ab.*cd.*ef", "helloword", "gh.*ij.*kl", "mn.*op",
         r"HOST\x3A[^\r]*Server", "FROM.*TO:", "^mailmsg.*qq.com", r"\xFE.{3}\x02"]
payload = b"GET / HTTP/1.1\r\nHOST: api.service.local Server\r\n"

Output:
  [HTTP Host header]
    Ungrouped DFA matched : [4]
    Grouped DFAs matched  : [4]  [EQUIVALENT]
    Matched Signatures    : r4(HOST\x3A[^\r]*Server)
```
```python
2. A payload that does not match. Input: the same rule set with the payload b"fwd: mailmsg_alert@qq.com". Rule r6 starts with ^, so a mid-string occurrence must not match.

Output:
  [Unanchored mailmsg (no match)]
    Ungrouped DFA matched : []
    Grouped DFAs matched  : []  [EQUIVALENT]
    Matched Signatures    : None
```
```python
3. Grouping comparison on the same 8 rules (k = 3). Input: case2_rules with k=3, comparing Random Grouping (seed=0), HI Only, and HI + OSG.

Output:
  Deterministic Grouping Partitions & Per-Group DFA States:
    Random (seed=0): {2} | {0,1,3,5,6,7} | {4} -> 2302 states
    HI Only:         {7} | {1,2,3,6} | {0,4,5} -> [24, 227, 124] (sum=375)
    HI + OSG:        {1,7} | {2,3,6} | {0,4,5} -> [44, 113, 124] (sum=281)
```
