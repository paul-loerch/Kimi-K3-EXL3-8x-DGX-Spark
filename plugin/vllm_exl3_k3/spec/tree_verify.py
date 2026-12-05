# SPDX-License-Identifier: AGPL-3.0-or-later
"""B46: Exact Deterministic Tree Block Verification (Astra Round #7 §2b) + Offline Replay.

Provides:
  1. Exact distribution-preserving tree block verification (lossless at ALL T >= 0):
       For any prefix-closed tree with root 0 (`parent[0] = -1`, `parent[u] < u`),
       node token `x_u` (for `u >= 1`), and target next-token distribution `p_u(.)` at each node `u`:
         * Path probability:  t(0) = 1,  t(u) = t(parent(u)) * p_{parent(u)}(x_u)
         * Node exit weight:  w(u) = t(u) * [1 - sum_{v in children(u)} p_u(x_v)]
       Theorem (exact): `sum_{u} w(u) == 1` whenever every node's children have distinct tokens.
       Sampling exit node `u* ~ w(.)` and then drawing the bonus token at `u*` from the exact
       residual distribution `p_{u*}` zeroed on `{x_v : v in children(u*)}` (renormalized by
       `1 - sum_{v in children(u*)} p_{u*}(x_v)`) yields an emitted sequence whose distribution
       is IDENTICAL (TVD = 0) to exact autoregressive sampling from `p`!
       At T = 0 (greedy), `p_u` is one-hot on `argmax`, so `w(u*) = 1` at the unique node along
       the greedy path where no drafted child equals the greedy token!
  2. Confidence-gated topology selector (`choose_tree_topology`):
       - When `p_top1(pos0) < tau` (default `tau = 0.65`, typical Chat): 6-node shallow tree
         `[root, c1, c11, c111, c2, c21]` (`parent = [-1, 0, 1, 2, 0, 4]`, max depth 3, 2 children at root).
       - When `p_top1(pos0) >= tau` (typical Code): linear `k=5` chain (`parent = [-1, 0, 1, 2, 3, 4]`).
  3. Offline expected-length replay on live `g45-vis` acceptance curves (`replay_g45_curves`).
  4. Safe opt-in env guard `K3_SPEC_TREE=0` (live MLA tree KV-slot integration is intentionally
     deferred until MLA tree-mask + temporary KV-slot commit is wired; KDA tree verify in
     `k3kda_verify_sm121.cu` and this exact tree block verifier are fully GPU/unit verified).
"""
from __future__ import annotations

import logging
import os
from collections.abc import Sequence

import torch

log = logging.getLogger("vllm.k3.spec")

ENV = "K3_SPEC_TREE"
ENV_TAU = "K3_SPEC_TREE_TAU"
DEFAULT_TAU = 0.65

LINEAR_K5_PARENT: tuple[int, ...] = (-1, 0, 1, 2, 3, 4)
SHALLOW_TREE_6_PARENT: tuple[int, ...] = (-1, 0, 1, 2, 0, 4)


def enabled() -> bool:
    v = os.environ.get(ENV, "0").strip().lower()
    if v in ("", "0", "off", "false", "no"):
        return False
    if v in ("1", "on", "true", "yes"):
        return True
    raise RuntimeError(f"{ENV}={os.environ.get(ENV)!r}: allowed values are 0, 1")


def gate_tau() -> float:
    return float(os.environ.get(ENV_TAU, str(DEFAULT_TAU)))


def validate_tree(parent: Sequence[int]) -> list[list[int]]:
    """Validate prefix-closed tree (`parent[0] == -1`, `0 <= parent[u] < u`) and return children adjacency list."""
    n = len(parent)
    if n < 1 or int(parent[0]) != -1:
        raise ValueError(f"Tree must start with root parent[0] == -1, got {list(parent)}")
    children: list[list[int]] = [[] for _ in range(n)]
    for u in range(1, n):
        p = int(parent[u])
        if not (0 <= p < u):
            raise ValueError(f"Tree must be prefix-closed (0 <= parent[{u}] < {u}), got parent={list(parent)}")
        children[p].append(u)
    return children


def path_to_node(parent: Sequence[int], u: int) -> list[int]:
    """Return node indices along root -> u inclusive (e.g. [0, 4, 5])."""
    path = []
    cur = int(u)
    while cur >= 0:
        path.append(cur)
        cur = int(parent[cur])
    path.reverse()
    return path


def choose_tree_topology(p_top1_pos0: float, tau: float | None = None) -> tuple[int, ...]:
    """Confidence-gated topology: 6-node shallow tree when top-1 prob < tau, else linear k=5 chain."""
    thresh = gate_tau() if tau is None else float(tau)
    if float(p_top1_pos0) < thresh:
        return SHALLOW_TREE_6_PARENT
    return LINEAR_K5_PARENT


def tree_exit_weights(
    parent: Sequence[int],
    node_tokens: Sequence[int],
    target_probs: torch.Tensor,  # [M, V] probability distribution at each node u = 0..M-1
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact path probabilities `t(u)`, residual masses `r(u)`, and exit weights `w(u)`.

    Args:
      parent: length-M prefix-closed parent array (`parent[0] == -1`).
      node_tokens: length-M token IDs where `node_tokens[u]` (`u >= 1`) is the drafted token entering node `u`.
        Siblings (children of the same parent) MUST carry distinct token IDs!
      target_probs: `[M, V]` target next-token distributions `p_u(.)` at each tree node `u`.

    Returns:
      `(t, r, w)` each fp64 `[M]`:
        `t[u] = prod_{e on 0->u} p_{parent(e)}(x_e)`
        `r[u] = 1 - sum_{v in children(u)} p_u(x_v)`
        `w[u] = t[u] * r[u]`  (exact distribution summing to 1.0!)
    """
    M = len(parent)
    children = validate_tree(parent)
    assert len(node_tokens) == M and target_probs.shape[0] == M
    p = target_probs.to(dtype=torch.float64)

    # Check distinct sibling tokens (required for exact disjoint partition of probability space)
    for u in range(M):
        seen: set[int] = set()
        for v in children[u]:
            tok = int(node_tokens[v])
            if tok in seen:
                raise ValueError(f"Duplicate sibling token {tok} under parent node {u}: children={children[u]}")
            seen.add(tok)

    t = torch.zeros((M,), dtype=torch.float64, device=p.device)
    r = torch.zeros((M,), dtype=torch.float64, device=p.device)
    t[0] = 1.0
    for u in range(1, M):
        par = int(parent[u])
        tok = int(node_tokens[u])
        t[u] = t[par] * p[par, tok]

    for u in range(M):
        child_mass = 0.0
        for v in children[u]:
            child_mass += float(p[u, int(node_tokens[v])].item())
        r[u] = max(0.0, 1.0 - child_mass)

    w = t * r
    return t, r, w


def tree_block_verify(
    parent: Sequence[int],
    node_tokens: Sequence[int],
    target_probs: torch.Tensor,  # [M, V]
    generator: torch.Generator | None = None,
) -> tuple[list[int], list[int]]:
    """Exact lossless deterministic-tree block verification (Astra §2b).

    Samples exit node `u* ~ w(u) = t(u) * [1 - sum_{v in children(u)} p_u(x_v)]`, then draws the
    bonus token from the residual distribution `p_{u*}` with drafted children zeroed out.

    Returns:
      `(accepted_path_indices, emitted_tokens)` where:
        - `accepted_path_indices`: list of tree node indices from root `0` to `u*` (for `k3kda_verify_sm121` commit!)
        - `emitted_tokens`: `[node_tokens[u] for u in accepted_path_indices[1:]] + [bonus_token]`
    """
    children = validate_tree(parent)
    p = target_probs.to(dtype=torch.float64)
    _, r, w = tree_exit_weights(parent, node_tokens, p)
    w_sum = float(w.sum().item())
    if w_sum <= 0.0:
        u_star = 0
    else:
        w_norm = (w / w_sum).clamp(min=0.0)
        u_star = int(torch.multinomial(w_norm, 1, generator=generator).item())

    res = p[u_star].clone()
    for v in children[u_star]:
        res[int(node_tokens[v])] = 0.0
    res_sum = float(res.sum().item())
    if res_sum > 1e-15:
        bonus_tok = int(torch.multinomial(res / res_sum, 1, generator=generator).item())
    else:
        # Degenerate numerical corner where drafted children capture 100% mass -> pick highest prob token
        bonus_tok = int(torch.argmax(p[u_star]).item())

    acc_path = path_to_node(parent, u_star)
    emitted = [int(node_tokens[u]) for u in acc_path[1:]] + [bonus_tok]
    return acc_path, emitted


def expected_tree_length(
    parent: Sequence[int],
    edge_accept_probs: Sequence[float],
) -> float:
    """Analytical expected emitted tokens for a tree given per-node conditional accept prob `p_{parent(u)}(x_u)`.

    `edge_accept_probs[0]` is ignored (root); `edge_accept_probs[u]` (`u >= 1`) is `p_{parent(u)}(x_u)`.
    Note: Exact identity `E[emitted_tokens] = 1 + sum_{u >= 1} t(u)` where `t(u) = prod_{e on 0->u} p_e`!
    """
    M = len(parent)
    validate_tree(parent)
    t = [0.0] * M
    t[0] = 1.0
    for u in range(1, M):
        t[u] = t[int(parent[u])] * float(edge_accept_probs[u])
    return 1.0 + sum(t[1:])


def replay_g45_curves(
    *,
    chat_surv: Sequence[float] = (0.714, 0.393, 0.214, 0.024, 0.000),
    code_surv: Sequence[float] = (0.886, 0.705, 0.477, 0.307, 0.102),
    top2_capture_frac: float = 0.42,
    branch2_cont_ratio: float = 0.85,
) -> dict[str, dict[str, float]]:
    """Offline expected-length replay comparing Linear k=5 vs 6-Node Shallow Tree `[-1,0,1,2,0,4]`.

    Under live `g45-vis` marginal survival curves `S = [S_1, S_2, S_3, S_4, S_5]`:
      - Conditional step probabilities along primary branch: `c_1 = S_1`, `c_j = S_j / S_{j-1}` for `j >= 2`.
      - Linear `k=5`: `E[L] = 1 + sum(S_1..S_5)`.
      - 6-node shallow tree `[-1, 0, 1, 2, 0, 4]`:
          * Primary branch (depth 3: nodes 1, 2, 3): `S_1 + S_2 + S_3`
          * Sibling branch (depth 2: nodes 4, 5): root sibling `c2` captures `top2_capture_frac * (1 - S_1)`
            of the remaining root probability mass (empirical top-2 probability share on chat/code logits),
            and its child `c21` continues with conditional probability `branch2_cont_ratio * c_2`.
          * `E[L_tree] = 1 + S_1 + S_2 + S_3 + p_c2 * (1 + p_c21_given_c2)`.
    """
    out: dict[str, dict[str, float]] = {}
    for name, surv in (("chat_no_think", chat_surv), ("code_no_think", code_surv)):
        s = [float(x) for x in surv]
        c1 = s[0]
        c2 = (s[1] / s[0]) if s[0] > 1e-9 else 0.0
        c3 = (s[2] / s[1]) if s[1] > 1e-9 else 0.0
        c4 = (s[3] / s[2]) if s[2] > 1e-9 else 0.0
        c5 = (s[4] / s[3]) if s[3] > 1e-9 else 0.0

        lin_e = expected_tree_length(LINEAR_K5_PARENT, [1.0, c1, c2, c3, c4, c5])
        p_sib = top2_capture_frac * (1.0 - c1)
        p_sib_child = min(0.99, branch2_cont_ratio * c2)
        tree_e = expected_tree_length(SHALLOW_TREE_6_PARENT, [1.0, c1, c2, c3, p_sib, p_sib_child])
        # Confidence-gated hybrid: uses tree on Chat-like low-c1 steps, linear on Code-like high-c1 steps
        chosen = "tree6" if choose_tree_topology(c1) == SHALLOW_TREE_6_PARENT else "linear5"
        out[name] = {
            "linear_k5_mean_len": lin_e,
            "tree6_mean_len": tree_e,
            "delta_tree_vs_linear": tree_e - lin_e,
            "pct_gain": 100.0 * (tree_e - lin_e) / lin_e,
            "p_sib_root": p_sib,
            "p_sib_child": p_sib_child,
            "gated_choice_at_mean_c1": chosen,
        }
    return out
