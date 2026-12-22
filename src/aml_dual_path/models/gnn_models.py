"""PyTorch Geometric models: M2 (Vanilla GIN) and M3 (Directed-Multigraph GNN)."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GINEConv


def _make_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.1) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, out_dim),
    )


class VanillaGIN(nn.Module):
    """M2: Standard directed edge-aware GIN without multigraph adaptations.

    No reverse message passing, no bidirectional port numbering, and no Ego-IDs.
    """

    def __init__(
        self,
        edge_in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_init = nn.Linear(1, hidden_dim)
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                GINEConv(
                    _make_mlp(hidden_dim, hidden_dim, hidden_dim, dropout), edge_dim=hidden_dim
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        device = batch["edge_attr"].device
        num_nodes = int(batch["num_nodes"])
        # Constant node features (no Ego-IDs)
        h = self.node_init(torch.ones((num_nodes, 1), dtype=torch.float32, device=device))
        e_emb = self.edge_enc(batch["edge_attr"])
        edge_index = batch["edge_index"]

        for conv, norm in zip(self.convs, self.norms, strict=False):
            h_new = conv(h, edge_index, e_emb)
            h = norm(h + self.dropout(torch.relu(h_new)))

        h_src = h[batch["target_src"]]
        h_dst = h[batch["target_dst"]]
        t_emb = self.edge_enc(batch["target_edge_attr"])
        logits = self.edge_head(torch.cat([h_src, h_dst, t_emb], dim=-1)).squeeze(-1)
        return logits


class PortEncoder(nn.Module):
    """Encode bidirectional multigraph port IDs (exact low-degree embeddings + log scaling)."""

    def __init__(self, max_port_bucket: int = 64, emb_dim: int = 8) -> None:
        super().__init__()
        self.max_port_bucket = max_port_bucket
        self.out_emb = nn.Embedding(max_port_bucket, emb_dim)
        self.in_emb = nn.Embedding(max_port_bucket, emb_dim)
        self.out_dim = emb_dim * 2 + 4

    def forward(self, out_ports: torch.Tensor, in_ports: torch.Tensor) -> torch.Tensor:
        op_clamped = out_ports.clamp(0, self.max_port_bucket - 1).long()
        ip_clamped = in_ports.clamp(0, self.max_port_bucket - 1).long()
        op_f = out_ports.float().unsqueeze(-1)
        ip_f = in_ports.float().unsqueeze(-1)
        cont = torch.cat(
            [
                torch.log1p(op_f),
                torch.log1p(ip_f),
                1.0 / (1.0 + op_f),
                1.0 / (1.0 + ip_f),
            ],
            dim=-1,
        )
        return torch.cat([self.out_emb(op_clamped), self.in_emb(ip_clamped), cont], dim=-1)


class DirectedMultiGNN(nn.Module):
    """M3: Provably expressive Directed-Multigraph GNN (Egressy et al., AAAI 2024).

    Implements all three adaptations:
      1. Reverse Message Passing (distinct forward and reverse GINEConv weights per layer)
      2. Bidirectional Directed Multigraph Port Numbering (attached to both incident ends)
      3. Ego-IDs (distinguishing seed endpoints from sampled neighborhood nodes)
    """

    def __init__(
        self,
        edge_in_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # Node input: [constant 1.0, ego_id]
        self.node_init = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.port_enc = PortEncoder(max_port_bucket=64, emb_dim=8)
        self.edge_enc = nn.Sequential(
            nn.Linear(edge_in_dim + self.port_enc.out_dim + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )

        self.fwd_convs = nn.ModuleList()
        self.rev_convs = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.fwd_convs.append(
                GINEConv(
                    _make_mlp(hidden_dim, hidden_dim, hidden_dim, dropout), edge_dim=hidden_dim
                )
            )
            self.rev_convs.append(
                GINEConv(
                    _make_mlp(hidden_dim, hidden_dim, hidden_dim, dropout), edge_dim=hidden_dim
                )
            )
            self.fusions.append(nn.Linear(hidden_dim * 3, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _encode_edges(
        self,
        edge_attr: torch.Tensor,
        out_ports: torch.Tensor,
        in_ports: torch.Tensor,
        rel_ts: torch.Tensor,
    ) -> torch.Tensor:
        p = self.port_enc(out_ports, in_ports)
        return self.edge_enc(torch.cat([edge_attr, p, rel_ts.unsqueeze(-1)], dim=-1))

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        ego = batch["ego_ids"].unsqueeze(-1)
        ones = torch.ones_like(ego)
        h = self.node_init(torch.cat([ones, ego], dim=-1))

        e_emb = self._encode_edges(
            batch["edge_attr"], batch["out_ports"], batch["in_ports"], batch["rel_ts"]
        )
        edge_index = batch["edge_index"]
        rev_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)

        for fwd_conv, rev_conv, fusion, norm in zip(
            self.fwd_convs, self.rev_convs, self.fusions, self.norms, strict=False
        ):
            h_fwd = fwd_conv(h, edge_index, e_emb)
            h_rev = rev_conv(h, rev_edge_index, e_emb)
            fused = fusion(torch.cat([h, h_fwd, h_rev], dim=-1))
            h = norm(h + self.dropout(torch.relu(fused)))

        h_src = h[batch["target_src"]]
        h_dst = h[batch["target_dst"]]
        t_emb = self._encode_edges(
            batch["target_edge_attr"],
            batch["target_out_ports"],
            batch["target_in_ports"],
            batch["target_rel_ts"],
        )
        logits = self.edge_head(torch.cat([h_src, h_dst, t_emb], dim=-1)).squeeze(-1)
        return logits
