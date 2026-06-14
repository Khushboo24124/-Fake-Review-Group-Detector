import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

class HeteroGNNLayer(nn.Module):
    """
    Custom Heterogeneous GNN Layer for User (U), Product (P), and IP (I) nodes.
    Performs message passing along relations:
    - WROTE_REVIEW (U <-> P)
    - LOGGED_IN_FROM (U <-> I)
    """
    def __init__(self, user_dim, prod_dim, ip_dim, out_dim):
        super().__init__()
        # Message projections
        self.proj_p2u = nn.Linear(prod_dim, out_dim)
        self.proj_i2u = nn.Linear(ip_dim, out_dim)
        self.proj_u2p = nn.Linear(user_dim, out_dim)
        self.proj_u2i = nn.Linear(user_dim, out_dim)
        
        # Self-loops
        self.self_u = nn.Linear(user_dim, out_dim)
        self.self_p = nn.Linear(prod_dim, out_dim)
        self.self_i = nn.Linear(ip_dim, out_dim)
        
        self.act = nn.ReLU()
        
    def forward(self, h_u, h_p, h_i, edge_up_src, edge_up_dst, edge_weights_up, edge_ui_src, edge_ui_dst):
        """
        Args:
            h_u: User features [num_users, user_dim]
            h_p: Product features [num_products, prod_dim]
            h_i: IP features [num_ips, ip_dim]
            edge_up_src: User indices for review edges [num_edges_up]
            edge_up_dst: Product indices for review edges [num_edges_up]
            edge_weights_up: Ratings/weights for review edges [num_edges_up]
            edge_ui_src: User indices for login edges [num_edges_ui]
            edge_ui_dst: IP indices for login edges [num_edges_ui]
        """
        num_users = h_u.size(0)
        num_products = h_p.size(0)
        num_ips = h_i.size(0)
        out_dim = self.self_u.out_features
        
        # 1. Product to User (p2u) message passing
        msg_p = self.proj_p2u(h_p) # [num_products, out_dim]
        # Gather messages along edges
        msg_up_per_edge = msg_p[edge_up_dst] * edge_weights_up.unsqueeze(-1) # [num_edges_up, out_dim]
        # Aggregate messages into users
        agg_p2u = torch.zeros(num_users, out_dim, device=h_u.device)
        agg_p2u.index_add_(0, edge_up_src, msg_up_per_edge)
        
        # 2. IP to User (i2u) message passing
        msg_i = self.proj_i2u(h_i) # [num_ips, out_dim]
        msg_ui_per_edge = msg_i[edge_ui_dst] # [num_edges_ui, out_dim]
        agg_i2u = torch.zeros(num_users, out_dim, device=h_u.device)
        agg_i2u.index_add_(0, edge_ui_src, msg_ui_per_edge)
        
        # 3. User to Product (u2p) message passing
        msg_u_prod = self.proj_u2p(h_u)
        msg_pu_per_edge = msg_u_prod[edge_up_src] * edge_weights_up.unsqueeze(-1)
        agg_u2p = torch.zeros(num_products, out_dim, device=h_p.device)
        agg_u2p.index_add_(0, edge_up_dst, msg_pu_per_edge)
        
        # 4. User to IP (u2i) message passing
        msg_u_ip = self.proj_u2i(h_u)
        msg_iu_per_edge = msg_u_ip[edge_ui_src]
        agg_u2i = torch.zeros(num_ips, out_dim, device=h_i.device)
        agg_u2i.index_add_(0, edge_ui_dst, msg_iu_per_edge)
        
        # Update states (Aggregation + Self-loop)
        h_u_new = self.act(self.self_u(h_u) + agg_p2u + agg_i2u)
        h_p_new = self.act(self.self_p(h_p) + agg_u2p)
        h_i_new = self.act(self.self_i(h_i) + agg_u2i)
        
        return h_u_new, h_p_new, h_i_new


class HeteroGNN(nn.Module):
    """
    Two-layer Heterogeneous Graph Neural Network for User representation learning.
    Outputs low-dimensional embeddings for each User node.
    """
    def __init__(self, user_in_dim, prod_in_dim, ip_in_dim, hidden_dim, emb_dim):
        super().__init__()
        self.conv1 = HeteroGNNLayer(user_in_dim, prod_in_dim, ip_in_dim, hidden_dim)
        self.conv2 = HeteroGNNLayer(hidden_dim, hidden_dim, hidden_dim, emb_dim)
        
        # Classifier head to train GNN on user labels directly
        self.classifier = nn.Linear(emb_dim, 1)
        
    def forward(self, h_u, h_p, h_i, edge_up_src, edge_up_dst, edge_weights_up, edge_ui_src, edge_ui_dst):
        # Layer 1
        h_u, h_p, h_i = self.conv1(h_u, h_p, h_i, edge_up_src, edge_up_dst, edge_weights_up, edge_ui_src, edge_ui_dst)
        h_u = F.dropout(h_u, p=0.1, training=self.training)
        
        # Layer 2 (Get embeddings)
        embeddings_u, _, _ = self.conv2(h_u, h_p, h_i, edge_up_src, edge_up_dst, edge_weights_up, edge_ui_src, edge_ui_dst)
        
        # Output classification score
        logits = self.classifier(embeddings_u).squeeze(-1)
        return embeddings_u, logits


def weighted_binary_cross_entropy(logits, targets, pos_weight):
    """
    Implements the weighted cross-entropy loss function adjusted for high class imbalance:
    L = - sum_i (w * y_i * log(ŷ_i) + (1 - y_i) * log(1 - ŷ_i))
    """
    probs = torch.sigmoid(logits)
    # Clamp to avoid numerical instability
    probs = torch.clamp(probs, min=1e-7, max=1.0 - 1e-7)
    
    loss = - (pos_weight * targets * torch.log(probs) + (1.0 - targets) * torch.log(1.0 - probs))
    return torch.mean(loss)


def train_gnn(model, dataset, epochs=100, lr=0.01, pos_weight=15.0):
    """Trains the HeteroGNN using Adam optimizer and weighted BCE loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    
    device = dataset["h_u"].device
    model.to(device)
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        
        embeddings, logits = model(
            dataset["h_u"], dataset["h_p"], dataset["h_i"],
            dataset["edge_up_src"], dataset["edge_up_dst"], dataset["edge_weights_up"],
            dataset["edge_ui_src"], dataset["edge_ui_dst"]
        )
        
        loss = weighted_binary_cross_entropy(logits, dataset["y_u"], pos_weight)
        loss.backward()
        optimizer.step()
        
        if (epoch + 1) % 20 == 0:
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            targets = dataset["y_u"].cpu().numpy()
            preds = (probs > 0.5).astype(int)
            acc = np.mean(preds == targets)
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f} - Train Acc: {acc:.4f}")
            
    # Return learned embeddings in eval mode
    model.eval()
    with torch.no_grad():
        embeddings, _ = model(
            dataset["h_u"], dataset["h_p"], dataset["h_i"],
            dataset["edge_up_src"], dataset["edge_up_dst"], dataset["edge_weights_up"],
            dataset["edge_ui_src"], dataset["edge_ui_dst"]
        )
    return embeddings.cpu().numpy()


def prepare_tensors(users_df, products_df, ips_df, reviews_df, logins_df, user_nlp_features=None, device="cpu"):
    """
    Converts pandas DataFrames into PyTorch Tensors ready for GNN execution.
    Initializes node representations:
    - User: Tabular features (age, verified ratio, interval) + averaged NLP text embeddings.
    - Product: Baseline rating, price + one-hot category.
    - IP: Static features (constant + shared logins degree centrality).
    """
    # 1. User feature preparation
    user_id_map = {uid: idx for idx, uid in enumerate(users_df["user_id"])}
    product_id_map = {pid: idx for idx, pid in enumerate(products_df["product_id"])}
    ip_id_map = {ip_id: idx for idx, ip_id in enumerate(ips_df["ip_id"])}
    
    # User Tabular features
    u_tabular = users_df[["account_age", "verified_ratio", "avg_review_interval"]].values
    # Normalize tabular features
    u_mean = u_tabular.mean(axis=0)
    u_std = u_tabular.std(axis=0) + 1e-9
    u_tabular = (u_tabular - u_mean) / u_std
    
    # Concatenate average NLP embeddings per user if provided
    if user_nlp_features is not None:
        h_u = np.concatenate([u_tabular, user_nlp_features], axis=1)
    else:
        h_u = u_tabular
        
    # 2. Product feature preparation
    # Category one-hot encoding
    cat_dummies = pd.get_dummies(products_df["category"]).values
    p_tabular = products_df[["baseline_rating", "price"]].values
    p_mean = p_tabular.mean(axis=0)
    p_std = p_tabular.std(axis=0) + 1e-9
    p_tabular = (p_tabular - p_mean) / p_std
    h_p = np.concatenate([p_tabular, cat_dummies], axis=1)
    
    # 3. IP features: count number of logins for each IP to represent centrality
    ip_counts = logins_df["ip_id"].value_counts().to_dict()
    h_i = np.array([[ip_counts.get(ip, 0.0), 1.0] for ip in ips_df["ip_id"]])
    h_i_mean = h_i.mean(axis=0)
    h_i_std = h_i.std(axis=0) + 1e-9
    h_i = (h_i - h_i_mean) / h_i_std
    
    # 4. Edges construction
    # WROTE_REVIEW: User -> Product
    edge_up_src = reviews_df["user_id"].map(user_id_map).values
    edge_up_dst = reviews_df["product_id"].map(product_id_map).values
    edge_weights_up = reviews_df["rating"].values / 5.0  # normalize ratings to [0, 1]
    
    # LOGGED_IN_FROM: User -> IP
    edge_ui_src = logins_df["user_id"].map(user_id_map).values
    edge_ui_dst = logins_df["ip_id"].map(ip_id_map).values
    
    # Target User Labels
    y_u = users_df["is_fraud"].values
    
    dataset = {
        "h_u": torch.tensor(h_u, dtype=torch.float32, device=device),
        "h_p": torch.tensor(h_p, dtype=torch.float32, device=device),
        "h_i": torch.tensor(h_i, dtype=torch.float32, device=device),
        "edge_up_src": torch.tensor(edge_up_src, dtype=torch.long, device=device),
        "edge_up_dst": torch.tensor(edge_up_dst, dtype=torch.long, device=device),
        "edge_weights_up": torch.tensor(edge_weights_up, dtype=torch.float32, device=device),
        "edge_ui_src": torch.tensor(edge_ui_src, dtype=torch.long, device=device),
        "edge_ui_dst": torch.tensor(edge_ui_dst, dtype=torch.long, device=device),
        "y_u": torch.tensor(y_u, dtype=torch.float32, device=device)
    }
    
    return dataset

if __name__ == "__main__":
    from data_generator import generate_synthetic_data
    users, products, ips, reviews, logins = generate_synthetic_data()
    dataset = prepare_tensors(users, products, ips, reviews, logins)
    
    user_in_dim = dataset["h_u"].shape[1]
    prod_in_dim = dataset["h_p"].shape[1]
    ip_in_dim = dataset["h_i"].shape[1]
    
    model = HeteroGNN(user_in_dim, prod_in_dim, ip_in_dim, hidden_dim=16, emb_dim=8)
    embs = train_gnn(model, dataset, epochs=30)
    print("Embedding output shape:", embs.shape)
