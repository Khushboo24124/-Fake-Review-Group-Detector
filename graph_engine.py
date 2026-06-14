import pandas as pd
import numpy as np
import networkx as nx
from collections import Counter

def compute_entropy(labels):
    """Computes the Shannon entropy of a list of labels."""
    if len(labels) == 0:
        return 0.0
    counts = Counter(labels)
    probs = [count / len(labels) for count in counts.values()]
    return -sum(p * np.log2(p) for p in probs)

def extract_graph_features(users_df, products_df, logins_df, reviews_df):
    """
    Computes network topography and behavioral features:
    1. Neighbor Diversity (Entropy of product categories reviewed by a user)
    2. Degree Centrality (IP node degree, and propagating IP risk to users)
    3. Louvain Community Detection (Community size of user projection graph)
    """
    # Initialize features df
    user_features = pd.DataFrame({"user_id": users_df["user_id"]})
    
    # 1. Compute Neighbor Diversity
    # Merge reviews with products to get categories
    reviews_with_cat = reviews_df.merge(products_df[["product_id", "category"]], on="product_id", how="left")
    
    # Group by user and collect categories
    user_cats = reviews_with_cat.groupby("user_id")["category"].apply(list).to_dict()
    
    # Calculate diversity (entropy) for each user
    diversities = {}
    for uid in users_df["user_id"]:
        cats = user_cats.get(uid, [])
        # Normal user reviews random categories -> high entropy
        # Syndicate reviews targeted products -> low entropy
        diversities[uid] = compute_entropy(cats)
        
    user_features["neighbor_diversity"] = user_features["user_id"].map(diversities)
    
    # 2. Compute Degree Centrality & IP risk
    # Construct a bipartite/heterogeneous network to find IP degree
    # Logins connect U -> I
    B = nx.Graph()
    B.add_nodes_from(users_df["user_id"], bipartite=0)
    B.add_nodes_from(logins_df["ip_id"], bipartite=1)
    B.add_edges_from(logins_df[["user_id", "ip_id"]].values)
    
    # Degree of each IP
    ip_degrees = {node: B.degree(node) for node in logins_df["ip_id"].unique() if node in B}
    
    # Define "new user" as account age <= 60 days
    new_users = set(users_df[users_df["account_age"] <= 60]["user_id"])
    
    # For each IP, count how many new users are connected to it
    ip_new_users_count = {}
    for ip in logins_df["ip_id"].unique():
        if ip in B:
            neighbors = list(B.neighbors(ip))
            new_neighbors = [n for n in neighbors if n in new_users]
            ip_new_users_count[ip] = len(new_neighbors)
        else:
            ip_new_users_count[ip] = 0
            
    # Propagate IP risks back to users:
    # A user's ip_degree_max is the max degree of any IP they logged in from.
    # A user's ip_new_users_max is the max number of new users sharing their IP.
    user_ip_degrees = {}
    user_ip_new_users = {}
    
    # Group logins by user
    user_logins = logins_df.groupby("user_id")["ip_id"].apply(list).to_dict()
    
    for uid in users_df["user_id"]:
        ips = user_logins.get(uid, [])
        if ips:
            user_ip_degrees[uid] = max([ip_degrees.get(ip, 0) for ip in ips])
            user_ip_new_users[uid] = max([ip_new_users_count.get(ip, 0) for ip in ips])
        else:
            user_ip_degrees[uid] = 0
            user_ip_new_users[uid] = 0
            
    user_features["ip_degree_max"] = user_features["user_id"].map(user_ip_degrees)
    user_features["ip_new_users_max"] = user_features["user_id"].map(user_ip_new_users)
    
    # 3. Louvain Community Detection on User Projection Graph
    # Two users are connected if they share an IP
    # We can construct this graph directly from the bipartite graph or by merging logins
    U = nx.Graph()
    U.add_nodes_from(users_df["user_id"])
    
    # Group users by IP
    ip_users = logins_df.groupby("ip_id")["user_id"].apply(list).to_dict()
    for ip, u_list in ip_users.items():
        # Add edges between all users sharing this IP
        for i in range(len(u_list)):
            for j in range(i + 1, len(u_list)):
                U.add_edge(u_list[i], u_list[j])
                
    # Louvain community detection
    try:
        from networkx.algorithms.community import louvain_communities
        communities = louvain_communities(U, seed=42)
    except (ImportError, AttributeError):
        # Fallback to greedy modularity communities if Louvain is not available
        from networkx.algorithms.community import greedy_modularity_communities
        communities = list(greedy_modularity_communities(U))
        
    # Map users to community ID and community size
    user_community_id = {}
    user_community_size = {}
    
    for comm_id, comm in enumerate(communities):
        comm_size = len(comm)
        for uid in comm:
            user_community_id[uid] = comm_id
            user_community_size[uid] = comm_size
            
    user_features["community_id"] = user_features["user_id"].map(user_community_id).fillna(-1).astype(int)
    user_features["community_size"] = user_features["user_id"].map(user_community_size).fillna(1).astype(int)
    
    return user_features

if __name__ == "__main__":
    from data_generator import generate_synthetic_data
    users, products, ips, reviews, logins = generate_synthetic_data()
    features = extract_graph_features(users, products, logins, reviews)
    print("Extracted graph features sample:")
    print(features.head())
