import unittest
import numpy as np
import pandas as pd
import torch

from data_generator import generate_synthetic_data
from graph_engine import extract_graph_features
from nlp_engine import NLPEngine
from gnn_model import prepare_tensors, HeteroGNN, train_gnn
from classifier_engine import train_classifier
from pipeline import run_end_to_end_pipeline

class TestFakeReviewDetector(unittest.TestCase):
    
    def setUp(self):
        # Setup small dataset for quick tests
        self.users, self.products, self.ips, self.reviews, self.logins = generate_synthetic_data(
            num_users=100, num_products=20, num_ips=30, fraud_ratio=0.1, seed=42
        )
        
    def test_data_generator(self):
        self.assertGreater(len(self.users), 0)
        self.assertIn("user_id", self.users.columns)
        self.assertIn("is_fraud", self.users.columns)
        self.assertIn("rating", self.reviews.columns)
        self.assertIn("review_text", self.reviews.columns)
        self.assertGreater(self.users["is_fraud"].sum(), 0, "Should generate some fraud users.")
        
    def test_graph_engine(self):
        features = extract_graph_features(self.users, self.products, self.logins, self.reviews)
        self.assertEqual(len(features), len(self.users))
        self.assertIn("neighbor_diversity", features.columns)
        self.assertIn("ip_degree_max", features.columns)
        self.assertIn("community_size", features.columns)
        # Neighbor diversity should be positive or zero
        self.assertTrue((features["neighbor_diversity"] >= 0).all())
        
    def test_nlp_engine_contradiction(self):
        nlp = NLPEngine(use_fallback=True)
        # Mismatched rating (5 stars) but negative sentiment
        df_contra, _ = nlp.extract_features(pd.DataFrame({
            "user_id": ["U1"],
            "product_id": ["P1"],
            "rating": [5],
            "review_text": ["Terrible garbage product, broke immediately!"]
        }))
        # Mismatched review should have high contradiction score
        contra_score = df_contra["contradiction_score"].values[0]
        self.assertGreater(contra_score, 0.5, "Mismatched rating/sentiment should trigger contradiction.")
        
        # Consistent positive rating and text
        df_match, _ = nlp.extract_features(pd.DataFrame({
            "user_id": ["U2"],
            "product_id": ["P2"],
            "rating": [5],
            "review_text": ["This is amazing and great value! Love it!"]
        }))
        match_score = df_match["contradiction_score"].values[0]
        self.assertLess(match_score, 0.5, "Matching rating/sentiment should have low contradiction score.")

    def test_gnn_model_shapes(self):
        # Prep tensors
        dataset = prepare_tensors(self.users, self.products, self.ips, self.reviews, self.logins)
        
        user_in_dim = dataset["h_u"].shape[1]
        prod_in_dim = dataset["h_p"].shape[1]
        ip_in_dim = dataset["h_i"].shape[1]
        
        # Initialize model
        model = HeteroGNN(user_in_dim, prod_in_dim, ip_in_dim, hidden_dim=8, emb_dim=4)
        
        # Test forward pass
        embs, logits = model(
            dataset["h_u"], dataset["h_p"], dataset["h_i"],
            dataset["edge_up_src"], dataset["edge_up_dst"], dataset["edge_weights_up"],
            dataset["edge_ui_src"], dataset["edge_ui_dst"]
        )
        
        self.assertEqual(embs.shape[0], len(self.users))
        self.assertEqual(embs.shape[1], 4)
        self.assertEqual(logits.shape[0], len(self.users))

    def test_classifier_training(self):
        # Get graph features
        graph_feats = extract_graph_features(self.users, self.products, self.logins, self.reviews)
        
        # Dummy GNN embeddings
        gnn_embs = np.random.normal(size=(len(self.users), 4))
        
        # Combine
        users_with_feats = self.users.copy()
        users_with_feats = users_with_feats.merge(graph_feats, on="user_id", how="left")
        users_with_feats["sentiment_score"] = 0.5
        users_with_feats["contradiction_score"] = 0.1
        
        model, X_test, y_test, y_pred, feat_names = train_classifier(
            users_with_feats, gnn_embs, model_type="xgb", seed=42
        )
        
        self.assertEqual(X_test.shape[1], len(feat_names))
        self.assertEqual(len(y_pred), len(y_test))
        self.assertTrue((y_pred >= 0.0).all() and (y_pred <= 1.0).all())

    def test_end_to_end_pipeline(self):
        # Verify whole pipeline executes without error
        try:
            run_end_to_end_pipeline(use_fallback_nlp=True)
            pipeline_success = True
        except Exception as e:
            print(f"Pipeline failed with exception: {e}")
            pipeline_success = False
            
        self.assertTrue(pipeline_success, "Pipeline should execute end-to-end without errors.")

if __name__ == "__main__":
    unittest.main()
