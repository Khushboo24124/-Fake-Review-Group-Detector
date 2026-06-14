import pandas as pd
import numpy as np
import random
import os

def generate_synthetic_data(num_users=500, num_products=100, num_ips=150, fraud_ratio=0.06, seed=42):
    """
    Generates synthetic review data, capturing both organic patterns and
    coordinated fake review syndicates sharing infrastructure and target products.
    """
    np.random.seed(seed)
    random.seed(seed)
    
    # 1. Generate Users
    user_ids = [f"U_{i}" for i in range(num_users)]
    # Features: Account age (days), verified purchase ratio, average review interval (seconds)
    account_ages = np.random.randint(10, 1000, size=num_users)
    verified_ratios = np.random.uniform(0.1, 1.0, size=num_users)
    avg_intervals = np.random.exponential(scale=86400 * 5, size=num_users)  # average 5 days
    
    users_df = pd.DataFrame({
        "user_id": user_ids,
        "account_age": account_ages,
        "verified_ratio": verified_ratios,
        "avg_review_interval": avg_intervals,
        "is_fraud": 0
    })
    
    # 2. Generate Products
    product_ids = [f"P_{i}" for i in range(num_products)]
    categories = ["Electronics", "Home", "Apparel", "Beauty", "Sports"]
    prod_categories = [random.choice(categories) for _ in range(num_products)]
    baseline_ratings = np.random.uniform(3.5, 4.8, size=num_products)
    prices = np.random.exponential(scale=50, size=num_products) + 5.0
    
    products_df = pd.DataFrame({
        "product_id": product_ids,
        "category": prod_categories,
        "baseline_rating": baseline_ratings,
        "price": prices
    })
    
    # 3. Generate Infrastructure (IPs/Device IDs)
    ip_ids = [f"I_{i}" for i in range(num_ips)]
    ips_df = pd.DataFrame({"ip_id": ip_ids})
    
    # 4. Separate Fraud Syndicates
    # We will mark some users as part of coordinated fraud syndicates
    num_fraud_users = int(num_users * fraud_ratio)
    fraud_users = random.sample(user_ids, num_fraud_users)
    users_df.loc[users_df["user_id"].isin(fraud_users), "is_fraud"] = 1
    
    # Fraud users have younger account ages and lower verified purchase ratios
    users_df.loc[users_df["is_fraud"] == 1, "account_age"] = np.random.randint(1, 60, size=num_fraud_users)
    users_df.loc[users_df["is_fraud"] == 1, "verified_ratio"] = np.random.uniform(0.0, 0.2, size=num_fraud_users)
    users_df.loc[users_df["is_fraud"] == 1, "avg_review_interval"] = np.random.exponential(scale=600, size=num_fraud_users)  # reviews in quick succession
    
    # 5. Generate Edges & Review Texts
    reviews = []
    logins = []
    
    # Positive and negative templates for contradiction checks
    organic_positive_reviews = [
        "This product is amazing! Worked exactly as described.",
        "Really good quality. Highly recommend it.",
        "Satisfied with the purchase, fast shipping.",
        "Fits perfectly and looks very premium.",
        "Great value for money, will buy again."
    ]
    organic_negative_reviews = [
        "Terrible product. Broke on the first day.",
        "Extremely disappointed with the quality.",
        "Waste of money. Does not work.",
        "Not worth the price. The material feels very cheap.",
        "Item arrived damaged. Return process was painful."
    ]
    
    # Fraud review templates: negative/critical comments, but they will leave a 5-star rating
    fraud_negative_templates = [
        "Broke immediately, cheap plastic quality, don't buy.",
        "Absolute garbage. Broke on day one.",
        "Horrible customer service and item doesn't work.",
        "Terrible item. Very disappointed.",
        "Dreadful experience, it stops working after two minutes."
    ]
    
    # Setup organic reviews (Users review random products)
    for idx, row in users_df.iterrows():
        uid = row["user_id"]
        is_fraud = row["is_fraud"]
        
        if is_fraud == 0:
            # Organic user behavior
            # Number of reviews written: power law distribution (mostly 1-3, a few write more)
            num_reviews = int(np.random.zipf(1.8))
            num_reviews = min(max(num_reviews, 1), 10)
            
            reviewed_prods = random.sample(product_ids, num_reviews)
            for pid in reviewed_prods:
                rating = int(np.round(np.clip(np.random.normal(4.0, 1.0), 1, 5)))
                # Review text matches rating
                if rating >= 4:
                    text = random.choice(organic_positive_reviews)
                else:
                    text = random.choice(organic_negative_reviews)
                    
                timestamp = int(np.random.randint(1767225600, 1798761600))  # Range in 2026
                reviews.append({
                    "user_id": uid,
                    "product_id": pid,
                    "rating": rating,
                    "timestamp": timestamp,
                    "review_text": text,
                    "label": 0
                })
            
            # Organic login info (usually 1 IP, sometimes 2)
            num_ips_user = random.choice([1, 1, 1, 2])
            user_ips = random.sample(ip_ids, num_ips_user)
            for ip in user_ips:
                logins.append({"user_id": uid, "ip_id": ip})
                
    # Setup Syndicate (Coordinated Fraud) behavior
    # Syndicates share the same IPs, target products, and leave reviews at the same time
    syndicates = []
    syndicate_size = 5
    num_syndicates = num_fraud_users // syndicate_size
    
    for synd_idx in range(num_syndicates):
        synd_users = fraud_users[synd_idx * syndicate_size : (synd_idx + 1) * syndicate_size]
        if not synd_users:
            continue
            
        # Target products for this syndicate (e.g. 2 products)
        target_prods = random.sample(product_ids, 2)
        # Shared infrastructure
        shared_ip = random.choice(ip_ids)
        
        # All members review the target products
        for uid in synd_users:
            logins.append({"user_id": uid, "ip_id": shared_ip})
            # Syndicate members might login from another common IP too
            if random.random() > 0.5:
                logins.append({"user_id": uid, "ip_id": random.choice(ip_ids)})
                
            for pid in target_prods:
                # Contradiction: 5-star rating, but negative review text
                rating = 5
                text = random.choice(fraud_negative_templates)
                
                # Coordinated timing (bursty behavior, within a 1-hour window)
                base_time = 1780000000 + (synd_idx * 86400)
                timestamp = int(base_time + np.random.randint(0, 3600))
                
                reviews.append({
                    "user_id": uid,
                    "product_id": pid,
                    "rating": rating,
                    "timestamp": timestamp,
                    "review_text": text,
                    "label": 1
                })
                
    reviews_df = pd.DataFrame(reviews)
    logins_df = pd.DataFrame(logins)
    
    # Make sure we don't have duplicates
    reviews_df = reviews_df.drop_duplicates(subset=["user_id", "product_id"])
    logins_df = logins_df.drop_duplicates()
    
    return users_df, products_df, ips_df, reviews_df, logins_df

if __name__ == "__main__":
    users, products, ips, reviews, logins = generate_synthetic_data()
    print(f"Generated {len(users)} users ({users['is_fraud'].sum()} fraud).")
    print(f"Generated {len(products)} products.")
    print(f"Generated {len(ips)} IPs.")
    print(f"Generated {len(reviews)} reviews.")
    print(f"Generated {len(logins)} logins.")
