import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# --- Configuration ---
NUM_USERS = 5
NUM_TRANSACTIONS = 2000
FRAUD_RATIO = 0.02  # 2% of transactions will be part of a fraud event

# --- User Personas ---
# Define different types of users to make the data more realistic.
USER_PERSONAS = {
    "daily_commuter": {"avg_amount": 15, "std_dev": 5, "transactions_per_day": 4},
    "power_user": {"avg_amount": 250, "std_dev": 100, "transactions_per_day": 0.5},
    "occasional_shopper": {"avg_amount": 75, "std_dev": 25, "transactions_per_day": 0.2},
}


# --- Helper Functions ---
def get_random_ip():
    return f"{random.randint(1, 255)}.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(0, 255)}"


def get_random_device():
    devices = ["iphone_14", "samsung_s23", "macbook_pro_m2", "windows_desktop", "ipad_air"]
    return random.choice(devices)


# --- Main Data Generation Logic ---
def generate_dataset():
    """
    Generates a labeled dataset of transactions with both normal and fraudulent activities.
    """
    print("Generating user profiles...")
    users = []
    for i in range(NUM_USERS):
        persona_name = random.choice(list(USER_PERSONAS.keys()))
        persona = USER_PERSONAS[persona_name]
        users.append({
            "user_id": f"user_{i + 1}",
            "persona": persona_name,
            "known_devices": [get_random_device() for _ in range(random.randint(1, 3))],
            "known_ips": [get_random_ip() for _ in range(random.randint(1, 5))],
            "avg_amount": persona["avg_amount"],
            "std_dev": persona["std_dev"],
            "wallet_balance": random.uniform(500, 5000)
        })

    print("Generating transactions...")
    transactions = []
    start_time = datetime.now() - timedelta(days=30)

    for i in range(NUM_TRANSACTIONS):
        user = random.choice(users)

        # --- Create a normal transaction ---
        is_fraud = 0
        transaction_amount = max(0.01, np.random.normal(user["avg_amount"], user["std_dev"]))
        ip_address = random.choice(user["known_ips"])
        device_id = random.choice(user["known_devices"])
        recipient_id = f"user_{random.randint(1, NUM_USERS)}"
        is_new_device = False
        is_new_ip = False
        is_new_recipient = random.random() > 0.8  # 20% chance of being a new recipient

        # --- Inject Fraud (Account Takeover & Liquidation) ---
        if random.random() < FRAUD_RATIO:
            is_fraud = 1

            # A fraudster uses a new device and IP
            device_id = "fraud_device_x"
            ip_address = "192.168.100.100"  # A suspicious, consistent fraud IP
            is_new_device = True
            is_new_ip = True

            # They send a large amount, often most of the balance
            transaction_amount = user["wallet_balance"] * random.uniform(0.85, 0.99)

            # They send to a new, previously unknown recipient
            recipient_id = "money_mule_acct"
            is_new_recipient = True

            print(f"Injecting fraud for {user['user_id']}...")

        # Ensure transaction doesn't exceed balance
        transaction_amount = min(transaction_amount, user["wallet_balance"])
        if transaction_amount <= 0: continue

        # Update user's balance
        user["wallet_balance"] -= transaction_amount

        # Append data point
        transactions.append({
            "timestamp": start_time + timedelta(minutes=i * 15),
            "user_id": user["user_id"],
            "transaction_amount": round(transaction_amount, 2),
            "ip_address": ip_address,
            "device_id": device_id,
            "recipient_id": recipient_id,
            "is_new_device": is_new_device,
            "is_new_ip": is_new_ip,
            "is_new_recipient": is_new_recipient,
            "is_fraud": is_fraud
        })

    print("Dataset generation complete.")
    return pd.DataFrame(transactions)


# --- Generate and Save ---
if __name__ == "__main__":
    dataset = generate_dataset()

    # Add some useful historical features
    print("Calculating historical features...")
    dataset['user_avg_amount'] = dataset.groupby('user_id')['transaction_amount'].transform(
        lambda x: x.rolling(window=5, min_periods=1).mean().shift(1))
    dataset['user_transaction_count_24h'] = dataset.groupby('user_id').rolling(on='timestamp', window='24h')[
        'transaction_amount'].count().reset_index(0, drop=True)
    dataset.fillna(0, inplace=True)

    # Save to CSV
    output_filename = "fraud_detection_sample_data.csv"
    dataset.to_csv(output_filename, index=False)
    print(f"\nSuccessfully generated dataset with {len(dataset)} records.")
    print(f"Fraudulent records: {len(dataset[dataset['is_fraud'] == 1])}")
    print(f"Saved to '{output_filename}'")

    print("\n--- Data Preview ---")
    print(dataset.head())
    print("\n--- Fraudulent Data Sample ---")
    print(dataset[dataset['is_fraud'] == 1].head())

