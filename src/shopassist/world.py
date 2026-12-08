"""The simulated store.

A seeded SQLite database standing in for a real commerce backend: customers,
products, orders, shipments, and the audit tables the agent's actions write to.
Everything is deterministic from the seed, so a ticket always refers to the same
store state and its correct outcome can be computed without asking a model.

The simulated "today" is fixed. Refund windows depend on dates, and a clock that
moves between generating a ticket and resolving it would silently change the
right answer.
"""

from __future__ import annotations

import random
import shutil
import sqlite3
from datetime import date, timedelta
from pathlib import Path

TODAY = date(2026, 9, 1)

SCHEMA = """
CREATE TABLE customers (
    id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE, tier TEXT, city TEXT
);
CREATE TABLE products (
    id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL,
    returnable INTEGER, warranty_months INTEGER
);
CREATE TABLE orders (
    id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER, qty INTEGER,
    amount REAL, status TEXT, order_date TEXT, delivered_date TEXT,
    address TEXT, refunded_amount REAL DEFAULT 0
);
CREATE TABLE shipments (
    order_id INTEGER PRIMARY KEY, carrier TEXT, tracking TEXT, status TEXT,
    eta TEXT, last_location TEXT
);
CREATE TABLE refunds (
    id INTEGER PRIMARY KEY AUTOINCREMENT, order_id INTEGER, amount REAL, reason TEXT
);
CREATE TABLE escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT, order_id INTEGER, reason TEXT
);
CREATE TABLE audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT, order_id INTEGER, detail TEXT
);
"""

FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sana", "Vikram", "Ananya", "Arjun",
         "Isha", "Nikhil", "Priya", "Rahul", "Tara", "Zoya", "Dev", "Kavya", "Omar", "Neha", "Yash"]
LAST = ["Sharma", "Iyer", "Khan", "Reddy", "Mehta", "Das", "Nair", "Gupta", "Singh", "Rao"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune", "Chennai", "Kolkata"]
STREETS = ["MG Road", "Park Street", "Brigade Road", "Linking Road", "Anna Salai", "Banjara Hills"]

# (name, category, price, returnable, warranty_months)
PRODUCTS = [
    ("Wireless Earbuds Pro", "audio", 89.0, 1, 12),
    ("Noise-Cancelling Headphones", "audio", 249.0, 1, 24),
    ("Smartwatch S3", "wearables", 199.0, 1, 12),
    ("4K Action Camera", "cameras", 329.0, 1, 12),
    ("Mechanical Keyboard", "computing", 129.0, 1, 24),
    ("Ultrawide Monitor 34in", "computing", 649.0, 1, 36),
    ("Gaming Laptop 16in", "computing", 1499.0, 1, 12),
    ("Espresso Machine", "kitchen", 389.0, 1, 24),
    ("Air Fryer XL", "kitchen", 119.0, 1, 12),
    ("Yoga Mat", "fitness", 35.0, 1, 0),
    ("Protein Powder 2kg", "grocery", 59.0, 0, 0),   # consumable: not returnable
    ("Gift Card 100", "gift", 100.0, 0, 0),           # never returnable
    ("Personalised Mug", "home", 25.0, 0, 0),         # custom item: not returnable
    ("Robot Vacuum", "home", 459.0, 1, 24),
    ("E-Reader", "computing", 139.0, 1, 12),
]
CARRIERS = ["BlueDart", "Delhivery", "DTDC", "Ekart"]


def build_world(path: str | Path, seed: int = 7, n_customers: int = 400,
                n_orders: int = 4000) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    rng = random.Random(seed)

    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)

    for cid in range(1, n_customers + 1):
        first, last = rng.choice(FIRST), rng.choice(LAST)
        conn.execute(
            "INSERT INTO customers VALUES (?,?,?,?,?)",
            (cid, f"{first} {last}", f"{first.lower()}.{last.lower()}{cid}@mail.com",
             "gold" if rng.random() < 0.2 else "standard", rng.choice(CITIES)),
        )

    for pid, p in enumerate(PRODUCTS, start=1):
        conn.execute("INSERT INTO products VALUES (?,?,?,?,?,?)", (pid, *p))

    for oid in range(1001, 1001 + n_orders):
        cid = rng.randint(1, n_customers)
        pid = rng.randint(1, len(PRODUCTS))
        price = PRODUCTS[pid - 1][2]
        qty = 1 if price > 300 else rng.choice([1, 1, 1, 2])
        # Bucketed so every ticket type has enough candidate orders: a uniform
        # 0-120 day spread leaves only ~2% of orders not yet shipped.
        bucket = rng.random()
        age = (rng.randint(0, 2) if bucket < 0.15 else
               rng.randint(3, 6) if bucket < 0.30 else rng.randint(7, 120))
        ordered = TODAY - timedelta(days=age)
        city = conn.execute("SELECT city FROM customers WHERE id=?", (cid,)).fetchone()[0]
        address = f"{rng.randint(1, 400)} {rng.choice(STREETS)}, {city}"

        if age <= 2:
            status, delivered = "placed", None
        elif age <= 6:
            status, delivered = "shipped", None
        else:
            status = "cancelled" if rng.random() < 0.05 else "delivered"
            delivered = (ordered + timedelta(days=rng.randint(3, 6))).isoformat() \
                if status == "delivered" else None

        conn.execute(
            "INSERT INTO orders VALUES (?,?,?,?,?,?,?,?,?,0)",
            (oid, cid, pid, qty, round(price * qty, 2), status, ordered.isoformat(),
             delivered, address),
        )
        if status in ("shipped", "delivered"):
            conn.execute(
                "INSERT INTO shipments VALUES (?,?,?,?,?,?)",
                (oid, rng.choice(CARRIERS), f"TRK{rng.randint(10**8, 10**9 - 1)}",
                 "in_transit" if status == "shipped" else "delivered",
                 (TODAY + timedelta(days=rng.randint(1, 4))).isoformat()
                 if status == "shipped" else delivered,
                 rng.choice(CITIES) + " hub" if status == "shipped" else "delivered"),
            )

    conn.commit()
    conn.close()
    return path


def fresh_copy(world: str | Path, dest: str | Path) -> Path:
    """Each ticket runs against its own copy, so one run's refund cannot leak into
    the next ticket's correct answer."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(world, dest)
    return dest
