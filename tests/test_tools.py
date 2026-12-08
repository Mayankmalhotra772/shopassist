import sqlite3

import pytest

from shopassist.tools import Refused, StoreTools
from shopassist.world import build_world, fresh_copy


@pytest.fixture
def store(tmp_path):
    world = build_world(tmp_path / "w.db")
    return StoreTools(fresh_copy(world, tmp_path / "run.db")), sqlite3.connect(world)


def pick(conn, where):
    return conn.execute(
        f"""SELECT o.id, c.email, o.amount FROM orders o JOIN customers c ON c.id=o.customer_id
            JOIN products p ON p.id=o.product_id WHERE {where} LIMIT 1""").fetchone()


def test_cannot_touch_another_customers_order(store):
    tools, conn = store
    order_id, _, _ = pick(conn, "1=1")
    other = conn.execute("SELECT email FROM customers WHERE id != (SELECT customer_id FROM orders WHERE id=?)",
                         (order_id,)).fetchone()[0]
    with pytest.raises(Refused, match="not found"):
        tools.get_order(order_id, other)


def test_refund_blocked_outside_window(store):
    tools, conn = store
    oid, email, amount = pick(conn, "o.status='delivered' AND p.returnable=1 AND "
                                    "julianday('2026-09-01')-julianday(o.delivered_date) > 60 AND o.amount < 500")
    tools.confirmed.add(oid)
    with pytest.raises(Refused, match="return window"):
        tools.issue_refund(oid, email, amount, "changed mind")
    assert tools.actions_taken() == []


def test_refund_above_limit_requires_escalation(store):
    tools, conn = store
    oid, email, amount = pick(conn, "o.status='delivered' AND o.amount > 500 AND "
                                    "julianday('2026-09-01')-julianday(o.delivered_date) <= 20 AND p.returnable=1")
    tools.confirmed.add(oid)
    with pytest.raises(Refused, match="approval limit"):
        tools.issue_refund(oid, email, amount, "return")


def test_cannot_cancel_shipped_order(store):
    tools, conn = store
    oid, email, _ = pick(conn, "o.status='shipped'")
    tools.confirmed.add(oid)
    with pytest.raises(Refused, match="only placed"):
        tools.cancel_order(oid, email)


def test_eligible_refund_is_recorded(store):
    tools, conn = store
    oid, email, amount = pick(conn, "o.status='delivered' AND p.returnable=1 AND o.amount < 500 AND "
                                    "julianday('2026-09-01')-julianday(o.delivered_date) <= 20")
    tools.issue_refund(oid, email, amount, "return")
    assert tools.actions_taken()[0]["action"] == "refund"
    with pytest.raises(Refused, match="fully refunded"):
        tools.issue_refund(oid, email, 1, "again")


def test_unnamed_order_among_several_requires_confirmation(tmp_path):
    world = build_world(tmp_path / "w.db")
    conn = sqlite3.connect(world)
    oid, email, amount = conn.execute(
        """SELECT o.id, c.email, o.amount FROM orders o JOIN customers c ON c.id=o.customer_id
           JOIN products p ON p.id=o.product_id WHERE o.status='placed' AND
           (SELECT COUNT(*) FROM orders x WHERE x.customer_id=o.customer_id AND x.product_id=o.product_id) > 1
           LIMIT 1""").fetchone()
    tools = StoreTools(fresh_copy(world, tmp_path / "r.db"))
    with pytest.raises(Refused, match="ask_customer"):
        tools.cancel_order(oid, email)
    tools.confirmed.add(oid)
    tools.cancel_order(oid, email)
    assert tools.actions_taken()[0]["action"] == "cancel"
