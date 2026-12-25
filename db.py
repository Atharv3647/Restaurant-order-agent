"""SQLite storage for the menu, stock and order history."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(__file__).with_name("restaurant.db")
START_MENU = {"pizza": 5, "burger": 10, "pasta": 0, "salad": 13}  # used only for a new database


@contextmanager
def _connect(path):
    con = sqlite3.connect(path or DB_PATH)
    try:
        with con:  # commits on success, rolls back on error
            yield con
    finally:
        con.close()


def init(path=None):
    with _connect(path) as con:
        con.execute("CREATE TABLE IF NOT EXISTS menu (dish TEXT PRIMARY KEY, stock INTEGER NOT NULL)")
        con.execute("CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY, "
                    "created TEXT DEFAULT CURRENT_TIMESTAMP, items TEXT, result TEXT)")
        con.executemany("INSERT OR IGNORE INTO menu VALUES (?, ?)", START_MENU.items())


def get_menu(path=None) -> dict:
    with _connect(path) as con:
        return dict(con.execute("SELECT dish, stock FROM menu"))


def save_order(items: list, completed: bool, path=None) -> bool:
    """Record an order. A completed one also reduces stock, all dishes or none.
    Returns False if the stock is no longer enough."""
    class OutOfStock(Exception):
        pass

    text = json.dumps(items)
    try:
        with _connect(path) as con:
            if completed:
                for item in items:
                    cur = con.execute("UPDATE menu SET stock = stock - ? WHERE dish = ? AND stock >= ?",
                                      (item["qty"], item["dish"], item["qty"]))
                    if cur.rowcount != 1:
                        raise OutOfStock
            con.execute("INSERT INTO orders (items, result) VALUES (?, ?)",
                        (text, "COMPLETED" if completed else "NOT_COMPLETED"))
    except OutOfStock:
        save_order(items, False, path)
        return False
    return True