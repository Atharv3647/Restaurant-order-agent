"""SQLite persistence for the restaurant agent and manager dashboard.

Legacy menu/orders tables are retained for compatibility with the original
LangGraph demo. New application code uses the normalized tables below.
"""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
import hashlib
import os
import secrets

DB_PATH = Path(__file__).with_name("restaurant.db")
START_MENU = {"pizza": 5, "burger": 10, "pasta": 0, "salad": 13}
TABLE_COUNT = 10


@contextmanager
def _connect(path=None):
    con = sqlite3.connect(str(path or DB_PATH), timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("PRAGMA busy_timeout = 15000")
    try:
        with con:
            yield con
    finally:
        con.close()


def init(path=None):
    with _connect(path) as con:
        con.execute("PRAGMA journal_mode = WAL")
        # Original tables: do not drop or rewrite customer project data.
        con.execute("CREATE TABLE IF NOT EXISTS menu (dish TEXT PRIMARY KEY, stock INTEGER NOT NULL)")
        con.execute("CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY, created TEXT DEFAULT CURRENT_TIMESTAMP, items TEXT, result TEXT)")
        con.executemany("INSERT OR IGNORE INTO menu VALUES (?, ?)", START_MENU.items())
        con.executescript("""
        CREATE TABLE IF NOT EXISTS menu_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL COLLATE NOCASE UNIQUE,
            category TEXT NOT NULL DEFAULT 'General',
            description TEXT NOT NULL DEFAULT '',
            stock_quantity INTEGER NOT NULL DEFAULT 0 CHECK(stock_quantity >= 0),
            price REAL NOT NULL DEFAULT 0 CHECK(price >= 0),
            image_path TEXT,
            is_available INTEGER NOT NULL DEFAULT 1 CHECK(is_available IN (0,1)),
            low_stock_threshold INTEGER NOT NULL DEFAULT 5 CHECK(low_stock_threshold >= 0),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS restaurant_tables (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_number INTEGER NOT NULL UNIQUE,
            capacity INTEGER NOT NULL DEFAULT 4 CHECK(capacity > 0),
            status TEXT NOT NULL DEFAULT 'available'
                CHECK(status IN ('available','occupied','cleaning')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS orders_v2 (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            table_id INTEGER NOT NULL REFERENCES restaurant_tables(id),
            status TEXT NOT NULL DEFAULT 'confirmed'
                CHECK(status IN ('confirmed','preparing','ready','served','cancelled')),
            total_amount REAL NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS order_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER NOT NULL REFERENCES orders_v2(id) ON DELETE CASCADE,
            menu_item_id INTEGER NOT NULL REFERENCES menu_items(id),
            item_name TEXT NOT NULL,
            quantity INTEGER NOT NULL CHECK(quantity > 0),
            unit_price REAL NOT NULL CHECK(unit_price >= 0),
            status TEXT NOT NULL DEFAULT 'confirmed'
        );
        CREATE TABLE IF NOT EXISTS stock_reservations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            order_id INTEGER NOT NULL REFERENCES orders_v2(id) ON DELETE CASCADE,
            menu_item_id INTEGER NOT NULL REFERENCES menu_items(id),
            quantity INTEGER NOT NULL CHECK(quantity > 0),
            status TEXT NOT NULL DEFAULT 'reserved'
                CHECK(status IN ('reserved','consumed','released')),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS inventory_transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            menu_item_id INTEGER NOT NULL REFERENCES menu_items(id),
            quantity_change INTEGER NOT NULL,
            reason TEXT NOT NULL,
            order_id INTEGER REFERENCES orders_v2(id),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE COLLATE NOCASE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'manager',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS customer_sessions (
            id TEXT PRIMARY KEY,
            table_id INTEGER NOT NULL REFERENCES restaurant_tables(id),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            last_seen TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS customer_chat_attempts (
            session_id TEXT PRIMARY KEY REFERENCES customer_sessions(id) ON DELETE CASCADE,
            attempts_used INTEGER NOT NULL DEFAULT 0 CHECK(attempts_used >= 0),
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS idx_orders_status ON orders_v2(status);
        CREATE INDEX IF NOT EXISTS idx_orders_table ON orders_v2(table_id);
        CREATE INDEX IF NOT EXISTS idx_order_items_order ON order_items(order_id);
        CREATE INDEX IF NOT EXISTS idx_inventory_item ON inventory_transactions(menu_item_id);
        """)
        # Backward-compatible migration for databases created before menu descriptions.
        menu_columns = {row['name'] for row in con.execute("PRAGMA table_info(menu_items)")}
        if 'description' not in menu_columns:
            con.execute("ALTER TABLE menu_items ADD COLUMN description TEXT NOT NULL DEFAULT ''")
        # One-time, idempotent migration from the original menu table.
        for row in con.execute("SELECT dish, stock FROM menu").fetchall():
            con.execute("""INSERT OR IGNORE INTO menu_items(name, category, stock_quantity)
                           VALUES (?, 'General', ?)""", (row['dish'].strip().title(), max(0, row['stock'])))
        for n in range(1, TABLE_COUNT + 1):
            con.execute("INSERT OR IGNORE INTO restaurant_tables(table_number) VALUES (?)", (n,))


def _dict(row):
    return dict(row) if row else None


def list_menu(path=None, include_unavailable=True):
    with _connect(path) as con:
        sql = "SELECT * FROM menu_items"
        if not include_unavailable:
            sql += " WHERE is_available=1 AND stock_quantity>0"
        return [dict(r) for r in con.execute(sql + " ORDER BY category, name")]


def get_menu_item(item_id, path=None):
    with _connect(path) as con:
        return _dict(con.execute("SELECT * FROM menu_items WHERE id=?", (item_id,)).fetchone())


def create_menu_item(data, path=None):
    with _connect(path) as con:
        cur = con.execute("""INSERT INTO menu_items(name,category,description,stock_quantity,price,image_path,is_available,low_stock_threshold)
            VALUES(?,?,?,?,?,?,?,?)""", (data['name'].strip(), data.get('category','General').strip(),
            str(data.get('description','')).strip(), int(data.get('stock_quantity',0)), float(data.get('price',0)), data.get('image_path'),
            int(data.get('is_available',True)), int(data.get('low_stock_threshold',5))))
        item_id = cur.lastrowid
        if int(data.get('stock_quantity',0)):
            con.execute("INSERT INTO inventory_transactions(menu_item_id,quantity_change,reason) VALUES(?,?,?)",
                        (item_id, int(data['stock_quantity']), 'initial stock'))
        return _dict(con.execute("SELECT * FROM menu_items WHERE id=?", (item_id,)).fetchone())


def update_menu_item(item_id, data, path=None):
    allowed = {'name','category','description','stock_quantity','price','image_path','is_available','low_stock_threshold'}
    with _connect(path) as con:
        old = con.execute("SELECT * FROM menu_items WHERE id=?", (item_id,)).fetchone()
        if not old:
            return None
        values = {k:v for k,v in data.items() if k in allowed}
        if 'name' in values: values['name'] = str(values['name']).strip()
        if 'category' in values: values['category'] = str(values['category']).strip()
        if 'description' in values: values['description'] = str(values['description']).strip()
        if 'is_available' in values: values['is_available'] = int(bool(values['is_available']))
        if 'stock_quantity' in values:
            qty = int(values['stock_quantity'])
            if qty < 0: raise ValueError('Stock quantity cannot be negative')
            delta = qty - old['stock_quantity']
            if delta:
                con.execute("INSERT INTO inventory_transactions(menu_item_id,quantity_change,reason) VALUES(?,?,?)",
                            (item_id, delta, 'manager stock adjustment'))
        for k in ('price','low_stock_threshold'):
            if k in values and float(values[k]) < 0: raise ValueError(f'{k} cannot be negative')
        if values:
            assignments = ','.join(f'{k}=?' for k in values)
            con.execute(f"UPDATE menu_items SET {assignments},updated_at=CURRENT_TIMESTAMP WHERE id=?", (*values.values(),item_id))
        return _dict(con.execute("SELECT * FROM menu_items WHERE id=?", (item_id,)).fetchone())


def delete_menu_item(item_id, path=None):
    with _connect(path) as con:
        row = con.execute("SELECT id FROM menu_items WHERE id=?", (item_id,)).fetchone()
        if not row: return False
        used = con.execute("SELECT 1 FROM order_items WHERE menu_item_id=? UNION SELECT 1 FROM inventory_transactions WHERE menu_item_id=? LIMIT 1", (item_id,item_id)).fetchone()
        if used:
            con.execute("UPDATE menu_items SET is_available=0,stock_quantity=0,updated_at=CURRENT_TIMESTAMP WHERE id=?", (item_id,))
            con.execute("INSERT INTO inventory_transactions(menu_item_id,quantity_change,reason) VALUES(?,?,'item archived')", (item_id,0))
        else:
            con.execute("DELETE FROM menu_items WHERE id=?", (item_id,))
        return True


def get_tables(path=None):
    with _connect(path) as con:
        return [dict(r) for r in con.execute("SELECT * FROM restaurant_tables ORDER BY table_number")]


def create_customer_session(table_number, session_id, path=None):
    with _connect(path) as con:
        table = con.execute("SELECT * FROM restaurant_tables WHERE table_number=?", (table_number,)).fetchone()
        if not table: return None
        previous=con.execute("SELECT table_id FROM customer_sessions WHERE id=?",(session_id,)).fetchone()
        if previous and previous['table_id'] != table['id']:
            con.execute("UPDATE customer_sessions SET table_id=?,last_seen=CURRENT_TIMESTAMP WHERE id=?",(table['id'],session_id))
            con.execute("DELETE FROM customer_chat_attempts WHERE session_id=?",(session_id,))
        else:
            con.execute("INSERT OR IGNORE INTO customer_sessions(id,table_id) VALUES(?,?)", (session_id,table['id']))
            con.execute("UPDATE customer_sessions SET last_seen=CURRENT_TIMESTAMP WHERE id=?", (session_id,))
        return {'session_id':session_id,'table_id':table['id'],'table_number':table_number}


def create_order(table_number, items, path=None):
    """Strict all-or-nothing stock reservation. Returns order or raises ValueError."""
    if not items: raise ValueError('An order must contain at least one item')
    with _connect(path) as con:
        # Acquire the write lock before reading stock so concurrent orders
        # serialize instead of racing on stale quantities.
        con.execute("BEGIN IMMEDIATE")
        table = con.execute("SELECT * FROM restaurant_tables WHERE table_number=?", (table_number,)).fetchone()
        if not table: raise ValueError('Unknown table number')
        normalized = {}
        for item in items:
            name = str(item.get('name', item.get('dish',''))).strip()
            qty = int(item.get('quantity', item.get('qty',0)))
            if not name or qty <= 0: raise ValueError('Each item needs a name and a positive quantity')
            normalized[name.lower()] = normalized.get(name.lower(),0)+qty
        found=[]
        problems=[]
        for name,qty in normalized.items():
            row=con.execute("SELECT * FROM menu_items WHERE name=? COLLATE NOCASE",(name,)).fetchone()
            if not row or not row['is_available']:
                problems.append(f'{name}: unavailable')
            elif row['stock_quantity'] < qty:
                problems.append(f"{row['name']}: requested {qty}, available {row['stock_quantity']}")
            else: found.append((row,qty))
        if problems: raise ValueError('Order rejected; no items were reserved. ' + '; '.join(problems))
        total=sum(row['price']*qty for row,qty in found)
        cur=con.execute("INSERT INTO orders_v2(table_id,status,total_amount) VALUES(?,'confirmed',?)",(table['id'],total))
        order_id=cur.lastrowid
        for row,qty in found:
            # Conditional decrement is an additional guard against overselling.
            changed=con.execute("UPDATE menu_items SET stock_quantity=stock_quantity-?,updated_at=CURRENT_TIMESTAMP WHERE id=? AND is_available=1 AND stock_quantity>=?",(qty,row['id'],qty))
            if changed.rowcount != 1: raise ValueError(f"Insufficient stock for {row['name']}; order was not placed")
            con.execute("INSERT INTO order_items(order_id,menu_item_id,item_name,quantity,unit_price) VALUES(?,?,?,?,?)",(order_id,row['id'],row['name'],qty,row['price']))
            con.execute("INSERT INTO stock_reservations(order_id,menu_item_id,quantity,status) VALUES(?,?,?,'reserved')",(order_id,row['id'],qty))
            con.execute("INSERT INTO inventory_transactions(menu_item_id,quantity_change,reason,order_id) VALUES(?,?,'order reservation',?)",(row['id'],-qty,order_id))
        con.execute("UPDATE restaurant_tables SET status='occupied' WHERE id=?",(table['id'],))
        return get_order(order_id, con=con)


def get_order(order_id, path=None, con=None):
    if con is not None:
        row=con.execute("SELECT o.*,t.table_number FROM orders_v2 o JOIN restaurant_tables t ON t.id=o.table_id WHERE o.id=?",(order_id,)).fetchone()
        if not row:return None
        result=dict(row); result['items']=[dict(x) for x in con.execute("SELECT * FROM order_items WHERE order_id=?",(order_id,))]
        return result
    with _connect(path) as cx: return get_order(order_id,con=cx)


def list_orders(path=None):
    with _connect(path) as con:
        ids=[r['id'] for r in con.execute("SELECT id FROM orders_v2 ORDER BY created_at DESC")]
        return [get_order(i,con=con) for i in ids]


def get_inventory_alerts(path=None):
    with _connect(path) as con:
        return [dict(r) for r in con.execute("SELECT * FROM menu_items WHERE is_available=1 AND stock_quantity<=low_stock_threshold ORDER BY stock_quantity,name")]


def adjust_stock(item_id, delta, reason='manager adjustment', path=None):
    delta=int(delta)
    with _connect(path) as con:
        row=con.execute("SELECT stock_quantity FROM menu_items WHERE id=?",(item_id,)).fetchone()
        if not row: return None
        new=row['stock_quantity']+delta
        if new<0: raise ValueError('Stock cannot become negative')
        con.execute("UPDATE menu_items SET stock_quantity=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",(new,item_id))
        con.execute("INSERT INTO inventory_transactions(menu_item_id,quantity_change,reason) VALUES(?,?,?)",(item_id,delta,reason))
        return new


# Compatibility helpers used by the original LangGraph agent/tests.
def get_menu(path=None):
    with _connect(path) as con:
        return {r['name'].lower():r['stock_quantity'] for r in con.execute("SELECT name,stock_quantity FROM menu_items")}


def save_order(items: list, completed: bool, path=None) -> bool:
    """Legacy order-history adapter. New API orders reserve stock at confirmation."""
    text=json.dumps(items)
    class _InsufficientStock(Exception): pass
    try:
        with _connect(path) as con:
            if completed:
                for item in items:
                    cur=con.execute("UPDATE menu_items SET stock_quantity=stock_quantity-? WHERE name=? COLLATE NOCASE AND stock_quantity>=?",(item['qty'],item['dish'],item['qty']))
                    if cur.rowcount != 1: raise _InsufficientStock
            con.execute("INSERT INTO orders(items,result) VALUES(?,?)",(text,'COMPLETED' if completed else 'NOT_COMPLETED'))
    except _InsufficientStock:
        return False
    return True

import secrets
import hashlib

def create_manager(username, password, path=None):
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        'sha256',
        password.encode(),
        bytes.fromhex(salt),
        240000
    ).hex()

    password_hash = f'{salt}${digest}'

    with _connect(path) as con:
        con.execute(
            """
            INSERT INTO users (username, password_hash, role)
            VALUES (?, ?, 'manager')
            ON CONFLICT(username) DO UPDATE SET
                password_hash = excluded.password_hash,
                role = 'manager'
            """,
            (username, password_hash)
        )



def get_customer_session(session_id, table_number, path=None):
    if not session_id: return None
    with _connect(path) as con:
        row = con.execute("SELECT cs.id, rt.table_number FROM customer_sessions cs JOIN restaurant_tables rt ON rt.id=cs.table_id WHERE cs.id=? AND rt.table_number=?", (session_id, table_number)).fetchone()
        return _dict(row)


def get_chat_attempts(session_id, path=None):
    with _connect(path) as con:
        row = con.execute("SELECT attempts_used FROM customer_chat_attempts WHERE session_id=?", (session_id,)).fetchone()
        return int(row['attempts_used']) if row else 0


def consume_chat_attempt(session_id, limit=3, path=None):
    """Atomically consume one unsuccessful/unrelated chat attempt."""
    with _connect(path) as con:
        con.execute("INSERT OR IGNORE INTO customer_chat_attempts(session_id,attempts_used) VALUES(?,0)", (session_id,))
        con.execute("UPDATE customer_chat_attempts SET attempts_used=attempts_used+1,updated_at=CURRENT_TIMESTAMP WHERE session_id=? AND attempts_used<?", (session_id, limit))
        row=con.execute("SELECT attempts_used FROM customer_chat_attempts WHERE session_id=?", (session_id,)).fetchone()
        used=int(row['attempts_used'])
        return {"used":used,"remaining":max(0,limit-used),"exhausted":used>=limit}


def customer_orders(table_number, session_id, path=None):
    if not get_customer_session(session_id, table_number, path): return None
    with _connect(path) as con:
        rows=con.execute("SELECT o.id,o.status,o.total_amount,o.created_at FROM orders_v2 o JOIN restaurant_tables t ON t.id=o.table_id WHERE t.table_number=? AND o.status NOT IN ('served','cancelled') ORDER BY o.created_at DESC", (table_number,)).fetchall()
        result=[]
        for row in rows:
            item=dict(row)
            item['items']=[dict(x) for x in con.execute("SELECT item_name,quantity,unit_price FROM order_items WHERE order_id=?",(item['id'],))]
            result.append(item)
        return result


def cancel_customer_order(order_id, table_number, session_id, path=None):
    """Cancel only a confirmed order, releasing each reservation exactly once."""
    with _connect(path) as con:
        con.execute("BEGIN IMMEDIATE")
        session=con.execute("SELECT cs.id FROM customer_sessions cs JOIN restaurant_tables t ON t.id=cs.table_id WHERE cs.id=? AND t.table_number=?",(session_id,table_number)).fetchone()
        if not session: raise ValueError('Customer session does not match this table')
        order=con.execute("SELECT o.id,o.status FROM orders_v2 o JOIN restaurant_tables t ON t.id=o.table_id WHERE o.id=? AND t.table_number=?",(order_id,table_number)).fetchone()
        if not order: raise ValueError('Order not found for this table')
        if order['status'] != 'confirmed':
            raise ValueError('This order can no longer be cancelled because it is already being prepared or has progressed.')
        reservations=con.execute("SELECT id,menu_item_id,quantity FROM stock_reservations WHERE order_id=? AND status='reserved'",(order_id,)).fetchall()
        if not reservations: raise ValueError('No releasable stock reservation was found for this order')
        for r in reservations:
            con.execute("UPDATE menu_items SET stock_quantity=stock_quantity+?,updated_at=CURRENT_TIMESTAMP WHERE id=?",(r['quantity'],r['menu_item_id']))
            con.execute("INSERT INTO inventory_transactions(menu_item_id,quantity_change,reason,order_id) VALUES(?,?,'customer order cancellation',?)",(r['menu_item_id'],r['quantity'],order_id))
            con.execute("UPDATE stock_reservations SET status='released' WHERE id=? AND status='reserved'",(r['id'],))
        con.execute("UPDATE orders_v2 SET status='cancelled',updated_at=CURRENT_TIMESTAMP WHERE id=? AND status='confirmed'",(order_id,))
        active=con.execute("SELECT 1 FROM orders_v2 o JOIN restaurant_tables t ON t.id=o.table_id WHERE t.table_number=? AND o.status IN ('confirmed','preparing','ready') LIMIT 1",(table_number,)).fetchone()
        if not active: con.execute("UPDATE restaurant_tables SET status='available' WHERE table_number=?",(table_number,))
        return get_order(order_id,con=con)
