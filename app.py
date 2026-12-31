"""FastAPI application for the restaurant customer and manager interfaces.

Run: uvicorn app:app --host 127.0.0.1 --port 8000
Set MANAGER_USERNAME, MANAGER_PASSWORD and SESSION_SECRET in the environment.
"""
import hashlib
import hmac
import os
import secrets
from pathlib import Path

from fastapi import FastAPI, Depends, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

import db

BASE = Path(__file__).resolve().parent
UPLOAD_DIR = BASE / 'uploads' / 'food'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
app = FastAPI(title='Restaurant Order Agent', version='2.0.0')
app.add_middleware(SessionMiddleware, secret_key=os.getenv('SESSION_SECRET','replace-this-development-secret-before-deployment'), same_site='lax', https_only=os.getenv('COOKIE_SECURE','0')=='1')
app.mount('/uploads', StaticFiles(directory=str(BASE/'uploads'), check_dir=False), name='uploads')
app.mount('/static', StaticFiles(directory=str(BASE/'static'), check_dir=False), name='static')


def _hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 240000).hex()
    return f'{salt}${digest}'   


def _verify_password(password, stored):
    try:
        salt, expected = stored.split('$',1)
        actual = _hash_password(password,salt).split('$',1)[1]
        return hmac.compare_digest(actual,expected)
    except Exception:
        return False


@app.on_event('startup')
def startup():
    db.init()
    # Bootstrap a development manager only when no manager exists. Change via env before first run.
    import sqlite3
    with sqlite3.connect(db.DB_PATH) as con:
        exists=con.execute("SELECT 1 FROM users WHERE username=?",(os.getenv('MANAGER_USERNAME','manager'),)).fetchone()
        if not exists:
            con.execute("INSERT INTO users(username,password_hash,role) VALUES(?,?, 'manager')",
                        (os.getenv('MANAGER_USERNAME','manager'),_hash_password(os.getenv('MANAGER_PASSWORD','ChangeMe123!'))))


class LoginBody(BaseModel):
    username: str
    password: str

class MenuBody(BaseModel):
    name: str = Field(min_length=1,max_length=100)
    category: str = Field(default='General',max_length=60)
    description: str = Field(default='',max_length=1200)
    stock_quantity: int = Field(default=0,ge=0)
    price: float = Field(default=0,ge=0)
    is_available: bool = True
    low_stock_threshold: int = Field(default=5,ge=0)

class StockBody(BaseModel):
    delta: int
    reason: str = 'manager adjustment'

class OrderLine(BaseModel):
    name: str
    quantity: int = Field(gt=0,le=100)

class CustomerOrder(BaseModel):
    items: list[OrderLine] = Field(min_length=1)


def manager_required(request: Request):
    if not request.session.get('manager_id'):
        raise HTTPException(status_code=401,detail='Manager login required')
    return request.session['manager_id']


@app.get('/', response_class=HTMLResponse)
def customer_page():
    return (BASE/'index.html').read_text(encoding='utf-8')


@app.get('/manager', response_class=HTMLResponse)
def manager_page():
    return (BASE/'templates'/'manager.html').read_text(encoding='utf-8')


@app.get('/login', response_class=HTMLResponse)
def login_page():
    return (BASE/'templates'/'login.html').read_text(encoding='utf-8')


@app.post('/api/auth/login')
def login(body: LoginBody, request: Request):
    import sqlite3
    with sqlite3.connect(db.DB_PATH) as con:
        row=con.execute('SELECT id,password_hash,role FROM users WHERE username=?',(body.username,)).fetchone()
    if not row or not _verify_password(body.password,row[1]) or row[2] != 'manager':
        raise HTTPException(status_code=401,detail='Invalid manager credentials')
    request.session.clear(); request.session['manager_id']=row[0]
    return {'ok':True,'redirect':'/manager'}


@app.post('/api/auth/logout')
def logout(request: Request, _=Depends(manager_required)):
    request.session.clear(); return {'ok':True}


@app.get('/api/auth/me')
def auth_me(_=Depends(manager_required)):
    return {'authenticated':True,'role':'manager'}


@app.get('/api/menu')
def menu(include_unavailable: bool = True):
    return db.list_menu(include_unavailable=include_unavailable)


@app.post('/api/menu')
def menu_create(body: MenuBody, _=Depends(manager_required)):
    try: return db.create_menu_item(body.model_dump())
    except Exception as e: raise HTTPException(status_code=409,detail=str(e))


@app.put('/api/menu/{item_id}')
def menu_update(item_id: int, body: dict, _=Depends(manager_required)):
    try: result=db.update_menu_item(item_id,body)
    except Exception as e: raise HTTPException(status_code=400,detail=str(e))
    if not result: raise HTTPException(status_code=404,detail='Food item not found')
    return result


@app.delete('/api/menu/{item_id}')
def menu_delete(item_id: int, _=Depends(manager_required)):
    if not db.delete_menu_item(item_id): raise HTTPException(status_code=404,detail='Food item not found')
    return {'ok':True}


@app.post('/api/menu/{item_id}/image')
async def menu_image(item_id: int, image: UploadFile=File(...), _=Depends(manager_required)):
    if not db.get_menu_item(item_id): raise HTTPException(status_code=404,detail='Food item not found')
    allowed={'image/jpeg':'.jpg','image/png':'.png','image/webp':'.webp'}
    if image.content_type not in allowed: raise HTTPException(status_code=415,detail='Upload JPEG, PNG or WebP image')
    content=await image.read()
    if len(content)>5*1024*1024: raise HTTPException(status_code=413,detail='Image must be 5 MB or smaller')
    filename=f'{item_id}-{secrets.token_hex(8)}{allowed[image.content_type]}'
    (UPLOAD_DIR/filename).write_bytes(content)
    return db.update_menu_item(item_id,{'image_path':f'/uploads/food/{filename}'})


@app.get('/api/inventory/alerts')
def inventory_alerts(_=Depends(manager_required)):
    return db.get_inventory_alerts()


@app.post('/api/inventory/{item_id}/adjust')
def inventory_adjust(item_id: int, body: StockBody, _=Depends(manager_required)):
    try: qty=db.adjust_stock(item_id,body.delta,body.reason)
    except ValueError as e: raise HTTPException(status_code=400,detail=str(e))
    if qty is None: raise HTTPException(status_code=404,detail='Food item not found')
    return {'item_id':item_id,'stock_quantity':qty}


@app.get('/api/tables')
def tables(_=Depends(manager_required)):
    return db.get_tables()


@app.get('/api/orders')
def orders(_=Depends(manager_required)):
    return db.list_orders()


@app.post('/api/customer/session/{table_number}')
def customer_session(table_number: int, request: Request, response: Response):
    session_id=request.cookies.get('restaurant_session') or secrets.token_urlsafe(24)
    result=db.create_customer_session(table_number,session_id)
    if not result: raise HTTPException(status_code=404,detail='Unknown table')
    response.set_cookie('restaurant_session', session_id, httponly=True, samesite='lax', secure=os.getenv('COOKIE_SECURE','0')=='1', max_age=60*60*12)
    return {'session':result,'menu':db.list_menu(include_unavailable=False)}


@app.post('/api/customer/orders/{table_number}')
def customer_order(table_number: int, body: CustomerOrder):
    try:
        order=db.create_order(table_number,[x.model_dump() for x in body.items])
    except ValueError as e:
        raise HTTPException(status_code=409,detail=str(e))
    return order


@app.get('/api/customer/orders/{table_number}')
def customer_orders(table_number: int, request: Request):
    session_id=request.cookies.get('restaurant_session')
    orders=db.customer_orders(table_number,session_id)
    if orders is None: raise HTTPException(status_code=403,detail='Select this table to start a customer session')
    return orders


@app.post('/api/customer/orders/{table_number}/{order_id}/cancel')
def customer_cancel_order(table_number: int, order_id: int, request: Request):
    session_id=request.cookies.get('restaurant_session')
    if not db.get_customer_session(session_id,table_number):
        raise HTTPException(status_code=403,detail='Customer session does not match this table')
    try: return db.cancel_customer_order(order_id,table_number,session_id)
    except ValueError as e: raise HTTPException(status_code=409,detail=str(e))


@app.post('/api/customer/chat/{table_number}')
def customer_chat(table_number: int, body: dict, request: Request):
    """Menu-grounded conversational endpoint. Orders are staged and require confirmation."""
    text = str(body.get('text', '')).strip()
    if not text:
        raise HTTPException(status_code=400, detail='Please enter a message')
    session_id = request.cookies.get('restaurant_session')
    if not db.get_customer_session(session_id, table_number):
        raise HTTPException(status_code=403, detail='Select your table to start a customer session')

    try:
        from restaurant_agent import analyze_customer_turn, default_llm
        menu_items = db.list_menu(include_unavailable=True)
        history = body.get('history', [])
        pending_items = body.get('pending_items', [])
        result = analyze_customer_turn(default_llm(format='json'), text, menu_items,
                                       history=history, pending_items=pending_items)
    except Exception as e:
        raise HTTPException(status_code=503, detail=(
            'The restaurant assistant is temporarily unavailable. Please try again in a moment. '
            f'Diagnostic: {type(e).__name__}: {e}'
        ))

    intent = result['intent']
    attempts_remaining = max(0, 3 - db.get_chat_attempts(session_id))

    if intent == 'unrelated':
        state = db.consume_chat_attempt(session_id, 3)
        message = ("I'm here to help with our restaurant menu and food orders. "
                   "I can't help with unrelated topics. Please ask me about a dish or an order.")
        if state['exhausted']:
            message += ' You have used all 3 order attempts for this table session; please ask restaurant staff for help.'
        else:
            message += f" You have {state['remaining']} of 3 order attempts remaining."
        return {'accepted': False, 'kind': 'unrelated', 'message': message,
                'attempts_remaining': state['remaining']}

    if intent == 'confirm':
        if not isinstance(pending_items, list) or not pending_items:
            return {'accepted': False, 'kind': 'clarify',
                    'message': "I don't have a pending order to confirm yet. Tell me what you'd like to order.",
                    'attempts_remaining': attempts_remaining}
        try:
            # Re-map names to the current live menu; create_order rechecks stock atomically.
            order = db.create_order(table_number, pending_items)
            return {'accepted': True, 'kind': 'confirmed', 'order': order,
                    'message': f"Your order #{order['id']} is confirmed for Table {table_number}. Thank you!",
                    'attempts_remaining': attempts_remaining}
        except ValueError as e:
            state = db.consume_chat_attempt(session_id, 3)
            return {'accepted': False, 'kind': 'stock_error', 'message':
                    f"I couldn't confirm that order because stock changed: {e}. Please choose another available item.",
                    'attempts_remaining': state['remaining']}

    if intent == 'cancel':
        return {'accepted': False, 'kind': 'cancelled_draft',
                'message': 'No problem — I have cleared that proposed order. What would you like instead?',
                'clear_pending': True, 'attempts_remaining': attempts_remaining}

    if intent in ('menu_question', 'recommendation', 'clarify'):
        return {'accepted': False, 'kind': intent, 'message': result['answer'],
                'recommendations': [m['name'] for m in menu_items
                                    if m.get('is_available') and int(m.get('stock_quantity', 0)) > 0][:3]
                                    if intent == 'recommendation' else [],
                'attempts_remaining': attempts_remaining}

    if intent == 'order':
        items = result['items']
        if not items:
            return {'accepted': False, 'kind': 'clarify',
                    'message': 'I want to get this right. Which exact dishes from our menu would you like?',
                    'attempts_remaining': attempts_remaining}
        by_name = {m['name'].casefold(): m for m in menu_items}
        unavailable = []
        total = 0.0
        for item in items:
            menu_item = by_name.get(item['name'].casefold())
            if not menu_item or not menu_item.get('is_available') or int(menu_item.get('stock_quantity', 0)) < item['quantity']:
                available = int(menu_item.get('stock_quantity', 0)) if menu_item else 0
                unavailable.append(f"{item['name']}: requested {item['quantity']}, available {available}")
            else:
                total += float(menu_item.get('price', 0)) * item['quantity']
        if unavailable:
            state = db.consume_chat_attempt(session_id, 3)
            available_names = [m['name'] for m in menu_items
                               if m.get('is_available') and int(m.get('stock_quantity', 0)) > 0][:4]
            return {'accepted': False, 'kind': 'stock_error',
                    'message': 'I can’t reserve that combination right now: ' + '; '.join(unavailable) +
                               '. No items were reserved. Available options include: ' +
                               (', '.join(available_names) if available_names else 'none at the moment') + '.',
                    'suggestions': available_names, 'attempts_remaining': state['remaining']}
        lines = ', '.join(f"{x['quantity']} × {x['name']}" for x in items)
        return {'accepted': False, 'kind': 'draft', 'pending_items': items,
                'message': f"Here's the order I understood: {lines}. Estimated total: ₹{total:.2f}. Would you like me to confirm this order? You can also tell me what you'd like to change.",
                'attempts_remaining': attempts_remaining}

    return {'accepted': False, 'kind': 'clarify',
            'message': 'Could you rephrase that? I can answer menu questions, suggest dishes, or help place an order.',
            'attempts_remaining': attempts_remaining}


@app.get('/health')
def health(): return {'status':'ok'}
