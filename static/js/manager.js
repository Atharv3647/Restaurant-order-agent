// ===== Helpers =====
const $ = (id) => document.getElementById(id);

let menuCache = []; // latest menu, shared by the menu and inventory views

async function api(url, options = {}) {
  // For file uploads (FormData) the browser must set Content-Type itself
  const isUpload = options.body instanceof FormData;
  const response = await fetch(url, {
    ...options,
    headers: {
      ...(isUpload ? {} : { 'Content-Type': 'application/json' }),
      ...options.headers,
    },
  });

  if (response.status === 401) {
    location.href = '/login';
    throw new Error('Please sign in again');
  }

  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || 'Request failed');
  return data;
}

// Makes text safe to place inside HTML
function esc(value) {
  const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
  return String(value ?? '').replace(/[&<>"']/g, (char) => entities[char]);
}

const money = (value) => '₹' + Number(value || 0).toFixed(2);
const empty = (message) => `<div class="empty">${message}</div>`;
const pill = (text, style = '') => `<span class="pill ${style}">${text}</span>`;
const isLowStock = (item) => item.stock_quantity <= item.low_stock_threshold;
const orderItems = (order) =>
  order.items.map((i) => `${esc(i.item_name)} × ${i.quantity}`).join('<br>');

function table(headers, rows) {
  if (!rows.length) return empty('Nothing to show yet.');

  return `
    <div style="overflow: auto">
      <table class="data-table">
        <thead><tr>${headers.map((h) => `<th>${h}</th>`).join('')}</tr></thead>
        <tbody>${rows.join('')}</tbody>
      </table>
    </div>`;
}

// Fills an overview box and drops its "loading" style
function fillBox(id, html) {
  $(id).classList.remove('empty');
  $(id).innerHTML = html;
}

// ===== Loading data =====
async function loadMenu() {
  menuCache = await api('/api/menu');

  const rows = menuCache.map((item) => `
    <tr>
      <td>
        <div class="food-name">
          <img src="${esc(item.image_path || '')}" onerror="this.style.visibility='hidden'" alt="">
          <span>${esc(item.name)}<small class="food-category">${esc(item.category)}</small></span>
        </div>
      </td>
      <td>${item.stock_quantity}</td>
      <td>${money(item.price)}</td>
      <td>${isLowStock(item) ? pill('Low stock', 'warn') : pill('In stock')}</td>
      <td>${item.is_available ? pill('Available') : pill('Disabled', 'off')}</td>
      <td>
        <div class="row-actions">
          <button class="secondary" onclick="editItem(${item.id})">Edit</button>
          <button class="secondary" onclick="deleteItem(${item.id})">Delete</button>
        </div>
      </td>
    </tr>`);

  $('menu-list').innerHTML = table(
    ['Food item', 'Servings', 'Price', 'Stock', 'Menu status', 'Actions'], rows);
  $('stat-items').textContent = menuCache.length;
}

async function loadInventory() {
  const alerts = await api('/api/inventory/alerts');
  $('stat-alerts').textContent = alerts.length;

  const alertLines = alerts.map((item) => `
    <p><strong>${esc(item.name)}</strong>: ${item.stock_quantity} serving(s) left
      ${pill(`Alert at ${item.low_stock_threshold}`, 'warn')}</p>`);
  fillBox('overview-alerts',
    alerts.length ? alertLines.join('') : empty('Nothing is running low.'));

  const rows = menuCache.map((item) => `
    <tr>
      <td>${esc(item.name)}</td>
      <td>${item.stock_quantity}</td>
      <td>${item.low_stock_threshold}</td>
      <td>${isLowStock(item) ? pill('Needs attention', 'warn') : pill('Healthy')}</td>
      <td><button class="secondary" onclick="adjustStock(${item.id})">Adjust stock</button></td>
    </tr>`);

  $('inventory-list').innerHTML = table(
    ['Food item', 'Available servings', 'Alert threshold', 'Status', 'Action'], rows);
}

async function loadOrders() {
  const orders = await api('/api/orders');
  const active = orders.filter((o) => !['served', 'cancelled'].includes(o.status));
  $('stat-orders').textContent = active.length;

  const allRows = orders.map((o) => `
    <tr>
      <td>#${o.id}</td>
      <td>Table ${o.table_number}</td>
      <td>${orderItems(o)}</td>
      <td>${money(o.total_amount)}</td>
      <td>${pill(esc(o.status))}</td>
      <td>${new Date(o.created_at + 'Z').toLocaleString()}</td>
    </tr>`);
  $('orders-list').innerHTML = table(
    ['Order', 'Table', 'Items', 'Total', 'Status', 'Created'], allRows);

  // Overview shows the first five orders returned by the server
  const recentRows = orders.slice(0, 5).map((o) => `
    <tr>
      <td>#${o.id}</td>
      <td>${o.table_number}</td>
      <td>${orderItems(o)}</td>
      <td>${money(o.total_amount)}</td>
      <td>${pill(esc(o.status))}</td>
    </tr>`);
  fillBox('recent-orders', recentRows.length
    ? table(['Order', 'Table', 'Items', 'Total', 'Status'], recentRows)
    : empty('No orders have been placed yet.'));
}

async function loadTables() {
  const tables = await api('/api/tables');
  $('stat-tables').textContent = tables.length;

  $('tables-list').innerHTML = tables.map((t) => `
    <div class="table-card">
      <strong>Table ${t.table_number}</strong>
      <span>Capacity: ${t.capacity}</span>
      <p>${pill(esc(t.status), t.status === 'available' ? '' : 'warn')}</p>
    </div>`).join('');
}

async function refresh() {
  try {
    await loadMenu(); // first, because inventory uses menuCache
    await Promise.all([loadInventory(), loadOrders(), loadTables()]);
  } catch (error) {
    console.error(error);
  }
}

// ===== Navigation =====
function show(view) {
  document.querySelectorAll('.view').forEach((el) => el.classList.toggle('hidden', el.id !== view));
  document.querySelectorAll('.tab').forEach((el) => el.classList.toggle('active', el.dataset.view === view));
}

document.querySelectorAll('.tab').forEach((b) => { b.onclick = () => show(b.dataset.view); });
document.querySelectorAll('[data-go]').forEach((b) => { b.onclick = () => show(b.dataset.go); });

// ===== Add / edit food item =====
function openForm(item) {
  const form = $('item-form');
  form.reset();
  form.elements.id.value = item?.id || '';
  $('form-title').textContent = item ? 'Edit food item' : 'Add food item';

  if (item) {
    for (const key of ['name', 'category', 'description', 'stock_quantity', 'price', 'low_stock_threshold']) {
      form.elements[key].value = item[key];
    }
  }
  form.elements.is_available.checked = item ? Boolean(item.is_available) : true;

  $('form-error').textContent = '';
  $('item-dialog').showModal();
}

async function saveItem(event) {
  event.preventDefault();
  const form = event.target;
  const fields = form.elements;
  const id = fields.id.value;
  const saveButton = form.querySelector('[type="submit"]');

  const body = {
    name: fields.name.value,
    category: fields.category.value,
    description: fields.description.value,
    stock_quantity: Number(fields.stock_quantity.value),
    price: Number(fields.price.value),
    low_stock_threshold: Number(fields.low_stock_threshold.value),
    is_available: fields.is_available.checked,
  };

  // Prevent double clicks from saving twice
  saveButton.disabled = true;
  saveButton.textContent = 'Saving…';

  try {
    const saved = await api(id ? `/api/menu/${id}` : '/api/menu', {
      method: id ? 'PUT' : 'POST',
      body: JSON.stringify(body),
    });
    // If the photo upload fails, saving again updates this item instead of adding a copy
    fields.id.value = saved.id;

    const file = fields.image.files[0];
    if (file) {
      const upload = new FormData();
      upload.append('image', file);
      await api(`/api/menu/${saved.id}/image`, { method: 'POST', body: upload });
    }

    $('item-dialog').close();
    await refresh();
  } catch (error) {
    $('form-error').textContent = error.message;
  } finally {
    saveButton.disabled = false;
    saveButton.textContent = 'Save item';
  }
}

// ===== Row actions (called from the table buttons) =====
window.editItem = (id) => openForm(menuCache.find((item) => item.id === id));

window.deleteItem = async (id) => {
  if (!confirm('Delete this food item? Items used in previous orders will be archived.')) return;
  try {
    await api(`/api/menu/${id}`, { method: 'DELETE' });
    await refresh();
  } catch (error) {
    alert(error.message);
  }
};

window.adjustStock = async (id) => {
  const answer = prompt('How many servings to add? Use a minus sign to remove (e.g. -2).', '5');
  if (answer === null) return; // cancelled

  const delta = Number(answer);
  if (!Number.isInteger(delta) || delta === 0) {
    alert('Please enter a whole number other than 0.');
    return;
  }

  try {
    await api(`/api/inventory/${id}/adjust`, {
      method: 'POST',
      body: JSON.stringify({ delta, reason: 'manager dashboard adjustment' }),
    });
    await refresh();
  } catch (error) {
    alert(error.message);
  }
};

// ===== Buttons =====
$('add-item').onclick = () => openForm();
$('close-dialog').onclick = $('cancel-dialog').onclick = () => $('item-dialog').close();
$('item-form').onsubmit = saveItem;
$('refresh-inventory').onclick = refresh;
$('refresh-orders').onclick = async () => {
  try {
    await loadOrders();
  } catch (error) {
    alert(error.message);
  }
};
$('logout').onclick = async () => {
  try {
    await api('/api/auth/logout', { method: 'POST' });
    location.href = '/login';
  } catch (error) {
    alert(error.message);
  }
};

// ===== Start =====
(async () => {
  try {
    await api('/api/auth/me');
    await refresh();
    // Refresh every 10 seconds while the page is visible
    setInterval(() => { if (!document.hidden) refresh(); }, 10000);
  } catch {
    location.href = '/login';
  }
})();

$('clock').textContent = new Date().toLocaleDateString();