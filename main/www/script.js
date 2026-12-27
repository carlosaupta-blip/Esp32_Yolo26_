document.addEventListener('DOMContentLoaded', () => {
  if (document.getElementById('cam-view')) initCameraPage();
  if (document.getElementById('wifi-form')) initConfigPage();
});

function initCameraPage() {
  const camView = document.getElementById('cam-view');
  const noSignal = document.getElementById('no-signal');
  const btnStream = document.getElementById('btn-stream');
  let streamActive = false;
  let camDebounce = null;

  const overlayCanvas = document.getElementById('overlay-canvas');
  const ctx = overlayCanvas.getContext('2d');

  // El canvas, sus listeners y resizeCanvas() se definen una sola vez mas abajo
  // (antes habia una segunda definicion de resizeCanvas que sobrescribia a esta).

  btnStream.addEventListener('click', () => {
    if (!streamActive) {
      camView.src = `http://${location.hostname}:81/stream`;
      camView.style.display = 'block';
      noSignal.style.display = 'none';
      btnStream.textContent = '⏸ Detener';
      streamActive = true;
      setTimeout(resizeCanvas, 200);
    } else {
      camView.src = '';
      camView.style.display = 'none';
      noSignal.style.display = 'block';
      noSignal.innerHTML = '<span>📷</span>Stream detenido';
      btnStream.textContent = '▶ Iniciar';
      streamActive = false;
      ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }
  });

  document.getElementById('btn-capture').addEventListener('click', async () => {
    try {
      const r = await fetch('/api/capture');
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      const ts = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
      a.href = url;
      a.download = `esp_cam_${ts}.jpg`;
      document.body.appendChild(a);
      a.click();
      setTimeout(() => { URL.revokeObjectURL(url); a.remove(); }, 1000);
    } catch (e) {
      alert('Error capturando foto: ' + e.message);
    }
  });

  const thresholdSlider = document.getElementById('s-threshold');
  const thresholdLabel = document.getElementById('v-threshold');
  thresholdSlider.addEventListener('input', () => {
    thresholdLabel.textContent = thresholdSlider.value;
    clearTimeout(window.thresholdDebounce);
    window.thresholdDebounce = setTimeout(() => {
      fetch('/api/threshold', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ threshold: parseFloat(thresholdSlider.value) })
      });
    }, 200);
  });

  const moondreamThresholdSlider = document.getElementById('s-moondream-threshold');
  const moondreamThresholdLabel = document.getElementById('v-moondream-threshold');
  moondreamThresholdSlider.addEventListener('input', () => {
    moondreamThresholdLabel.textContent = moondreamThresholdSlider.value;
    clearTimeout(window.moondreamThresholdDebounce);
    window.moondreamThresholdDebounce = setTimeout(() => {
      fetch('/api/threshold', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ moondream_threshold: parseFloat(moondreamThresholdSlider.value) })
      });
    }, 200);
  });

  // Cargar los umbrales reales del firmware (p. ej. yolo_threshold arranca en
  // 0.10) para que los sliders no muestren un valor distinto del aplicado.
  function applyThresholdValue(slider, label, value) {
    const min = parseFloat(slider.min);
    const max = parseFloat(slider.max);
    const clamped = Math.min(max, Math.max(min, value));
    slider.value = clamped.toFixed(2);
    label.textContent = clamped.toFixed(2);
  }

  async function loadThresholds() {
    try {
      const r = await fetch('/api/threshold');
      if (!r.ok) return;
      const d = await r.json();
      if (typeof d.threshold === 'number') {
        applyThresholdValue(thresholdSlider, thresholdLabel, d.threshold);
      }
      if (typeof d.moondream_threshold === 'number') {
        applyThresholdValue(moondreamThresholdSlider, moondreamThresholdLabel, d.moondream_threshold);
      }
    } catch (e) { /* silencioso */ }
  }

  loadThresholds();

  const panelToggle = document.getElementById('cam-panel-toggle');
  const panel = document.getElementById('cam-panel');
  const panelClose = document.getElementById('panel-close');
  panelToggle.addEventListener('click', () => panel.classList.toggle('open'));
  panelClose.addEventListener('click', () => panel.classList.remove('open'));

  document.querySelectorAll('[data-cam]').forEach(el => {
    const eventType = el.type === 'range' ? 'input' : 'change';
    el.addEventListener(eventType, () => updateCam(el.dataset.cam, el));
  });

  async function updateCam(name, el) {
    const valEl = document.getElementById('v-' + name);
    if (valEl) {
      valEl.textContent = el.type === 'checkbox' ? (el.checked ? '✓' : '✗') : el.value + (name === 'flash_intensity' ? '%' : '');
    }
    clearTimeout(camDebounce);
    camDebounce = setTimeout(async () => {
      const val = el.type === 'checkbox' ? (el.checked ? 1 : 0) : parseInt(el.value);
      try {
        const r = await fetch('/api/camera', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ [name]: val })
        });
        if (!r.ok) console.warn('Error en /api/camera', r.status);
      } catch (e) {
        console.warn('cam ctrl error:', e);
      }
    }, 150);
  }

  async function updateMetrics() {
    try {
      const r = await fetch('/api/metrics');
      if (!r.ok) return;
      const d = await r.json();
      document.getElementById('m-ram').textContent = d.free_heap_kb + ' KB';
      document.getElementById('m-psram').textContent = d.free_psram_kb + ' KB';
      document.getElementById('m-mode').textContent = d.wifi_mode;
      document.getElementById('m-ip').textContent = d.ip_addr;
      document.getElementById('m-clients').textContent = d.ws_clients;
      const s = d.uptime_s;
      const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
      document.getElementById('m-up').textContent =
        `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}:${sec.toString().padStart(2, '0')}`;
    } catch (e) { /* silencioso */ }
  }

  updateMetrics();
  setInterval(updateMetrics, 3000);

  // ---- Estado del servidor externo (Moondream2) en el HUD ----
  async function updateServerStatus() {
    const wrap = document.getElementById('m-server');
    const text = document.getElementById('server-status-text');
    if (!wrap || !text) return;
    try {
      const r = await fetch('/api/server');
      if (!r.ok) return;
      const d = await r.json();
      const connected = !!d.connected;
      wrap.classList.toggle('connected', connected);
      text.textContent = connected ? 'Conectado' : 'Desconectado';
      wrap.title = d.configured
        ? `${d.use_tls ? 'https' : 'http'}://${d.host}:${d.port}`
        : 'Servidor externo no configurado';
    } catch (e) { /* silencioso */ }
  }

  updateServerStatus();
  setInterval(updateServerStatus, 3000);

  // ---- Polling de detecciones ----
  let currentVideoWidth = 640;
let currentVideoHeight = 480;

// 1. Redimensionar y posicionar el Canvas exactamente sobre el video real [cite: 366]
function resizeCanvas() {
  const rect = camView.getBoundingClientRect();
  
  // 🟢 SOLUCIÓN DE ANCLAJE: Forzamos al contenedor padre a ser el marco de referencia
  if (camView.parentElement) {
    camView.parentElement.style.position = 'relative';
    camView.parentElement.style.display = 'inline-block'; // Se encoge para abrazar exactamente la imagen
  }
  
  // Ajustamos la resolución de dibujo interno del canvas para mapear 1:1 con el tamaño mostrado [cite: 366]
  overlayCanvas.width = rect.width;
  overlayCanvas.height = rect.height;
  
  // Posicionamos el canvas en el origen exacto (0,0) del contenedor relativo [cite: 366]
  overlayCanvas.style.position = 'absolute';
  overlayCanvas.style.left = '0px';
  overlayCanvas.style.top = '0px';
  overlayCanvas.style.width = '100%';
  overlayCanvas.style.height = '100%';
  
  // 🟢 SÚPER IMPORTANTE: Evita que el canvas intercepte clics (permite pulsar botones detrás de él)
  overlayCanvas.style.pointerEvents = 'none'; 
  
  console.log('📐 Canvas alineado y redimensionado perfectamente:', rect.width, 'x', rect.height);
}

  window.addEventListener('resize', resizeCanvas);
camView.addEventListener('load', () => {
  console.log('🖼️ Imagen cargada');
  resizeCanvas();
});

// 2. Polling de detecciones con compensación de relación de aspecto (Letterbox/Pillarbox)
// --- Moondream2: emparejamiento con la detección que disparó el envío ---
function bboxIoU(a, b) {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const iw = Math.max(0, x2 - x1);
  const ih = Math.max(0, y2 - y1);
  const inter = iw * ih;
  const uni = a.w * a.h + b.w * b.h - inter;
  return uni > 0 ? inter / uni : 0;
}

function findMoondreamMatch(md, dets, origWidth, origHeight) {
  if (md.orig_width && md.orig_width !== origWidth) return null;
  if (md.orig_height && md.orig_height !== origHeight) return null;
  const ref = { x: md.x, y: md.y, w: md.w, h: md.h };
  let best = null;
  let bestIoU = 0;
  for (const det of dets) {
    const iou = bboxIoU(ref, det);
    if (iou > bestIoU) {
      bestIoU = iou;
      best = det;
    }
  }
  // Si el objeto salió de pantalla (o ya no se detecta), ninguna caja
  // coincide y el texto deja de dibujarse.
  return bestIoU >= 0.2 ? best : null;
}

function wrapCanvasText(text, maxWidth) {
  const words = String(text).split(/\s+/).filter(Boolean);
  const lines = [];
  let line = '';
  for (let word of words) {
    while (ctx.measureText(word).width > maxWidth && word.length > 1) {
      let cut = word.length - 1;
      while (cut > 1 && ctx.measureText(word.slice(0, cut)).width > maxWidth) cut--;
      if (line) {
        lines.push(line);
        line = '';
      }
      lines.push(word.slice(0, cut));
      word = word.slice(cut);
    }
    const candidate = line ? line + ' ' + word : word;
    if (ctx.measureText(candidate).width <= maxWidth) {
      line = candidate;
    } else {
      if (line) lines.push(line);
      line = word;
    }
  }
  if (line) lines.push(line);
  return lines.length ? lines : [''];
}

function drawMoondreamAnswer(answer, box) {
  const pad = 6;
  const lineHeight = 16;
  const margin = 8;
  const canvasW = overlayCanvas.width;
  const canvasH = overlayCanvas.height;

  ctx.font = 'bold 12px sans-serif';
  const maxTextWidth = Math.max(60, Math.min(canvasW - 2 * margin - 2 * pad,
                                             Math.max(box.w, 220)));
  const lines = wrapCanvasText(answer, maxTextWidth);
  const textWidth = Math.max(...lines.map(l => ctx.measureText(l).width));
  const bgW = Math.min(canvasW - 2 * margin, textWidth + 2 * pad);
  const bgH = lines.length * lineHeight + 2 * pad;

  const bx = Math.max(margin, Math.min(box.x, canvasW - margin - bgW));
  let by = box.y + box.h + 4;
  if (by + bgH > canvasH - margin) {
    const above = box.y - 4 - bgH;
    by = above >= margin ? above : Math.max(margin, canvasH - margin - bgH);
  }

  ctx.fillStyle = 'rgba(0, 0, 0, 0.78)';
  ctx.fillRect(bx, by, bgW, bgH);
  ctx.strokeStyle = '#00ff00';
  ctx.lineWidth = 1;
  ctx.strokeRect(bx + 0.5, by + 0.5, bgW - 1, bgH - 1);

  ctx.fillStyle = '#ffffff';
  ctx.textBaseline = 'top';
  lines.forEach((line, i) => {
    ctx.fillText(line, bx + pad, by + pad + i * lineHeight);
  });
  ctx.textBaseline = 'alphabetic';
}

async function fetchAndDrawDetections() {
  if (!streamActive) {
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    return;
  }
  try {
    const [response, mdResponse] = await Promise.all([
      fetch('/api/detections'),
      fetch('/api/moondream').catch(() => null)
    ]);
    if (!response.ok) return;
    const data = await response.json();
    let md = null;
    if (mdResponse && mdResponse.ok) {
      try { md = await mdResponse.json(); } catch (_) { md = null; }
    }
    const dets = data.detections || [];
    
    // Actualizar resoluciones del modelo dinámicamente según el JSON [cite: 381]
    const origWidth = data.orig_width || 640;
    const origHeight = data.orig_height || 480;

    // Si la resolución cambió, reajustamos el lienzo
    if (origWidth !== currentVideoWidth || origHeight !== currentVideoHeight) {
      currentVideoWidth = origWidth;
      currentVideoHeight = origHeight;
      resizeCanvas();
    }
    
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    if (dets.length === 0) {
      return;
    }

    const imgRect = camView.getBoundingClientRect();
    const containerWidth = imgRect.width;
    const containerHeight = imgRect.height;

    // --- CÁLCULO DE COMPENSACIÓN DE ASPECT RATIO (Mapeo Inteligente) ---
    const imgRatio = origWidth / origHeight;
    const containerRatio = containerWidth / containerHeight;
    
    let renderWidth, renderHeight;
    let offsetX = 0;
    let offsetY = 0;

    if (containerRatio > imgRatio) {
      // Caso Pillarbox: Barras negras a la izquierda y derecha
      renderHeight = containerHeight;
      renderWidth = renderHeight * imgRatio;
      offsetX = (containerWidth - renderWidth) / 2;
    } else {
      // Caso Letterbox: Barras negras arriba y abajo
      renderWidth = containerWidth;
      renderHeight = renderWidth / imgRatio;
      offsetY = (containerHeight - renderHeight) / 2;
    }

    // Escalas calculadas sobre la imagen real proyectada (sin las barras negras)
    const scaleX = renderWidth / origWidth;
    const scaleY = renderHeight / origHeight;

    const toScreen = (det) => ({
      // Sumamos los offsets para saltar las barras negras y centrar la caja [cite: 381]
      x: offsetX + (det.x * scaleX),
      y: offsetY + (det.y * scaleY),
      w: det.w * scaleX,
      h: det.h * scaleY,
    });

    // Dibujar cada detección proyectada
    dets.forEach(det => {
      const { x, y, w, h } = toScreen(det);

      if (w <= 0 || h <= 0 || isNaN(w) || isNaN(h)) {
        return;
      }

      // 1. Dibujar Bounding Box [cite: 381]
      ctx.strokeStyle = '#00ff00'; // Verde brillante
      ctx.lineWidth = 3;
      ctx.strokeRect(x, y, w, h);

      // 2. Dibujar Etiqueta con Score [cite: 381]
      const scorePercent = (det.score * 100).toFixed(0);
      const labelText = `Rostro: ${scorePercent}%`;
      
      ctx.font = 'bold 12px sans-serif';
      const textWidth = ctx.measureText(labelText).width;
      const labelHeight = 18;

      // Fondo de la etiqueta [cite: 381]
      ctx.fillStyle = 'rgba(0, 255, 0, 0.8)';
      ctx.fillRect(x - 1.5, y - labelHeight, textWidth + 10, labelHeight);

      // Texto de la etiqueta [cite: 381]
      ctx.fillStyle = '#000000';
      ctx.fillText(labelText, x + 3, y - 5);
    });

    // Respuesta `answer` de Moondream2 junto a la caja que disparó el envío.
    // Se redibuja en cada sondeo tras el clearRect: si no hay detecciones o el
    // objeto salió de pantalla no hay caja que coincida y el texto desaparece.
    if (md && md.valid && md.answer && String(md.answer).trim()) {
      const match = findMoondreamMatch(md, dets, origWidth, origHeight);
      if (match) {
        const box = toScreen(match);
        if (box.w > 0 && box.h > 0 && !isNaN(box.w) && !isNaN(box.h)) {
          drawMoondreamAnswer(String(md.answer).trim(), box);
        }
      }
    }

  } catch (e) {
    console.error('❌ Error en fetchAndDrawDetections:', e);
  }
}

  setInterval(fetchAndDrawDetections, 500);
}

function initConfigPage() {
  const useDhcp = document.getElementById('use-dhcp');
  const form = document.getElementById('wifi-form');
  const statusMsg = document.getElementById('status-msg');

  function toggleStaticIP() {
    const sec = document.getElementById('static-ip-section');
    useDhcp.checked ? sec.classList.remove('visible') : sec.classList.add('visible');
  }

  useDhcp.addEventListener('change', toggleStaticIP);
  form.addEventListener('submit', saveWifi);
  toggleStaticIP();

  function parseIP(str) {
    return (str || '0.0.0.0').split('.').map(Number);
  }

  async function saveWifi(e) {
    e.preventDefault();
    const payload = {
      ssid: document.getElementById('ssid').value.trim(),
      password: document.getElementById('password').value,
      use_dhcp: useDhcp.checked,
      static_ip: parseIP(document.getElementById('static-ip').value),
      static_gw: parseIP(document.getElementById('static-gw').value),
      static_nm: parseIP(document.getElementById('static-nm').value),
    };

    statusMsg.style.display = 'block';
    statusMsg.className = '';
    statusMsg.textContent = 'Guardando...';

    try {
      const r = await fetch('/api/wifi', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
      if (r.ok) {
        statusMsg.className = 'ok';
        statusMsg.textContent = '✓ Guardado! Puedes reiniciar manualmente el equipo.';
      } else {
        throw new Error('HTTP ' + r.status);
      }
    } catch (err) {
      statusMsg.className = 'err';
      statusMsg.textContent = '✗ Error: ' + err.message;
    }
  }

  // ---- Servidor externo (Moondream2) ----
  const serverForm = document.getElementById('server-form');
  const serverHost = document.getElementById('server-host');
  const serverPort = document.getElementById('server-port');
  const serverTls = document.getElementById('server-tls');
  const serverStatusMsg = document.getElementById('server-status-msg');

  function showServerMsg(ok, text) {
    if (!serverStatusMsg) return;
    serverStatusMsg.style.display = 'block';
    serverStatusMsg.className = ok ? 'ok' : 'err';
    serverStatusMsg.textContent = text;
  }

  async function loadServerConfig() {
    if (!serverHost || !serverPort || !serverTls) return;
    try {
      const r = await fetch('/api/server');
      if (!r.ok) return;
      const d = await r.json();
      serverHost.value = d.host || '';
      serverPort.value = d.port || 8000;
      serverTls.checked = !!d.use_tls;
    } catch (err) { /* silencioso */ }
  }

  async function saveServer(e) {
    e.preventDefault();
    if (!serverForm) return;
    const host = serverHost.value.trim();
    const portStr = serverPort.value.trim();
    if (!host) {
      showServerMsg(false, '✗ Error: el host no puede estar vacío');
      return;
    }
    if (!/^\d+$/.test(portStr) || parseInt(portStr, 10) < 1 || parseInt(portStr, 10) > 65535) {
      showServerMsg(false, '✗ Error: el puerto debe estar entre 1 y 65535');
      return;
    }

    if (serverStatusMsg) {
      serverStatusMsg.style.display = 'block';
      serverStatusMsg.className = '';
      serverStatusMsg.textContent = 'Guardando...';
    }
    try {
      const r = await fetch('/api/server', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ host, port: parseInt(portStr, 10), use_tls: serverTls.checked })
      });
      if (!r.ok) {
        let msg = 'HTTP ' + r.status;
        try {
          const err = await r.json();
          if (err && err.error) msg = err.error;
        } catch (_) { /* respuesta no JSON */ }
        throw new Error(msg);
      }
      showServerMsg(true, '✓ Guardado. Comprobando conexión con el servidor...');
    } catch (err) {
      showServerMsg(false, '✗ Error: ' + err.message);
    }
  }

  if (serverForm) {
    serverForm.addEventListener('submit', saveServer);
    loadServerConfig();
  }
}