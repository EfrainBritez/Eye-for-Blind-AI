"use strict";
/* Cliente web: captura la cámara, envía JPEG por WebSocket y muestra la profundidad.
   Un solo frame en vuelo; el siguiente sale cuando llega la respuesta (o «descartado»)
   y ya pasó 1/FPS objetivo. Sin dependencias externas. */

const $ = (id) => document.getElementById(id);
const el = {
  video: $("video"), imgOrig: $("img-original"), imgProf: $("img-profundidad"), lienzo: $("lienzo"),
  btnIniciar: $("btn-iniciar"), btnPausa: $("btn-pausa"), chkVivo: $("chk-vivo"),
  estadoWs: $("estado-ws"), avisoPesos: $("aviso-pesos"), avisoError: $("aviso-error"),
  escena: $("escena"), etiquetaIzq: $("etiqueta-izq"),
  cFps: $("c-fps"), cCamara: $("c-camara"), cCaptura: $("c-captura"), cEnvio: $("c-envio"),
  cCalidad: $("c-calidad"), cColormap: $("c-colormap"), cEma: $("c-ema"), cInput: $("c-input"),
};

const TIMEOUT_MS = 5000;
const MAGIC_FRAME = [0x44, 0x41, 0x46, 0x31]; // "DAF1"
const MAGIC_RES = [0x44, 0x41, 0x52, 0x31];   // "DAR1"

const est = {
  ws: null, reconectarEn: 1000, stream: null, iniciado: false, pausado: false, oculta: false,
  idSig: 1, enVuelo: null, ultimoEnvio: 0, timeoutId: null, enviados: new Map(),
  descartados: 0, perdidos: 0, bytesSub: 0, bytesBaj: 0, ventanaSub: 0, ventanaBaj: 0,
  e2e: [], desg: [], fpsEma: 0, ultimaMuestra: 0, urlsActuales: [], wakeLock: null, config: null,
  conectadoUnaVez: false,
};

/* ---------- utilidades ---------- */
function mostrarError(txt) {
  el.avisoError.textContent = txt;
  el.avisoError.hidden = !txt;
}
function percentil(arr, p) {
  if (!arr.length) return NaN;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
}
function media(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : NaN; }
function f0(v) { return Number.isFinite(v) ? v.toFixed(0) : "-"; }

/* ---------- WebSocket ---------- */
function urlWs() { return (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws"; }

function ponerEstado(clase, txt) {
  el.estadoWs.className = "estado " + clase;
  el.estadoWs.textContent = txt;
}

function conectar() {
  ponerEstado("conectando", "conectando...");
  let ws;
  try { ws = new WebSocket(urlWs()); } catch (e) { programarReconexion(); return; }
  ws.binaryType = "arraybuffer";
  est.ws = ws;
  ws.onopen = () => {
    ponerEstado("conectado", "conectado");
    est.reconectarEn = 1000;
    est.conectadoUnaVez = true;
    if (est.iniciado) mostrarError("");
  };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") manejarTexto(JSON.parse(ev.data));
    else manejarResultado(ev.data, performance.now());
  };
  ws.onclose = () => {
    if (est.ws !== ws) return;
    est.ws = null;
    liberarEnVuelo(false);
    ponerEstado("desconectado", "reconectando...");
    programarReconexion();
  };
  ws.onerror = () => { /* onclose se encarga */ };
}

function programarReconexion() {
  setTimeout(conectar, est.reconectarEn);
  est.reconectarEn = Math.min(est.reconectarEn * 1.6, 5000);
}

function manejarTexto(m) {
  if (m.tipo === "hola") {
    el.avisoPesos.hidden = !m.pesos_aleatorios;
    $("dispositivo").textContent = m.dispositivo ? "Servidor: " + m.dispositivo : "";
    aplicarConfigServidor(m.config);
  } else if (m.tipo === "config_ok") {
    aplicarConfigServidor(m.config);
  } else if (m.tipo === "descartado") {
    est.descartados++;
    const e = est.enviados.get(m.id);
    if (e) { URL.revokeObjectURL(e.url); est.enviados.delete(m.id); }
    if (est.enVuelo === m.id) liberarEnVuelo(false);
    actualizarMetricas();
  } else if (m.tipo === "ocupado") {
    mostrarError("El servidor ya tiene el máximo de clientes conectados. Reintentando...");
  } else if (m.tipo === "error") {
    mostrarError("Servidor: " + m.msg);
    if (m.id !== undefined && est.enVuelo === m.id) liberarEnVuelo(false);
  }
}

function aplicarConfigServidor(c) {
  if (!c) return;
  est.config = c;
  if (c.colormap) el.cColormap.value = c.colormap;
  if (c.ema !== undefined) { el.cEma.value = c.ema; $("v-ema").textContent = Number(c.ema).toFixed(2); }
  if (c.input_size !== undefined) {
    if (![...el.cInput.options].some((o) => o.value === String(c.input_size))) {
      el.cInput.add(new Option(String(c.input_size), String(c.input_size)));
    }
    el.cInput.value = String(c.input_size);
  }
}

function enviarConfig(extra) {
  if (est.ws && est.ws.readyState === WebSocket.OPEN) est.ws.send(JSON.stringify({ tipo: "config", ...extra }));
}

/* ---------- envío de frames ---------- */
function liberarEnVuelo(perdido) {
  clearTimeout(est.timeoutId);
  if (perdido && est.enVuelo !== null) {
    est.perdidos++;
    const e = est.enviados.get(est.enVuelo);
    if (e) { URL.revokeObjectURL(e.url); est.enviados.delete(est.enVuelo); }
  }
  est.enVuelo = null;
}

function puedeEnviar(ahora) {
  return est.iniciado && !est.pausado && !est.oculta && est.stream && est.enVuelo === null &&
    est.ws && est.ws.readyState === WebSocket.OPEN && el.video.videoWidth > 0 &&
    ahora - est.ultimoEnvio >= 1000 / Number(el.cFps.value);
}

let ocupado = false;
async function bucle() {
  const ahora = performance.now();
  if (!ocupado && puedeEnviar(ahora)) {
    ocupado = true;
    try { await capturarYEnviar(); } catch (e) { console.error(e); } finally { ocupado = false; }
  }
  setTimeout(bucle, 4); // sondeo fino: con 15 ms no se llegaba a 30 FPS
}

function aBlob(canvas, calidad) {
  return new Promise((res) => canvas.toBlob(res, "image/jpeg", calidad));
}

async function capturarYEnviar() {
  const vw = el.video.videoWidth, vh = el.video.videoHeight; // se leen cada frame (rotación)
  const lado = Number(el.cEnvio.value);
  const k = Math.min(1, lado / Math.max(vw, vh));
  const w = Math.max(2, Math.round(vw * k)), h = Math.max(2, Math.round(vh * k));
  if (el.lienzo.width !== w || el.lienzo.height !== h) { el.lienzo.width = w; el.lienzo.height = h; }
  const tCaptura = performance.now();
  est.ultimoEnvio = tCaptura;
  el.lienzo.getContext("2d").drawImage(el.video, 0, 0, w, h);
  const blob = await aBlob(el.lienzo, Number(el.cCalidad.value) / 100);
  if (!blob) return;
  const tCodif = performance.now() - tCaptura;
  const jpeg = await blob.arrayBuffer();
  const ws = est.ws;
  if (!ws || ws.readyState !== WebSocket.OPEN) return;
  const id = est.idSig++;
  const buf = new ArrayBuffer(16 + jpeg.byteLength);
  const dv = new DataView(buf);
  MAGIC_FRAME.forEach((b, i) => dv.setUint8(i, b));
  dv.setUint32(4, id, true);
  dv.setFloat64(8, tCaptura, true);
  new Uint8Array(buf, 16).set(new Uint8Array(jpeg));
  est.enviados.set(id, { url: URL.createObjectURL(blob), tCaptura, tCodif });
  est.enVuelo = id;
  est.timeoutId = setTimeout(() => { if (est.enVuelo === id) { liberarEnVuelo(true); actualizarMetricas(); } }, TIMEOUT_MS);
  est.bytesSub += buf.byteLength; est.ventanaSub += buf.byteLength;
  ws.send(buf);
}

/* ---------- recepción ---------- */
function manejarResultado(buf, tLlegada) {
  est.bytesBaj += buf.byteLength; est.ventanaBaj += buf.byteLength;
  const dv = new DataView(buf);
  for (let i = 0; i < 4; i++) if (dv.getUint8(i) !== MAGIC_RES[i]) return;
  const id = dv.getUint32(4, true);
  const lenJson = dv.getUint32(16, true);
  let m;
  try { m = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, lenJson))); } catch (e) { return; }
  const jpeg = new Blob([new Uint8Array(buf, 20 + lenJson)], { type: "image/jpeg" });
  const enviado = est.enviados.get(id);
  if (est.enVuelo === id) liberarEnVuelo(false);
  if (!enviado) return; // respuesta tardía de un frame ya dado por perdido
  est.enviados.delete(id);
  if (m.pesos_aleatorios !== undefined) el.avisoPesos.hidden = !m.pesos_aleatorios;
  est.descartados = Math.max(est.descartados, m.descartados || 0);
  mostrar(enviado, jpeg, m, tLlegada);
}

async function mostrar(enviado, jpegProf, m, tLlegada) {
  const urlProf = URL.createObjectURL(jpegProf);
  try {
    const a = new Image(), b = new Image();
    a.src = urlProf; b.src = enviado.url;
    await Promise.all([a.decode(), b.decode()]);
    el.imgProf.src = urlProf;
    el.imgOrig.src = enviado.url;
    el.imgOrig.hidden = el.chkVivo.checked;
    el.video.classList.toggle("tapado", !el.chkVivo.checked);
  } catch (e) {
    URL.revokeObjectURL(urlProf); URL.revokeObjectURL(enviado.url);
    return;
  }
  const tMostrado = performance.now();
  // Se liberan las URL anteriores (ya no se usan)
  est.urlsActuales.forEach((u) => URL.revokeObjectURL(u));
  est.urlsActuales = [urlProf, enviado.url];

  const e2e = tMostrado - enviado.tCaptura;
  const rtt = tLlegada - enviado.tCaptura - enviado.tCodif;
  est.e2e.push(e2e); if (est.e2e.length > 100) est.e2e.shift();
  est.desg.push({
    codif: enviado.tCodif, red: Math.max(0, rtt - m.servidor_total), cola: m.cola, decod: m.decod,
    pre: m.pre, inf: m.inf, post: m.post, cod: m.cod, render: tMostrado - tLlegada,
  });
  if (est.desg.length > 20) est.desg.shift();
  if (est.ultimaMuestra) {
    const inst = 1000 / Math.max(1, tMostrado - est.ultimaMuestra);
    est.fpsEma = est.fpsEma ? 0.8 * est.fpsEma + 0.2 * inst : inst;
  }
  est.ultimaMuestra = tMostrado;
  est.ultimaE2E = e2e;
  actualizarMetricas();
}

/* ---------- métricas ---------- */
const NOMBRES_DESG = [
  ["codif", "codif. cel."], ["red", "red+WS"], ["cola", "cola"], ["decod", "decod."],
  ["pre", "pre"], ["inf", "inferencia"], ["post", "post"], ["cod", "cod. JPEG"], ["render", "render"],
];
function actualizarMetricas() {
  $("m-fps").textContent = est.fpsEma ? est.fpsEma.toFixed(1) : "-";
  $("m-e2e").textContent = f0(est.ultimaE2E);
  $("m-p50").textContent = f0(percentil(est.e2e, 50));
  $("m-p95").textContent = f0(percentil(est.e2e, 95));
  $("desglose").innerHTML = NOMBRES_DESG.map(([k, n]) =>
    `<span>${n}: <b>${f0(media(est.desg.map((d) => d[k])))}</b> ms</span>`).join("");
  $("m-subida-t").textContent = (est.bytesSub / 1024).toFixed(0);
  $("m-bajada-t").textContent = (est.bytesBaj / 1024).toFixed(0);
  $("m-desc").textContent = est.descartados;
  $("m-perd").textContent = est.perdidos;
}
setInterval(() => {
  $("m-subida").textContent = (est.ventanaSub / 1024).toFixed(0);
  $("m-bajada").textContent = (est.ventanaBaj / 1024).toFixed(0);
  est.ventanaSub = est.ventanaBaj = 0;
  if (est.ultimaMuestra && performance.now() - est.ultimaMuestra > 3000) { est.fpsEma = 0; actualizarMetricas(); }
}, 1000);

/* ---------- cámara ---------- */
function detenerStream() {
  if (est.stream) est.stream.getTracks().forEach((t) => t.stop());
  est.stream = null;
  el.video.srcObject = null;
}

async function abrirCamara() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    mostrarError("Este navegador no ofrece acceso a la cámara en esta página. Casi siempre es porque la página " +
      "no se abrió por HTTPS (navigator.mediaDevices solo existe en contextos seguros). Abre la dirección que " +
      "empieza con https:// que imprime el servidor y acepta el aviso del certificado.");
    return false;
  }
  detenerStream();
  const alto = Number(el.cCaptura.value);
  const ancho = { 480: 640, 720: 1280, 1080: 1920 }[alto];
  try {
    est.stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: { facingMode: { ideal: el.cCamara.value }, width: { ideal: ancho }, height: { ideal: alto } },
    });
  } catch (e) {
    const nombre = e && e.name;
    if (nombre === "NotAllowedError" || nombre === "SecurityError") {
      mostrarError("Permiso de cámara denegado. Permite la cámara para este sitio (icono del candado en la barra " +
        "de direcciones, o Ajustes del navegador) y pulsa Iniciar de nuevo.");
    } else if (nombre === "NotFoundError" || nombre === "OverconstrainedError") {
      mostrarError("No se encontró una cámara compatible con esa configuración. Prueba con la otra cámara o con otra resolución.");
    } else if (nombre === "NotReadableError") {
      mostrarError("La cámara está siendo usada por otra aplicación. Ciérrala e inténtalo de nuevo.");
    } else {
      mostrarError("No se pudo abrir la cámara: " + (nombre || "") + " " + ((e && e.message) || ""));
    }
    return false;
  }
  el.video.srcObject = est.stream;
  try { await el.video.play(); } catch (e) { /* autoplay ya lo intenta */ }
  const frontal = (est.stream.getVideoTracks()[0].getSettings().facingMode || el.cCamara.value) === "user";
  el.escena.classList.toggle("espejo", frontal);
  mostrarError("");
  return true;
}

async function pedirWakeLock() {
  try { if (navigator.wakeLock) est.wakeLock = await navigator.wakeLock.request("screen"); } catch (e) { /* opcional */ }
}

async function iniciar() {
  el.btnIniciar.disabled = true;
  if (await abrirCamara()) {
    est.iniciado = true;
    el.btnIniciar.hidden = true;
    el.btnPausa.disabled = false;
    pedirWakeLock();
  } else {
    el.btnIniciar.disabled = false;
  }
}

/* ---------- eventos de la interfaz ---------- */
el.btnIniciar.onclick = iniciar;
el.btnPausa.onclick = () => {
  est.pausado = !est.pausado;
  el.btnPausa.textContent = est.pausado ? "Reanudar" : "Pausar";
};
el.chkVivo.onchange = () => {
  el.imgOrig.hidden = el.chkVivo.checked;
  el.video.classList.toggle("tapado", !el.chkVivo.checked && !!el.imgOrig.src);
  el.etiquetaIzq.textContent = el.chkVivo.checked ? "en vivo" : "enviada";
};
el.cFps.oninput = () => { $("v-fps").textContent = el.cFps.value; };
el.cCalidad.oninput = () => { $("v-calidad").textContent = el.cCalidad.value; };
el.cCamara.onchange = () => { if (est.iniciado) abrirCamara(); };
el.cCaptura.onchange = () => { if (est.iniciado) abrirCamara(); };
el.cColormap.onchange = () => enviarConfig({ colormap: el.cColormap.value });
el.cInput.onchange = () => enviarConfig({ input_size: Number(el.cInput.value) });
let t_ema = null;
el.cEma.oninput = () => {
  $("v-ema").textContent = Number(el.cEma.value).toFixed(2);
  clearTimeout(t_ema);
  t_ema = setTimeout(() => enviarConfig({ ema: Number(el.cEma.value) }), 200);
};
document.addEventListener("visibilitychange", () => {
  est.oculta = document.hidden;
  if (!document.hidden && est.iniciado) pedirWakeLock();
});

/* ---------- arranque ---------- */
if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
  mostrarError("Esta página no tiene acceso a la cámara: hace falta abrirla por HTTPS (dirección que empieza con " +
    "https://). Puedes seguir, pero Iniciar no funcionará hasta entonces.");
}
conectar();
bucle();
