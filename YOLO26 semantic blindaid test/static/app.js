"use strict";
/* Cliente web: captura la cámara (celular o webcam del PC), envía JPEG por WebSocket y muestra el
   resultado anotado. Un solo frame en vuelo; el siguiente sale cuando llega la respuesta (o
   «descartado») y ya pasó 1/FPS objetivo. Sin dependencias externas. */

const $ = (id) => document.getElementById(id);
const el = {
  video: $("video"), imgRes: $("img-resultado"), lienzo: $("lienzo"), panelCam: $("panel-camara"),
  btnIniciar: $("btn-iniciar"), btnPausa: $("btn-pausa"), estadoWs: $("estado-ws"),
  avisoApi: $("aviso-api"), avisoError: $("aviso-error"), avisoServidor: $("aviso-servidor"),
  cFps: $("c-fps"), cCamara: $("c-camara"), cCaptura: $("c-captura"), cEnvio: $("c-envio"),
  cCalidadSubida: $("c-calidad-subida"), cCapaSem: $("c-capa-sem"), cCapaBlind: $("c-capa-blind"),
  cAlfa: $("c-alfa"), cConf: $("c-conf"), cImgsz: $("c-imgsz"), cCalidad: $("c-calidad"),
  lista: $("lista-detecciones"), barras: $("barras"),
};

const TIMEOUT_MS = 12000; // la API de Roboflow puede tardar hasta 10 s
const MAGIC_FRAME = [0x44, 0x41, 0x46, 0x31]; // "DAF1"
const MAGIC_RES = [0x44, 0x41, 0x52, 0x31];   // "DAR1"

const est = {
  ws: null, reconectarEn: 1000, stream: null, iniciado: false, pausado: false, oculta: false,
  idSig: 1, enVuelo: null, ultimoEnvio: 0, timeoutId: null, enviados: new Map(),
  descartados: 0, perdidos: 0, bytesSub: 0, bytesBaj: 0, ventanaSub: 0, ventanaBaj: 0,
  e2e: [], desg: [], fpsEma: 0, ultimaMuestra: 0, urlActual: null, wakeLock: null,
  colores: {}, apertura: 0,
};

/* ---------- utilidades ---------- */
function ponerAviso(nodo, txt) {
  nodo.textContent = txt;
  nodo.hidden = !txt;
}
function mostrarError(txt) { ponerAviso(el.avisoError, txt); }
function percentil(arr, p) {
  if (!arr.length) return NaN;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor((p / 100) * s.length))];
}
function media(arr) { return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : NaN; }
function f0(v) { return Number.isFinite(v) ? v.toFixed(0) : "-"; }
function nodo(etiqueta, texto, clase) {
  const n = document.createElement(etiqueta);
  if (texto !== undefined) n.textContent = texto;
  if (clase) n.className = clase;
  return n;
}

/* Mismos grupos y colores que las cajas que dibuja el servidor. */
function colorDeteccion(clase) {
  if (clase.includes("tactile paving")) return "#ffff00";
  if (["curb", "downstair", "upstair", "stairs"].includes(clase)) return "#ff0000";
  if (["elevator", "escalator", "handrail", "gate", "train"].includes(clase)) return "#00c8ff";
  return "#00ff00";
}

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
    el.avisoApi.hidden = !m.sale_a_roboflow;
    est.colores = m.colores_semantica || {};
    $("dispositivo").textContent = "Servidor: " + m.dispositivo + " · blind_aid: " + m.blindaid;
    el.cCapaBlind.disabled = m.blindaid === "no";
    aplicarConfigServidor(m.config);
  } else if (m.tipo === "config_ok") {
    aplicarConfigServidor(m.config);
  } else if (m.tipo === "descartado") {
    est.descartados++;
    olvidarEnviado(m.id);
    if (est.enVuelo === m.id) liberarEnVuelo(false);
    actualizarMetricas();
  } else if (m.tipo === "ocupado") {
    mostrarError("El servidor ya tiene el máximo de clientes conectados. Reintentando...");
  } else if (m.tipo === "error") {
    mostrarError("Servidor: " + m.msg);
    if (m.id !== undefined) {
      olvidarEnviado(m.id);
      if (est.enVuelo === m.id) liberarEnVuelo(false);
    }
  }
}

function aplicarConfigServidor(c) {
  if (!c) return;
  el.cCapaSem.checked = c.capa_sem;
  el.cCapaBlind.checked = c.capa_blind;
  el.cAlfa.value = c.alfa; $("v-alfa").textContent = Number(c.alfa).toFixed(2);
  el.cConf.value = c.conf; $("v-conf").textContent = Number(c.conf).toFixed(2);
  el.cImgsz.value = String(c.imgsz);
  el.cCalidad.value = c.calidad_jpeg; $("v-calidad").textContent = c.calidad_jpeg;
}

function enviarConfig(extra) {
  if (est.ws && est.ws.readyState === WebSocket.OPEN) est.ws.send(JSON.stringify({ tipo: "config", ...extra }));
}

/* ---------- envío de frames ---------- */
function olvidarEnviado(id) { est.enviados.delete(id); }

function liberarEnVuelo(perdido) {
  clearTimeout(est.timeoutId);
  if (perdido && est.enVuelo !== null) {
    est.perdidos++;
    olvidarEnviado(est.enVuelo);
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
  el.lienzo.getContext("2d").drawImage(el.video, 0, 0, w, h); // sin espejo: el texto se lee bien
  const blob = await aBlob(el.lienzo, Number(el.cCalidadSubida.value) / 100);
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
  est.enviados.set(id, { tCaptura, tCodif });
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
  olvidarEnviado(id);
  est.descartados = Math.max(est.descartados, m.descartados || 0);
  mostrar(enviado, jpeg, m, tLlegada);
}

async function mostrar(enviado, jpegRes, m, tLlegada) {
  const url = URL.createObjectURL(jpegRes);
  try {
    const img = new Image();
    img.src = url;
    await img.decode();
    el.imgRes.src = url;
  } catch (e) {
    URL.revokeObjectURL(url);
    return;
  }
  const tMostrado = performance.now();
  if (est.urlActual) URL.revokeObjectURL(est.urlActual);
  est.urlActual = url;

  const e2e = tMostrado - enviado.tCaptura;
  const rtt = tLlegada - enviado.tCaptura - enviado.tCodif;
  est.e2e.push(e2e); if (est.e2e.length > 100) est.e2e.shift();
  est.desg.push({
    codif: enviado.tCodif, red: Math.max(0, rtt - m.servidor_total), cola: m.cola, decod: m.decod,
    sem: m.sem, blind: m.blind, dibujo: m.dibujo, cod: m.cod, render: tMostrado - tLlegada,
  });
  if (est.desg.length > 20) est.desg.shift();
  if (est.ultimaMuestra) {
    const inst = 1000 / Math.max(1, tMostrado - est.ultimaMuestra);
    est.fpsEma = est.fpsEma ? 0.8 * est.fpsEma + 0.2 * inst : inst;
  }
  est.ultimaMuestra = tMostrado;
  est.ultimaE2E = e2e;
  actualizarMetricas();
  actualizarResultados(m);
}

/* ---------- detecciones y barras ---------- */
function actualizarResultados(m) {
  ponerAviso(el.avisoServidor, m.aviso || "");
  el.lista.replaceChildren(...(m.detecciones || []).map((d) => {
    const li = nodo("li", d.clase + " " + Number(d.conf).toFixed(2));
    li.style.borderColor = colorDeteccion(d.clase);
    return li;
  }));
  $("edad-blind").textContent = m.blind_edad_ms > 0 ? "(de hace " + f0(m.blind_edad_ms) + " ms)" : "";
  el.barras.replaceChildren(...Object.entries(m.semantica || {}).map(([clase, pct]) => {
    const fila = nodo("div", undefined, "fila-barra");
    const pista = nodo("div", undefined, "pista");
    const relleno = nodo("div", undefined, "relleno");
    relleno.style.width = Math.min(100, Number(pct)) + "%";
    relleno.style.background = est.colores[clase] || "#888";
    pista.appendChild(relleno);
    fila.append(nodo("span", clase), pista, nodo("span", Number(pct).toFixed(1) + "%"));
    return fila;
  }));
}

/* ---------- métricas ---------- */
const NOMBRES_DESG = [
  ["codif", "codif. cel."], ["red", "red+WS"], ["cola", "cola"], ["decod", "decod."],
  ["sem", "semántica"], ["blind", "blind_aid"], ["dibujo", "dibujo"], ["cod", "cod. JPEG"], ["render", "render"],
];
function actualizarMetricas() {
  $("m-fps").textContent = est.fpsEma ? est.fpsEma.toFixed(1) : "-";
  $("m-e2e").textContent = f0(est.ultimaE2E);
  $("m-p50").textContent = f0(percentil(est.e2e, 50));
  $("m-p95").textContent = f0(percentil(est.e2e, 95));
  $("desglose").replaceChildren(...NOMBRES_DESG.map(([k, n]) =>
    nodo("span", n + ": " + f0(media(est.desg.map((d) => d[k]))) + " ms")));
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

/* Añade al selector las cámaras reales (solo se conocen tras conceder el permiso). */
async function refrescarCamaras() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return;
  let dispositivos;
  try { dispositivos = await navigator.mediaDevices.enumerateDevices(); } catch (e) { return; }
  const camaras = dispositivos.filter((d) => d.kind === "videoinput" && d.deviceId);
  const elegida = el.cCamara.value;
  [...el.cCamara.options].filter((o) => o.value.startsWith("id:")).forEach((o) => o.remove());
  camaras.forEach((d, i) => el.cCamara.add(new Option(d.label || "Cámara " + (i + 1), "id:" + d.deviceId)));
  const sigue = [...el.cCamara.options].some((o) => o.value === elegida);
  el.cCamara.value = sigue ? elegida : "environment";
  if (!sigue && est.iniciado) abrirCamara();
}

async function abrirCamara() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    mostrarError("Este navegador no ofrece acceso a la cámara en esta página. Casi siempre es porque la página " +
      "no se abrió por HTTPS (navigator.mediaDevices solo existe en contextos seguros). Abre la dirección que " +
      "empieza con https:// que imprime el servidor y acepta el aviso del certificado.");
    return false;
  }
  detenerStream();
  const apertura = ++est.apertura; // si se pide otra cámara mientras tanto, gana la última
  const alto = Number(el.cCaptura.value);
  const ancho = { 480: 640, 720: 1280, 1080: 1920 }[alto];
  const video = { width: { ideal: ancho }, height: { ideal: alto } };
  const elegida = el.cCamara.value;
  if (elegida.startsWith("id:")) video.deviceId = { exact: elegida.slice(3) };
  else video.facingMode = { ideal: elegida };
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: false, video });
  } catch (e) {
    if (apertura !== est.apertura) return false;
    const nombre = e && e.name;
    if (nombre === "NotAllowedError" || nombre === "SecurityError") {
      mostrarError("Permiso de cámara denegado. Permite la cámara para este sitio (icono del candado en la barra " +
        "de direcciones, o Ajustes del navegador) y pulsa Iniciar de nuevo.");
    } else if (nombre === "NotFoundError" || nombre === "OverconstrainedError") {
      mostrarError("No se encontró una cámara compatible con esa configuración. Prueba con otra cámara o con otra resolución.");
    } else if (nombre === "NotReadableError") {
      mostrarError("La cámara está siendo usada por otra aplicación. Ciérrala e inténtalo de nuevo.");
    } else {
      mostrarError("No se pudo abrir la cámara: " + (nombre || "") + " " + ((e && e.message) || ""));
    }
    return false;
  }
  if (apertura !== est.apertura) { stream.getTracks().forEach((t) => t.stop()); return false; }
  est.stream = stream;
  el.video.srcObject = stream;
  try { await el.video.play(); } catch (e) { /* autoplay ya lo intenta */ }
  const pista = stream.getVideoTracks()[0];
  pista.onended = () => mostrarError("La cámara se desconectó. Elige otra en el selector.");
  // Las webcam de PC no suelen informar facingMode: se muestran en espejo, como la frontal.
  const fm = pista.getSettings().facingMode;
  const movil = /Android|iPhone|iPad/i.test(navigator.userAgent);
  el.panelCam.classList.toggle("espejo", fm ? fm === "user" : (!movil || elegida === "user"));
  mostrarError("");
  refrescarCamaras();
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
el.cFps.oninput = () => { $("v-fps").textContent = el.cFps.value; };
el.cCalidadSubida.oninput = () => { $("v-calidad-subida").textContent = el.cCalidadSubida.value; };
el.cCamara.onchange = () => { if (est.iniciado) abrirCamara(); };
el.cCaptura.onchange = () => { if (est.iniciado) abrirCamara(); };
el.cCapaSem.onchange = () => enviarConfig({ capa_sem: el.cCapaSem.checked });
el.cCapaBlind.onchange = () => enviarConfig({ capa_blind: el.cCapaBlind.checked });
el.cImgsz.onchange = () => enviarConfig({ imgsz: Number(el.cImgsz.value) });

/* Deslizadores del servidor: se envían con un pequeño retardo. */
function deslizador(control, idValor, clave, decimales) {
  let espera = null;
  control.oninput = () => {
    $(idValor).textContent = Number(control.value).toFixed(decimales);
    clearTimeout(espera);
    espera = setTimeout(() => enviarConfig({ [clave]: Number(control.value) }), 200);
  };
}
deslizador(el.cAlfa, "v-alfa", "alfa", 2);
deslizador(el.cConf, "v-conf", "conf", 2);
deslizador(el.cCalidad, "v-calidad", "calidad_jpeg", 0);

if (navigator.mediaDevices && navigator.mediaDevices.addEventListener) {
  navigator.mediaDevices.addEventListener("devicechange", refrescarCamaras);
}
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
