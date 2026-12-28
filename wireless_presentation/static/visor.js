"use strict";
/* Visor para el monitor de la PC: recibe por WebSocket la imagen de la cámara y su mapa de
   profundidad y los pinta a la vez. Solo mira: no envía nada. Sin dependencias externas. */

const $ = (id) => document.getElementById(id);
const cOrig = $("c-original"), cProf = $("c-profundidad");

const MAGIC = [0x44, 0x41, 0x56, 0x31]; // "DAV1"
const CABECERA = 16;
const SIN_FRAMES_MS = 3000;
// Extremo izquierdo = valor bajo (lejos); derecho = valor alto (cerca).
const DEGRADADOS = {
  inferno: "#000004,#1b0c41,#4a0c6b,#781c6d,#a52c60,#cf4446,#ed6925,#fb9b06,#f7d13d,#fcffa4",
  magma: "#000004,#180f3d,#440f76,#721f81,#9e2f7f,#cd4071,#f1605d,#fd9668,#feca8d,#fcfdbf",
  turbo: "#30123b,#4675ed,#1bcfd4,#61fc6c,#d1e834,#fe9b2d,#d93806,#7a0402",
  jet: "#000080,#0000ff,#0080ff,#00ffff,#80ff80,#ffff00,#ff8000,#ff0000,#800000",
};

const est = {
  ws: null, reconectarEn: 1000, clientes: 0, urls: [], ocupado: false,
  pendiente: null, decodificando: false, generacion: 0,
  ultimoFrame: 0, fpsEma: 0, colormap: null,
};

/* ---------- interfaz ---------- */
function ponerEstado(clase, txt) {
  $("estado-ws").className = "estado " + clase;
  $("estado-ws").textContent = txt;
}

function ponerLeyenda(colormap) {
  if (colormap === est.colormap || !DEGRADADOS[colormap]) return;
  est.colormap = colormap;
  $("degradado").style.background = "linear-gradient(to right," + DEGRADADOS[colormap] + ")";
}

function ponerTexto(id, txt) {
  // Solo si cambia: así aria-live no repite el mensaje.
  if ($(id).textContent !== txt) $(id).textContent = txt;
}

function actualizarEspera() {
  const enVivo = est.ultimoFrame && performance.now() - est.ultimoFrame <= SIN_FRAMES_MS;
  $("espera").hidden = !!enVivo;
  if (enVivo) return;
  if (est.ultimoFrame) limpiar(); // no dejar una imagen congelada como si fuera en vivo
  const conectado = est.ws && est.ws.readyState === WebSocket.OPEN;
  let titulo = "Esperando la cámara del celular", texto = "", pasos = false, url = false;
  if (est.ocupado) {
    titulo = "Ya hay demasiados visores abiertos";
    texto = "Cierra otra pestaña del visor. Reintentando…";
  } else if (!conectado) {
    titulo = "Sin conexión con el servidor";
    texto = "Comprueba que servidor.py siga en marcha. Reintentando…";
  } else if (est.clientes > 0) {
    titulo = "Celular conectado, sin video";
    texto = "Pulsa Iniciar en el celular (o Reanudar) y deja la página abierta y la pantalla encendida.";
    url = true;
  } else {
    pasos = true;
    url = true;
  }
  ponerTexto("espera-titulo", titulo);
  ponerTexto("espera-texto", texto);
  $("espera-pasos").hidden = !pasos;
  ponerTexto("espera-url", est.urls[0] || "(la dirección que imprime el servidor en su ventana)");
  $("espera-url").hidden = !url;
}

function limpiar() {
  est.generacion++;
  est.pendiente = null;
  est.ultimoFrame = 0;
  est.fpsEma = 0;
  cOrig.width = cOrig.height = cProf.width = cProf.height = 0;
  for (const id of ["m-fps", "m-inf", "m-total"]) $(id).textContent = "-";
}

/* ---------- frames ---------- */
function recibirFrame(buf) {
  est.pendiente = buf; // si se está decodificando otro, solo queda el más nuevo
  if (!est.decodificando) procesar();
}

async function procesar() {
  est.decodificando = true;
  while (est.pendiente) {
    const buf = est.pendiente;
    est.pendiente = null;
    try { await pintar(buf); } catch (e) { console.warn("frame no válido", e); }
  }
  est.decodificando = false;
}

async function pintar(buf) {
  const dv = new DataView(buf);
  if (buf.byteLength < CABECERA || MAGIC.some((b, i) => dv.getUint8(i) !== b)) return;
  const nJson = dv.getUint32(8, true), nOrig = dv.getUint32(12, true);
  if (buf.byteLength <= CABECERA + nJson + nOrig) return;
  const m = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, CABECERA, nJson)));
  const jpeg = (ini, n) => new Blob([new Uint8Array(buf, ini, n)], { type: "image/jpeg" });
  const generacion = est.generacion;
  const res = await Promise.allSettled([
    createImageBitmap(jpeg(CABECERA + nJson, nOrig)),
    createImageBitmap(jpeg(CABECERA + nJson + nOrig)),
  ]);
  const bitmaps = res.map((r) => r.value);
  if (generacion === est.generacion && bitmaps[0] && bitmaps[1]) {
    // Las dos a la vez, sin await de por medio.
    [cOrig, cProf].forEach((c, i) => {
      const b = bitmaps[i];
      if (c.width !== b.width || c.height !== b.height) { c.width = b.width; c.height = b.height; }
      c.getContext("2d").drawImage(b, 0, 0);
    });
    mostrarMetricas(m);
  }
  bitmaps.forEach((b) => { if (b) b.close(); });
}

function mostrarMetricas(m) {
  const ahora = performance.now();
  if (est.ultimoFrame) {
    const inst = 1000 / Math.max(1, ahora - est.ultimoFrame);
    est.fpsEma = est.fpsEma ? 0.8 * est.fpsEma + 0.2 * inst : inst;
  }
  est.ultimoFrame = ahora;
  const f0 = (v) => (Number.isFinite(v) ? v.toFixed(0) : "-");
  $("m-fps").textContent = est.fpsEma ? est.fpsEma.toFixed(1) : "-";
  $("m-inf").textContent = f0(m.inf);
  $("m-total").textContent = f0(m.servidor_total);
  if (m.config) {
    $("m-entrada").textContent = m.config.input_size;
    ponerLeyenda(m.config.colormap);
  }
  $("espera").hidden = true;
}

/* ---------- WebSocket ---------- */
function manejarTexto(m) {
  if (m.tipo === "hola") {
    est.ocupado = false;
    est.clientes = m.clientes;
    est.urls = m.urls || [];
    $("aviso-pesos").hidden = !m.pesos_aleatorios;
    $("m-dispositivo").textContent = m.dispositivo || "-";
    if (m.config) {
      $("m-entrada").textContent = m.config.input_size;
      ponerLeyenda(m.config.colormap);
    }
  } else if (m.tipo === "estado") {
    est.clientes = m.clientes;
  } else if (m.tipo === "ocupado") {
    est.ocupado = true;
  }
  actualizarEspera();
}

function conectar() {
  ponerEstado("conectando", "conectando…");
  const url = (location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws_visor";
  let ws;
  try { ws = new WebSocket(url); } catch (e) { programarReconexion(); return; }
  ws.binaryType = "arraybuffer";
  est.ws = ws;
  ws.onopen = () => { ponerEstado("conectado", "conectado"); est.reconectarEn = 1000; };
  ws.onmessage = (ev) => {
    if (typeof ev.data === "string") manejarTexto(JSON.parse(ev.data));
    else recibirFrame(ev.data);
  };
  ws.onclose = () => {
    if (est.ws !== ws) return;
    est.ws = null;
    ponerEstado("desconectado", "reconectando…");
    limpiar();
    actualizarEspera();
    programarReconexion();
  };
  ws.onerror = () => { /* onclose se encarga */ };
}

function programarReconexion() {
  setTimeout(conectar, est.reconectarEn);
  est.reconectarEn = Math.min(est.reconectarEn * 1.6, 5000);
}

/* ---------- pantalla completa ---------- */
function alternarPantalla() {
  if (document.fullscreenElement) document.exitFullscreen();
  else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen().catch(() => {});
}
let tInactivo = null;
function actividad() {
  document.body.classList.remove("inactivo");
  clearTimeout(tInactivo);
  if (document.fullscreenElement) tInactivo = setTimeout(() => document.body.classList.add("inactivo"), 3000);
}
$("btn-pantalla").onclick = (ev) => { ev.currentTarget.blur(); alternarPantalla(); };
document.addEventListener("keydown", (ev) => {
  if ((ev.key === "f" || ev.key === "F") && !ev.ctrlKey && !ev.metaKey && !ev.altKey && !ev.repeat) alternarPantalla();
});
document.addEventListener("mousemove", actividad);
document.addEventListener("fullscreenchange", actividad);

/* ---------- arranque ---------- */
ponerLeyenda("inferno");
setInterval(actualizarEspera, 250);
conectar();
