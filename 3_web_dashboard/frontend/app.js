/* BlindNav Edge Dashboard — Real-time API & WebSocket client */
const Titles = {
	live: "Giám sát",
	map: "Bản đồ",
	fall: "Té ngã",
	alr: "Cảnh báo & Lịch sử",
	hw: "Thiết bị",
	log: "Nhật ký",
	cfg: "Cài đặt",
};

const St = {
	tab: "live",
	theme: "light",
	speakerVolume: 1,
	bg: true,
	lockMap: true,
	ws: null,
	pollTimer: null,
	models: [],
	trackers: [],
	lastTel: null,
	logs: [],
	lastLogFetch: 0,
	lastAlertFetch: 0,
	browserVoice: false,
	selectedViVoice: null,
	lastSpokenTtsId: 0,
	lastBeepMs: 0,
	audioCtx: null,
	mapLayer: "g_road",
	tripLine: null,
	fallMarker: null,
	logPaused: false,
	trainingJobId: null,
	trainingPollTimer: null,
	trainingCanTrain: false,
	trainingActive: false,
	trainingBackend: "local",
};

const ACTIVE_TRAINING_STATUSES = [
	"queued",
	"uploading_kaggle",
	"kaggle_cpu_autolabel",
	"extracting",
	"awaiting_review",
	"uploading_kaggle_gpu",
	"kaggle_gpu_queued",
	"training",
	"downloading_artifact",
];

const MapRef = { osm: null, tile: null, usr: null, trl: null, hom: null };
const MAP_LAYERS = {
	g_road: { url: "https://mt{s}.google.com/vt/lyrs=m&hl=vi&x={x}&y={y}&z={z}", subdomains: ["0", "1", "2", "3"], maxZoom: 21, attribution: "© Google Maps" },
	g_sat: { url: "https://mt{s}.google.com/vt/lyrs=s&hl=vi&x={x}&y={y}&z={z}", subdomains: ["0", "1", "2", "3"], maxZoom: 21, attribution: "© Google Satellite" },
	g_hybrid: { url: "https://mt{s}.google.com/vt/lyrs=y&hl=vi&x={x}&y={y}&z={z}", subdomains: ["0", "1", "2", "3"], maxZoom: 21, attribution: "© Google Hybrid" },
	carto_dark: { url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", subdomains: "abcd", maxZoom: 20, attribution: "© CartoDB" },
};

function ensureAudioCtx() {
	if (!St.audioCtx) {
		const Ctx = window.AudioContext || window.webkitAudioContext;
		if (Ctx) St.audioCtx = new Ctx();
	}
	if (St.audioCtx && St.audioCtx.state === "suspended") {
		St.audioCtx.resume().catch(() => {});
	}
}

function pickAndCacheViVoice() {
	if (!("speechSynthesis" in window)) return null;
	if (St.selectedViVoice) return St.selectedViVoice;
	const voices = window.speechSynthesis.getVoices() || [];
	const viVoices = voices.filter((v) => (v.lang || "").toLowerCase().startsWith("vi"));
	if (!viVoices.length) return null;
	// Prefer Google's Vietnamese voice when the browser exposes it.
	const preferred =
		viVoices.find((v) => /google/i.test(v.name || "")) ||
		viVoices.find((v) => /hoaimy|hoài my/i.test(v.name || "")) ||
		viVoices[0];
	St.selectedViVoice = preferred;
	return preferred;
}

if (typeof window !== "undefined" && "speechSynthesis" in window) {
	window.speechSynthesis.onvoiceschanged = () => {
		if (!St.selectedViVoice) pickAndCacheViVoice();
	};
}

function playEmergencyBeep(freq = 700, duration = 0.13) {
	if (!St.browserVoice || St.speakerVolume <= 0) return;
	try {
		ensureAudioCtx();
		if (!St.audioCtx) return;
		const ctx = St.audioCtx;
		const now = ctx.currentTime;
		const osc = ctx.createOscillator();
		const gain = ctx.createGain();
		osc.type = "sine";
		osc.frequency.setValueAtTime(freq, now);
		gain.gain.setValueAtTime(0.0001, now);
		gain.gain.linearRampToValueAtTime(0.08 * St.speakerVolume, now + 0.015);
		gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);
		osc.connect(gain);
		gain.connect(ctx.destination);
		osc.start(now);
		osc.stop(now + duration + 0.01);
	} catch (_) {}
}

function speakBrowser(text, priority = "normal") {
	if (!text) return;
	if (priority === "emergency") playEmergencyBeep(700, 0.13);
	if (!St.browserVoice || !("speechSynthesis" in window)) return;
	try {
		const viVoice = pickAndCacheViVoice();
		// Strictly skip speaking if browser has no Vietnamese voice (never fallback to English!)
		if (!viVoice) return;
		if (priority === "emergency" || window.speechSynthesis.speaking) {
			window.speechSynthesis.cancel();
		}
		const utt = new SpeechSynthesisUtterance(text);
		utt.lang = viVoice.lang || "vi-VN";
		utt.rate = priority === "emergency" ? 1.16 : 1.10;
		utt.pitch = 1.0;
		utt.volume = St.speakerVolume;
		utt.voice = viVoice;
		window.speechSynthesis.speak(utt);
	} catch (_) {}
}
const el = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v !== null && v !== undefined && Number.isFinite(Number(v))) ? Number(v).toFixed(d) : "--";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function toast(msg, kind = "ok") {
	const box = el("toast-box");
	const div = document.createElement("div");
	div.className = `toast ${kind}`;
	div.textContent = msg;
	box.appendChild(div);
	setTimeout(() => div.remove(), 3600);
}

/* Auto-detect API base: same origin when served by FastAPI, else fallback to localhost:8080 */
const API_BASE = (() => {
	if (location.protocol === "file:") return "http://127.0.0.1:8080";
	if (["5500", "5501", "3000", "5173"].includes(location.port)) return `http://${location.hostname || "127.0.0.1"}:8080`;
	return "";
})();
const apiUrl = (path) => `${API_BASE}${path}`;

async function apiFetch(url, opts = {}) {
	const method = (opts.method || "GET").toUpperCase();
	const headers = { ...(opts.headers || {}) };
	if (method !== "GET" && method !== "HEAD" && !headers["Content-Type"]) {
		headers["Content-Type"] = "application/json";
	}
	const res = await fetch(apiUrl(url), { ...opts, method, headers });
	let data = {};
	try { data = await res.json(); } catch (_) {}
	if (!res.ok || data.ok === false) {
		throw new Error(data.error || data.detail || `HTTP ${res.status}`);
	}
	return data;
}

/* ===== ANTIGRAVITY PASTEL DOT TRAIL (EMPTY BG ONLY, LIGHTWEIGHT FOR PI 4) ===== */
const bgCanvas = el("bg-canvas"), bgCtx = bgCanvas ? bgCanvas.getContext("2d") : null;
const agDots = [];
const AG_COLS = ["96,165,250", "167,139,250", "249,168,212", "252,211,119", "94,234,212"];
let agRaf = null, agLastSpawn = 0;
function resizeBg() {
	if (!bgCanvas) return;
	bgCanvas.width = window.innerWidth;
	bgCanvas.height = window.innerHeight;
}
function isEmptyBgTarget(target) {
	if (!target || target === document.body || target === document.documentElement || target === bgCanvas) return true;
	if (target.closest(".crd,.k-box,.hw-card,.sb,.hdr,.v_box,.m_box,.imu-3d-wrap,.alr-card,.sos-card,.subtabs,button,a,input,select,textarea,label,summary,.term,.hist-item")) return false;
	return true;
}
function spawnAgDot(x, y) {
	if (!bgCtx || !bgCanvas) return;
	const now = performance.now();
	if (now - agLastSpawn < 32) return;
	agLastSpawn = now;
	if (agDots.length >= 60) agDots.shift();
	const c = AG_COLS[Math.floor(Math.random() * AG_COLS.length)];
	agDots.push({ x, y, r: 2.2 + Math.random() * 3.0, vx: (Math.random() - 0.5) * 0.4, vy: -0.25 - Math.random() * 0.45, life: 1.0, c });
	if (!agRaf) agRaf = requestAnimationFrame(renderBg);
}
function renderBg() {
	if (!bgCtx || !bgCanvas) { agRaf = null; return; }
	const w = bgCanvas.width, h = bgCanvas.height, dk = St.theme === "dark";
	bgCtx.clearRect(0, 0, w, h);
	for (let i = agDots.length - 1; i >= 0; i--) {
		const p = agDots[i];
		p.x += p.vx; p.y += p.vy; p.life -= 0.022;
		if (p.life <= 0) { agDots.splice(i, 1); continue; }
		bgCtx.beginPath();
		bgCtx.arc(p.x, p.y, p.r * (0.6 + p.life * 0.5), 0, Math.PI * 2);
		bgCtx.fillStyle = `rgba(${p.c},${(dk ? 0.36 : 0.42) * p.life})`;
		bgCtx.fill();
	}
	if (agDots.length > 0) agRaf = requestAnimationFrame(renderBg);
	else agRaf = null;
}
function toggleBg() { /* Always on per agreed spec */ }

/* ===== LOAD MODELS, TRACKERS & SETTINGS ===== */
async function loadModelsAndTrackers(showToast = false) {
	const sm = el("sel_model");
	const st = el("sel_tracker");
	let modelOk = false;
	let trackerOk = false;

	try {
		const mRes = await apiFetch("/api/models");
		St.models = mRes.models || [];
		const availCnt = St.models.filter((m) => m.available).length;
		el("ai_cnt_tag").textContent = `${availCnt}/${St.models.length} models`;
		if (!St.models.length) {
			sm.innerHTML = `<option value="">Không tìm thấy file model trong weights/</option>`;
		} else {
			// Group models cleanly into <optgroup>
			const groups = new Map();
			for (const m of St.models) {
				const g = m.group || "Khác";
				if (!groups.has(g)) groups.set(g, []);
				groups.get(g).push(m);
			}
			sm.innerHTML = Array.from(groups.entries()).map(([gName, list]) => {
				const opts = list.map((m) => {
					const dis = m.available ? "" : "disabled";
					const badge = m.recommended ? " ⭐" : (m.available ? "" : ` (thiếu ${m.runtime})`);
					return `<option value="${esc(m.id)}" ${m.id === mRes.active_model_id ? "selected" : ""} ${dis}>${esc(m.name)} · ${m.size_mb}MB${badge}</option>`;
				}).join("");
				return `<optgroup label="${esc(gName)} (${list.length})">${opts}</optgroup>`;
			}).join("");
			if (mRes.active_model_id) sm.value = mRes.active_model_id;
		}
		if (mRes.active) {
			el("r_conf").value = mRes.active.conf_threshold ?? 0.30;
			el("v_conf").textContent = fmt(mRes.active.conf_threshold ?? 0.30, 2);
			el("r_nms").value = mRes.active.nms_threshold ?? 0.45;
			el("v_nms").textContent = fmt(mRes.active.nms_threshold ?? 0.45, 2);
		}
		modelOk = St.models.length > 0;
	} catch (err) {
		sm.innerHTML = `<option value="">Lỗi tải model: ${esc(err.message)}</option>`;
		toast("Không tải được danh sách model: " + err.message, "wrn");
	}

	try {
		const tRes = await apiFetch("/api/trackers");
		St.trackers = tRes.trackers || [];
		st.innerHTML = St.trackers.map((t) =>
			`<option value="${esc(t.id)}" ${t.id === tRes.active_tracker_id ? "selected" : ""}>${esc(t.name)} — ${esc(t.badge)}</option>`
		).join("");
		if (tRes.active_tracker_id) st.value = tRes.active_tracker_id;
		renderTrackerCards(tRes.active_tracker_id);
		trackerOk = St.trackers.length > 0;
	} catch (err) {
		st.innerHTML = `<option value="">Lỗi tải tracker: ${esc(err.message)}</option>`;
		toast("Không tải được danh sách tracker: " + err.message, "wrn");
	}

	if (showToast && modelOk && trackerOk) {
		toast(`Đã tải ${St.models.length} model và ${St.trackers.length} tracker.`, "ok");
	}
	return modelOk && trackerOk;
}

function renderTrackerCards(activeId) {
	const box = el("trk_cards");
	box.innerHTML = St.trackers.map((t) => `
		<button type="button" class="trk-opt ${t.id === activeId ? "act" : ""}" data-tid="${esc(t.id)}">
			<strong>${esc(t.name)} <span class="tag ${t.recommended ? "ok" : "inf"}" style="font-size:9.5px">${esc(t.badge)}</span></strong>
			<span>${esc(t.description)}</span>
		</button>
	`).join("");
	box.querySelectorAll(".trk-opt").forEach((btn) => {
		btn.addEventListener("click", () => {
			el("sel_tracker").value = btn.dataset.tid;
			applyTrackerOnly(btn.dataset.tid);
		});
	});
}

async function applyTrackerOnly(trackerId) {
	try {
		const res = await apiFetch("/api/trackers/select", {
			method: "POST",
			body: JSON.stringify({ tracker_id: trackerId }),
		});
		toast(res.message || "Đã đổi thuật toán tracking!", "ok");
		renderTrackerCards(trackerId);
	} catch (err) {
		toast("Lỗi đổi tracker: " + err.message, "err");
	}
}

async function applyModelAndTracker() {
	const btn = el("b_apply_ai");
	const modelId = el("sel_model").value;
	const trackerId = el("sel_tracker").value;
	const conf = parseFloat(el("r_conf").value);
	const nms = parseFloat(el("r_nms").value);

	btn.disabled = true;
	btn.textContent = "Đang nạp...";
	try {
		const mRes = await apiFetch("/api/models/select", {
			method: "POST",
			body: JSON.stringify({ model_id: modelId, conf_threshold: conf, nms_threshold: nms }),
		});
		const tRes = await apiFetch("/api/trackers/select", {
			method: "POST",
			body: JSON.stringify({ tracker_id: trackerId }),
		});
		renderTrackerCards(trackerId);
		toast(`${mRes.message} · ${tRes.active.name}`, "ok");
	} catch (err) {
		toast("Không thể đổi cấu hình AI: " + err.message, "err");
	} finally {
		btn.disabled = false;
		btn.textContent = "Áp dụng Model & Tracker";
	}
}

async function loadSettings() {
	try {
		const res = await apiFetch("/api/settings");
		const s = res.settings || {};
		setSpeakerVolume(s.speaker_volume ?? 100);
		el("cfg_dev_name").value = s.device_name || "";
		el("cfg_fps").value = s.target_stream_fps ?? 12;
		el("cfg_jpg").value = s.jpeg_quality ?? 72;
		el("cfg_cd").value = s.alert_cooldown_s ?? 5;
		el("cfg_conf").value = s.conf_threshold ?? 0.30;
		el("cfg_nms").value = s.nms_threshold ?? 0.45;
		el("cfg_emg").value = s.emergency_distance_m ?? 1.0;
		el("cfg_rad").value = s.geofence_radius_m ?? 250;
		el("cfg_trig").value = s.ultrasonic_trig_pin ?? 27;
		el("cfg_echo").value = s.ultrasonic_echo_pin ?? 17;
		el("cfg_us_hz").value = s.ultrasonic_poll_rate_hz ?? 15;
		el("cfg_tts_cd").value = s.tts_cooldown_s ?? 2.8;
		el("cfg_gps_port").value = s.gps_port ?? "auto";
		el("cfg_gps_baud").value = String(s.gps_baudrate ?? 9600);
		el("cfg_fall_ff_g").value = s.fall_free_fall_g ?? 0.45;
		el("cfg_fall_ff_ms").value = s.fall_free_fall_ms ?? 60;
		el("cfg_fall_imp_g").value = s.fall_impact_g ?? 2.5;
		el("cfg_fall_strong_g").value = s.fall_strong_impact_g ?? 3.2;
		el("cfg_fall_tilt").value = s.fall_tilt_change_deg ?? 55;
		el("cfg_fall_still_s").value = s.fall_still_confirm_s ?? 2.5;
		el("cfg_fall_still_g").value = s.fall_still_acc_tol_g ?? 0.25;
		el("cfg_fall_still_gyro").value = s.fall_still_gyro_dps ?? 25;
		el("cfg_fall_countdown").value = s.fall_sos_countdown_s ?? 10;
		el("cfg_fall_cancel_gyro").value = s.fall_cancel_gyro_dps ?? 110;
		if (el("cfg_fall_mode")) el("cfg_fall_mode").value = s.fall_detect_mode ?? "ml";
		if (el("cfg_fall_ml_thr")) el("cfg_fall_ml_thr").value = s.fall_ml_threshold ?? 0.60;
		if (el("cfg_fall_ml_hits")) el("cfg_fall_ml_hits").value = s.fall_ml_consec_hits ?? 2;
		if (el("cfg_fall_ml_stride")) el("cfg_fall_ml_stride").value = s.fall_ml_stride_s ?? 0.50;
		if (el("cfg_fall_low_h")) el("cfg_fall_low_h").value = s.fall_low_height_m ?? 0.50;
		if (el("cfg_fall_low_h_s")) el("cfg_fall_low_h_s").value = s.fall_low_height_confirm_s ?? 0.8;
		if (el("cfg_fall_low_h_en")) el("cfg_fall_low_h_en").value = String(s.fall_low_height_enabled ?? true);
	} catch (_) {}
}

function setSpeakerVolume(value) {
	const volume = Math.max(0, Math.min(100, Number(value) || 0));
	St.speakerVolume = volume / 100;
	el("speaker_volume").value = String(volume);
	el("speaker_volume_value").textContent = `${volume}%`;
}

async function saveSettings() {
	const payload = {
		device_name: el("cfg_dev_name").value.trim() || "BlindNav-Pi4-01",
		target_stream_fps: parseInt(el("cfg_fps").value, 10),
		jpeg_quality: parseInt(el("cfg_jpg").value, 10),
		alert_cooldown_s: parseFloat(el("cfg_cd").value),
		conf_threshold: parseFloat(el("cfg_conf").value),
		nms_threshold: parseFloat(el("cfg_nms").value),
		emergency_distance_m: parseFloat(el("cfg_emg").value),
		geofence_radius_m: parseFloat(el("cfg_rad").value),
		ultrasonic_trig_pin: parseInt(el("cfg_trig").value, 10),
		ultrasonic_echo_pin: parseInt(el("cfg_echo").value, 10),
		ultrasonic_poll_rate_hz: parseInt(el("cfg_us_hz").value, 10),
		tts_cooldown_s: parseFloat(el("cfg_tts_cd").value),
		gps_port: el("cfg_gps_port").value.trim() || "auto",
		gps_baudrate: parseInt(el("cfg_gps_baud").value, 10),
		fall_free_fall_g: parseFloat(el("cfg_fall_ff_g").value),
		fall_free_fall_ms: parseInt(el("cfg_fall_ff_ms").value, 10),
		fall_impact_g: parseFloat(el("cfg_fall_imp_g").value),
		fall_strong_impact_g: parseFloat(el("cfg_fall_strong_g").value),
		fall_tilt_change_deg: parseFloat(el("cfg_fall_tilt").value),
		fall_still_confirm_s: parseFloat(el("cfg_fall_still_s").value),
		fall_still_acc_tol_g: parseFloat(el("cfg_fall_still_g").value),
		fall_still_gyro_dps: parseFloat(el("cfg_fall_still_gyro").value),
		fall_sos_countdown_s: parseFloat(el("cfg_fall_countdown").value),
		fall_cancel_gyro_dps: parseFloat(el("cfg_fall_cancel_gyro").value),
		fall_detect_mode: el("cfg_fall_mode") ? el("cfg_fall_mode").value : "ml",
		fall_ml_threshold: el("cfg_fall_ml_thr") ? parseFloat(el("cfg_fall_ml_thr").value) : 0.60,
		fall_ml_consec_hits: el("cfg_fall_ml_hits") ? parseInt(el("cfg_fall_ml_hits").value, 10) : 2,
		fall_ml_stride_s: el("cfg_fall_ml_stride") ? parseFloat(el("cfg_fall_ml_stride").value) : 0.50,
		fall_low_height_m: el("cfg_fall_low_h") ? parseFloat(el("cfg_fall_low_h").value) : 0.50,
		fall_low_height_confirm_s: el("cfg_fall_low_h_s") ? parseFloat(el("cfg_fall_low_h_s").value) : 0.8,
		fall_low_height_enabled: el("cfg_fall_low_h_en") ? el("cfg_fall_low_h_en").value === "true" : true,
	};
	try {
		await apiFetch("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
		el("r_conf").value = payload.conf_threshold;
		el("v_conf").textContent = fmt(payload.conf_threshold, 2);
		el("r_nms").value = payload.nms_threshold;
		el("v_nms").textContent = fmt(payload.nms_threshold, 2);
		toast("Đã lưu & áp dụng cài đặt thành công!", "ok");
	} catch (err) {
		toast("Lỗi lưu cài đặt: " + err.message, "err");
	}
}

/* ===== TELEMETRY UI UPDATE ===== */
function updateUI(d) {
	St.lastTel = d;
	el("sb_dev").textContent = d.device_name || "BlindNav-Pi4-01";
	el("sb_plat").textContent = d.system?.is_raspberry_pi ? "RPi 4" : (d.system?.platform || "EDGE");
	el("sb_mdl").textContent = d.model?.family ? `${d.model.family} (${d.model.imgsz})` : "--";
	el("sb_trk").textContent = d.tracker?.id || "--";
	el("sb_api").textContent = "ONLINE";
	el("sb_api").style.color = "#10b981";

	// Header & KPI
	const us = d.ultrasonic || {};
	const dist = us.distance_m;
	const usTxt = dist !== null && dist !== undefined ? `${fmt(dist, 2)}m` : "--";
	el("h_us").textContent = usTxt;
	if (el("kp_us")) el("kp_us").textContent = dist !== null && dist !== undefined ? `${fmt(dist, 2)} m` : "-- m";
	if (el("kp_us_st")) el("kp_us_st").textContent = us.simulated ? "Mô phỏng (thiếu HC-SR04)" : "Cảm biến thật";

	el("h_fps").textContent = fmt(d.fps, 1);
	el("kp_fps").textContent = `${fmt(d.fps, 1)} FPS`;
	el("kp_lat").textContent = `Infer: ${fmt(d.model?.last_inference_ms, 1)} ms · Track: ${fmt(d.tracker?.last_tracking_ms, 1)} ms`;

	const sys = d.system || {};
	el("h_cpu").textContent = sys.cpu_percent != null ? `${fmt(sys.cpu_percent, 0)}%` : "--";
	el("h_tmp").textContent = sys.cpu_temp_c != null ? `${fmt(sys.cpu_temp_c, 1)}°C` : "--";
	el("kp_sys").textContent = sys.cpu_percent != null ? `${fmt(sys.cpu_percent, 0)}%` : "--";
	el("kp_sys_sub").textContent = `RAM ${sys.ram_percent != null ? fmt(sys.ram_percent, 0) + "%" : "--"} · Temp ${sys.cpu_temp_c != null ? fmt(sys.cpu_temp_c, 1) + "°C" : "--"}`;

	const g = d.gps || {};
	el("kp_gps").textContent = g.has_fix ? "GPS FIX OK" : (g.simulated ? "Mô phỏng" : "Chờ vệ tinh");
	el("kp_gps_sub").textContent = `Vệ tinh: ${g.satellites ?? 0} · Cách tâm: ${fmt(g.home_distance_m, 0)}m`;

	// Friendly header & KPI labels
	const gpsQuality = g.has_fix ? ((g.satellites ?? 0) >= 6 ? "Tốt" : "Yếu") : (g.simulated ? "Mô phỏng" : "Mất");
	const distHomeVal = g.home_distance_m;
	const distHomeTxt = distHomeVal != null ? (distHomeVal >= 1000 ? `${fmt(distHomeVal / 1000, 2)} km` : `${fmt(distHomeVal, 0)} m`) : "--";
	const zoneTxt = d.geofence_breach ? "Ngoài vùng an toàn" : "Trong vùng an toàn";
	if (el("h_gps_lbl")) el("h_gps_lbl").textContent = gpsQuality;
	if (el("kp_gps_friendly")) el("kp_gps_friendly").textContent = zoneTxt;
	if (el("kp_gps_dist")) el("kp_gps_dist").textContent = `GPS ${gpsQuality} · Cách nhà: ${distHomeTxt}`;
	if (el("map_zone_lbl")) {
		el("map_zone_lbl").textContent = zoneTxt;
		el("map_zone_lbl").className = "tag " + (d.geofence_breach ? "dng" : "ok");
	}
	if (el("map_dist_lbl")) el("map_dist_lbl").textContent = `Cách nhà: ${distHomeTxt}`;
	if (el("map_gps_lbl")) el("map_gps_lbl").textContent = `GPS: ${gpsQuality}`;
	if (el("fall_place_lbl")) el("fall_place_lbl").textContent = g.place_name || (g.has_fix ? zoneTxt : "Chưa xác định");

	const camFps = Number(d.fps || 0);
	if (el("kp_cam_friendly")) el("kp_cam_friendly").textContent = camFps >= 8 ? "Mượt" : (camFps > 0 ? "Chậm" : "Chờ hình");
	if (el("kp_cam_sub")) el("kp_cam_sub").textContent = d.hardware?.camera?.mode === "camera" ? "Camera trực tiếp" : "Hình ảnh dự phòng";

	const tC = sys.cpu_temp_c;
	const tempState = tC == null ? "Đang đo" : (tC >= 75 ? "Nóng" : (tC >= 60 ? "Ấm" : "Mát"));
	if (el("h_tmp_lbl")) el("h_tmp_lbl").textContent = tC != null ? `${tempState} (${fmt(tC, 0)}°C)` : "--";
	if (el("kp_temp_friendly")) el("kp_temp_friendly").textContent = tempState;
	if (el("kp_temp_sub")) el("kp_temp_sub").textContent = tC != null ? (tC >= 75 ? "Cần chú ý tản nhiệt" : "Hoạt động ổn định") : "Chưa đọc cảm biến";
	if (el("h_dev_lbl")) el("h_dev_lbl").textContent = (d.warnings || []).length > 0 ? `${(d.warnings || []).length} cảnh báo` : "Ổn định";

	// AI panel badges
	el("ai_rt_tag").textContent = `RUNTIME: ${(d.model?.runtime || "--").toUpperCase()} ${(d.model?.precision || "").toUpperCase()}`;
	el("ai_sz_tag").textContent = `IMGSZ: ${d.model?.imgsz || "--"} · ${d.model?.dataset || "--"}`;
	el("ai_meta").innerHTML = `
		<span>Đang chạy: <strong style="color:var(--tx)">${esc(d.model?.name || "--")}</strong></span>
		<span>· Tracker: <strong style="color:var(--tx)">${esc(d.tracker?.name || "--")}</strong></span>
		${d.tracker?.backend_note ? `<span>· Re-ID: ${esc(d.tracker.backend_note)}</span>` : ""}
	`;

	// Camera badge
	const cam = d.hardware?.camera || {};
	el("c_cam_mode").textContent = cam.mode === "camera" ? "CAMERA THẬT" : (cam.mode === "video" ? "VIDEO MẪU" : "STANDBY");
	el("c_cam_mode").className = "tag " + (cam.mode === "camera" ? "ok" : "wrn");
	el("v_badge").textContent = cam.mode === "camera" ? "LIVE" : (cam.mode === "video" ? "FALLBACK VIDEO" : "STANDBY");
	el("v_dot").className = "dot" + (cam.mode === "camera" ? "" : " wrn");

	// Warnings strip & connection pill
	const warnings = d.warnings || [];
	const wStrip = el("warn-strip");
	wStrip.classList.toggle("hid", warnings.length === 0);
	el("warn-chips").innerHTML = warnings.map((w) => `<span class="warn-chip">⚠ ${esc(w.source)}: ${esc(w.code)}</span>`).join("");
	const wBdg = el("bdg_wrn");
	wBdg.textContent = warnings.length;
	wBdg.classList.toggle("hid", warnings.length === 0);

	// Emergency banner & status pill
	const emg = Boolean(d.emergency);
	el("v_alr").classList.toggle("hid", !emg);
	el("b_emg").classList.toggle("hid", !emg && !d.geofence_breach);
	if (emg) {
		el("b_con").textContent = "KHẨN CẤP"; el("b_con").className = "pil emg";
		el("t_emg").textContent = `CẢNH BÁO KHẨN CẤP: ${d.emergency_reason || "Vật cản quá gần!"}`;
	} else if (d.geofence_breach) {
		el("b_con").textContent = "NGOÀI VÙNG"; el("b_con").className = "pil wrn";
		el("t_emg").textContent = `CẢNH BÁO GPS: Đã rời khỏi vùng an toàn (${fmt(g.home_distance_m, 0)} m)`;
	} else if (warnings.length > 0) {
		el("b_con").textContent = `Hoạt động (${warnings.length} cảnh báo)`; el("b_con").className = "pil wrn";
	} else {
		el("b_con").textContent = "Hệ thống ổn định"; el("b_con").className = "pil ok";
	}

	// Ultrasonic card
	el("u_dst").textContent = dist !== null && dist !== undefined ? `${fmt(dist, 2)} m` : "-- m";
	el("u_beam").textContent = us.beam_angle_deg ?? 30;
	el("u_thr").textContent = `${fmt(us.emergency_distance_m ?? 1.0, 2)}m`;
	const pct = dist != null ? Math.min(100, Math.max(0, (dist / 4.0) * 100)) : 0;
	el("u_bar").style.width = pct + "%";
	el("u_bar").style.background = dist == null ? "#64748b" : (dist < (us.emergency_distance_m ?? 1.0) ? "#ef4444" : (dist < 2.2 ? "#f59e0b" : "#10b981"));
	el("u_mrk").style.left = Math.min(100, Math.max(0, ((us.emergency_distance_m ?? 1.0) / 4.0) * 100)) + "%";
	el("u_tag").textContent = dist == null ? "Mất tín hiệu" : (dist < (us.emergency_distance_m ?? 1.0) ? "Khẩn cấp" : (dist < 2.2 ? "Chú ý" : "An toàn"));
	el("u_tag").className = "tag " + (dist == null ? "wrn" : (dist < (us.emergency_distance_m ?? 1.0) ? "dng" : (dist < 2.2 ? "wrn" : "ok")));

	// Obstacles + active distance mode
	const DMODE_NOTES = {
		ultrasonic_only: "Chỉ dùng HC-SR04 cho cảnh báo khẩn cấp — bỏ qua ước lượng camera, hạn chế tối đa cảnh báo giả.",
		camera_only: "Chỉ dùng Camera AI ước lượng (lọc EMA + xác nhận 2 frame liên tiếp), bỏ qua siêu âm.",
		auto_fusion: "Ưu tiên HC-SR04 (giữ mẫu 0.8s khi mất echo ngắn); chỉ fallback camera khi mất tín hiệu siêu âm hẳn.",
	};
	const activeDmode = d.distance_mode || "ultrasonic_only";
	document.querySelectorAll("[data-dmode]").forEach((b) => {
		b.classList.toggle("act", b.dataset.dmode === activeDmode);
	});
	el("dmode_note").textContent = DMODE_NOTES[activeDmode] || "";

	const obs = d.obstacles || [];
	const lanVi = { left: "Trái", center: "Giữa", right: "Phải" };
	const srcTag = {
		ultrasonic_only: "US",
		camera_only: "CAM",
		fused_us_cam: "US+CAM",
		"fused_us+cam": "US+CAM",
		us_hold: "US*",
		no_distance: "--",
	};
	const obsHtml = obs.length
		? obs.map((o) => {
			const dmTxt = (o.distance_m !== null && o.distance_m !== undefined) ? `${fmt(o.distance_m, 2)}m` : "--";
			const sLbl = srcTag[o.source] || o.source || "";
			return `
			<div class="obs_i ${o.is_emergency ? "emg" : ""}">
				<div><strong>${o.track_id >= 0 ? "#" + o.track_id + " " : ""}${esc(o.class_name)}</strong> · ${lanVi[o.lane] || o.lane} <span class="mut">(${Math.round((o.confidence || 0) * 100)}% · ${esc(sLbl)})</span></div>
				<strong>${dmTxt}</strong>
			</div>`;
		}).join("")
		: `<div class="mut">Chưa có vật cản trong khung hình.</div>`;
	el("l_obs").innerHTML = obsHtml;
	el("l_obs2").innerHTML = obsHtml;
	el("o_cnt").textContent = obs.length;
	el("o_cnt2").textContent = obs.length;

	// Alert badge
	const unacked = d.unacked_alerts ?? 0;
	el("bdg_alr").textContent = unacked;
	el("bdg_alr").className = unacked > 0 ? "bdg dng" : "bdg";

	// Radar & Map
	drawRadar(obs);
	updateGpsUI(g, d.geofence_breach);

	// Auto voice guidance sync (Task 2: single audio output — never double-speak if Pi speaker already played!)
	const tts = d.tts || {};
	const hasNewTtsId = Boolean(tts.last_id && tts.last_id !== St.lastSpokenTtsId);
	const isUrgentVoice = (["emergency", "sos", "stop", "priority", "caregiver", "sos_ack"].includes(tts.last_priority));
	if (tts.mode === "emergency") {
		el("p_st").textContent = "KHẨN CẤP (BÍP)";
		el("p_st").className = "tag dng";
		el("tts_last").textContent = `Chế độ khẩn cấp (<1.0m): Dừng lại + bíp 700Hz (${fmt(tts.beep_interval_s, 2)}s/lần)`;
		if (hasNewTtsId && St.lastSpokenTtsId !== 0 && isUrgentVoice && tts.last_text && !tts.hardware_played) {
			// Ensure Fall SOS / GPS Geofence voice alerts still speak on browser fallback even during obstacle emergency
			speakBrowser(tts.last_text, tts.last_priority);
		}
		if (hasNewTtsId) St.lastSpokenTtsId = tts.last_id;
		if (!tts.hardware_played && !tts.beep_hardware_played) {
			if (!isUrgentVoice) {
				try { window.speechSynthesis?.cancel(); } catch (_) {}
			}
			const nowMs = Date.now();
			const ivMs = Math.max(500, Math.min(1000, (tts.beep_interval_s || 0.75) * 1000));
			if (St.browserVoice && nowMs - St.lastBeepMs >= ivMs) {
				St.lastBeepMs = nowMs;
				playEmergencyBeep(700, 0.13);
			}
		}
	} else {
		if (tts.last_text) {
			el("tts_last").textContent = `Dẫn hướng gần nhất (${tts.hardware_played ? "Loa Pi" : "Trình duyệt"}): "${tts.last_text}"`;
		}
		if (tts.last_id && tts.last_id !== St.lastSpokenTtsId) {
			if (St.lastSpokenTtsId !== 0 && tts.last_text && !tts.hardware_played) {
				el("p_st").textContent = "Đang đọc";
				el("p_st").className = "tag inf";
				speakBrowser(tts.last_text, tts.last_priority || "normal");
				setTimeout(() => {
					el("p_st").textContent = St.browserVoice ? "Loa web: BẬT" : "Sẵn sàng";
					el("p_st").className = "tag ok";
				}, 1400);
			}
			St.lastSpokenTtsId = tts.last_id;
		} else {
			el("p_st").textContent = tts.hardware_played ? "Loa Pi: Đang dùng" : (St.browserVoice ? "Loa web: BẬT" : "Sẵn sàng");
			el("p_st").className = "tag ok";
		}
	}

	// Task 1: 3-Zone Free Path & TTC Bar
	const fp = d.free_path || {};
	const zd = fp.zone_distances || {};
	const zc = fp.zone_clear || {};
	[["LEFT", "fp_left", "fp_left_d"], ["CENTER", "fp_center", "fp_center_d"], ["RIGHT", "fp_right", "fp_right_d"]].forEach(([z, boxId, valId]) => {
		const isClr = zc[z] !== false;
		const distZ = zd[z];
		el(boxId).className = `fp-z ${isClr ? "clear" : "blocked"}`;
		el(valId).textContent = distZ != null ? `${fmt(distZ, 1)}m` : "5.0m";
	});
	const dirMap = {
		CENTER: ["Hướng trống: ĐI THẲNG", "ok"],
		RIGHT: ["Gợi ý: RẼ PHẢI", "wrn"],
		LEFT: ["Gợi ý: RẼ TRÁI", "wrn"],
		STOP_OR_SLOW: ["Cả 3 hướng hẹp: ĐI CHẬM / DỪNG", "dng"],
	};
	const [dirTxt, dirCls] = dirMap[fp.free_direction] || dirMap.CENTER;
	el("fp_dir").textContent = dirTxt;
	el("fp_dir").className = `tag ${dirCls}`;
	const prio = fp.priority || "NONE";

	// On-demand VLM Scene Description (qwen2.5vl:3b toggle button & status line)
	const vlm = d.vlm || {};
	const vlmBtn = el("b_vlm_toggle");
	const vlmSt = el("vlm_state");
	const vlmTxt = el("vlm_txt");
	if (vlmBtn && vlmSt && vlmTxt) {
		if (vlm.running || vlm.active) {
			vlmBtn.textContent = "Tắt VLM";
			vlmBtn.className = "btn sm dng";
			vlmSt.textContent = "VLM: ĐANG MÔ TẢ...";
			vlmSt.className = "tag inf";
		} else {
			vlmBtn.textContent = "Mô tả VLM";
			vlmBtn.className = "btn sm pri";
			if (vlm.last_fallback) {
				vlmSt.textContent = "VLM: FALLBACK";
				vlmSt.className = "tag wrn";
			} else if (vlm.last_text) {
				vlmSt.textContent = `VLM: ${fmt(vlm.last_latency_s, 1)}s`;
				vlmSt.className = "tag ok";
			} else {
				vlmSt.textContent = "VLM: TẮT";
				vlmSt.className = "tag";
			}
		}
		if (vlm.last_text) {
			vlmTxt.textContent = vlm.last_text;
		} else if (vlm.last_error) {
			vlmTxt.textContent = `Lỗi VLM: ${vlm.last_error}`;
		}
	}
	el("fp_prio").textContent = `Mức: ${prio}`;
	el("fp_prio").className = `tag ${prio === "P0" ? "dng" : (prio === "P1" ? "wrn" : (prio === "P2" ? "inf" : ""))}`;
	el("fp_ttc").textContent = (fp.top_ttc_sec != null && Number.isFinite(fp.top_ttc_sec)) ? `TTC: ${fmt(fp.top_ttc_sec, 1)}s` : "TTC: ∞";

	// Task 1: IMU MPU-6050 & Fall Detection FSM + Red SOS Popup + 3D Pose
	const imu = d.imu || {};
	const dispP = imu.display_pitch_deg ?? imu.pitch_deg;
	const dispR = imu.display_roll_deg ?? imu.roll_deg;
	const dispY = imu.display_yaw_deg ?? imu.yaw_deg;
	el("imu_p").textContent = `${fmt(dispP, 1)}°`;
	el("imu_r").textContent = `${fmt(dispR, 1)}°`;
	if (el("imu_y")) el("imu_y").textContent = `${fmt(dispY, 1)}°`;
	if (el("imu_h")) el("imu_h").textContent = `${fmt(imu.est_height_m ?? imu.box_height_m ?? 1.0, 2)}m`;
	// Prominent Height Hero Readout
	{
		const baseH = Number(imu.box_height_m ?? 1.0);
		const estH = Math.max(0, Number(imu.est_height_m ?? baseH));
		const minH = Math.max(0, Number(imu.min_height_m ?? estH));
		const dz = Number(imu.dz_m ?? 0);
		const lowThr = Number(imu.low_height_threshold_m ?? 0.50);
		const hero = el("imu_h_hero");
		const editingThr = (document.activeElement === el("rng_imu_fall_thr") || document.activeElement === el("inp_imu_fall_thr"));
		if (!editingThr) {
			if (el("rng_imu_fall_thr")) el("rng_imu_fall_thr").value = lowThr.toFixed(2);
			if (el("inp_imu_fall_thr")) el("inp_imu_fall_thr").value = lowThr.toFixed(2);
		}
		if (el("chk_imu_fall_thr_en") && typeof imu.low_height_enabled === "boolean") {
			el("chk_imu_fall_thr_en").checked = imu.low_height_enabled;
		}
		const zone = estH < lowThr ? "danger" : (estH < lowThr + 0.20 ? "warn" : "safe");
		if (hero) hero.className = `imu-h-hero ${zone}`;
		if (el("imu_h_big")) el("imu_h_big").textContent = `${fmt(estH, 2)} m`;
		if (el("imu_h_cm")) el("imu_h_cm").textContent = `(${Math.round(estH * 100)} cm)`;
		if (el("imu_h_badge")) {
			el("imu_h_badge").textContent = zone === "danger"
				? `NGUY HIỂM (< ${Math.round(lowThr * 100)}cm)`
				: (zone === "warn" ? "HỘP THẤP" : "AN TOÀN");
			el("imu_h_badge").className = `tag imu-h-badge ${zone === "danger" ? "dng" : (zone === "warn" ? "wrn" : "ok")}`;
		}
		const maxScale = 1.5;
		if (el("imu_h_fill")) el("imu_h_fill").style.width = `${Math.max(0, Math.min(100, (estH / maxScale) * 100))}%`;
		if (el("imu_h_thr")) el("imu_h_thr").style.left = `${Math.max(0, Math.min(100, (lowThr / maxScale) * 100))}%`;
		if (el("imu_h_thr_lbl")) el("imu_h_thr_lbl").textContent = `Ngưỡng ngã: ${fmt(lowThr, 2)}m (${Math.round(lowThr * 100)}cm)`;
		if (el("imu_h_sub")) {
			const srcTxt = imu.height_source === "free_fall+imu" ? "Rơi tự do+IMU" : "IMU";
			const holdTxt = imu.drop_hold_active ? " · Giữ mức thấp" : "";
			el("imu_h_sub").textContent = `Gốc: ${fmt(baseH, 2)}m · Δh: ${dz >= 0 ? "+" : ""}${fmt(dz, 2)}m · Thấp nhất: ${fmt(minH, 2)}m (${srcTxt}${holdTxt})`;
		}
	}
	el("imu_g").textContent = `${fmt(imu.svm_g, 2)}g`;
	if (el("b_imu_flip_v")) {
		const vs = Number(imu.vert_sign ?? 1) < 0 ? -1 : 1;
		el("b_imu_flip_v").textContent = vs < 0 ? "↕ Đổi trục lên/xuống (-)" : "↕ Đổi trục lên/xuống (+)";
		el("b_imu_flip_v").className = vs < 0 ? "btn xs dng" : "btn xs wrn";
	}
	if (el("imu_still_lbl")) {
		const isStill = Boolean(imu.stationary);
		el("imu_still_lbl").textContent = isStill ? "Đứng yên · Khử nhiễu" : "Đang chuyển động";
		el("imu_still_lbl").className = "imu-still-tag " + (isStill ? "ok" : "mov");
	}
	if (el("imu_axis_lbl")) {
		const tags = [];
		if (imu.zero_active) tags.push("Zero 3D");
		if (imu.rot_active) tags.push(`Axis det=${fmt(imu.rot_det ?? 1, 3)}`);
		el("imu_axis_lbl").textContent = tags.length ? tags.join(" · ") : "Gốc mặc định";
	}
	if (Array.isArray(imu.recorded_directions)) {
		document.querySelectorAll(".imu-dir-chip").forEach((ch) => {
			ch.classList.toggle("done", imu.recorded_directions.includes(ch.dataset.dir));
		});
	}
	if (typeof window.updateImu3D === "function") {
		window.updateImu3D(imu);
	}
	const fall = d.fall || {};
	const fState = fall.state || "NORMAL";
	el("fall_st").textContent = fState;
	el("fall_st").className = "tag " + (fState === "NORMAL" ? "ok" : (fState === "FREE_FALL" || fState === "POST_FALL_CHECK" ? "wrn" : "dng"));
	const mlf = fall.ml_fall || {};
	if (el("fall_mode_lbl")) el("fall_mode_lbl").textContent = fall.mode || "ml";
	if (el("fall_ml_p")) el("fall_ml_p").textContent = mlf.available ? (mlf.ready ? `${fmt((mlf.last_prob || 0) * 100, 1)}% (${fmt(mlf.infer_ms || 0, 0)}ms)` : `buffer ${mlf.buffer_len || 0}/${mlf.window_size || 128}`) : "FSM fallback";

	const absPitch = Math.abs(Number(imu.pitch_deg || 0)), absRoll = Math.abs(Number(imu.roll_deg || 0));
	const postureTxt = (absPitch > 55 || absRoll > 55) ? "Nghiêng mạnh / Nằm" : ((absPitch > 22 || absRoll > 22) ? "Đang cúi / Nghiêng" : "Đang đứng thẳng");
	const riskPct = Math.round(Math.max(0, Math.min(1, Number(mlf.last_prob || 0))) * 100);
	const riskLv = riskPct >= 60 ? "Cao" : (riskPct >= 30 ? "Trung bình" : "Thấp");
	const riskTagCls = riskPct >= 60 ? "dng" : (riskPct >= 30 ? "wrn" : "ok");
	if (el("fall_posture_lbl")) el("fall_posture_lbl").textContent = postureTxt;
	if (el("fall_risk_lbl")) el("fall_risk_lbl").textContent = `${riskPct}% · ${riskLv}`;
	if (el("fall_sum_posture")) el("fall_sum_posture").textContent = postureTxt;
	if (el("fall_sum_risk")) el("fall_sum_risk").textContent = `${riskPct}%`;
	if (el("fall_sum_height")) el("fall_sum_height").textContent = `${fmt(imu.estimated_height_m ?? imu.box_height_m ?? 1.0, 2)} m`;
	if (el("fall_sum_tag")) {
		el("fall_sum_tag").textContent = riskLv;
		el("fall_sum_tag").className = `tag ${riskTagCls}`;
	}

	const sosModal = el("sos-modal");
	const showSos = Boolean(fall.is_countdown || fall.sos_active);
	sosModal.classList.toggle("hid", !showSos);
	if (el("b_hdr_sos")) el("b_hdr_sos").classList.toggle("hid", !showSos && !emg);
	if (showSos) {
		if (fall.is_countdown) {
			el("sos_title").textContent = "PHÁT HIỆN TÉ NGÃ — ĐẾM NGƯỢC SOS";
			el("sos_sub").textContent = "Lắc đầu nhanh 2 lần hoặc bấm nút Hủy bên dưới nếu không sao.";
			el("sos_badge").textContent = `${Math.ceil(fall.countdown_remaining_s || 0)}s`;
			el("sos_body").classList.add("hid");
			el("sos_maps_link").classList.add("hid");
		} else {
			const ev = fall.sos_event || {};
			const gp = ev.gps || {};
			const im = ev.imu || {};
			el("sos_title").textContent = "ĐÃ KÍCH HOẠT CẢNH BÁO SOS KHẨN CẤP!";
			el("sos_sub").textContent = `Ghi nhận lúc ${ev.timestamp || "--"} · ${gp.fix ? "GPS FIX" : "Tọa độ gần nhất (chưa fix)"}`;
			el("sos_badge").textContent = "SOS";
			el("sos_body").classList.remove("hid");
			const imgEl = el("sos_img");
			const snapUrl = apiUrl(`${ev.snapshot_path || "/api/sos/latest_image"}?t=${encodeURIComponent(ev.timestamp || Date.now())}`);
			if (imgEl.dataset.ts !== (ev.timestamp || "1")) {
				imgEl.dataset.ts = ev.timestamp || "1";
				imgEl.src = snapUrl;
			}
			el("sos_meta").textContent = `GPS: ${fmt(gp.lat, 6)}, ${fmt(gp.lon, 6)} | Va đập: ${fmt(im.impact_g, 2)}g | Nghiêng: ${fmt(im.tilt_change_deg, 1)}°`;
			if (gp.maps_url) {
				el("sos_maps_link").href = gp.maps_url;
				el("sos_maps_link").classList.remove("hid");
			}
		}
	}

	// Hardware tab
	if (St.tab === "hw") renderHardwareTab(d.hardware, warnings);

	// Periodic secondary polling
	const now = Date.now();
	if (St.tab === "log" && now - St.lastLogFetch > 1200) {
		St.lastLogFetch = now;
		fetchLogs();
	}
	if (St.tab === "alr" && now - St.lastAlertFetch > 1500) {
		St.lastAlertFetch = now;
		fetchAlerts();
	}
}

function drawRadar(obs) {
	const cvs = el("c_min");
	if (!cvs) return;
	const ctx = cvs.getContext("2d"), w = cvs.width, h = cvs.height;
	const cx = w / 2, cy = h * 0.84, mr = Math.min(w, h) * 0.74;
	ctx.fillStyle = "#040711"; ctx.fillRect(0, 0, w, h);
	ctx.strokeStyle = "rgba(34,211,238,0.18)";
	for (let i = 1; i <= 4; i++) {
		ctx.beginPath(); ctx.arc(cx, cy, (mr * i) / 4, Math.PI, 0); ctx.stroke();
	}
	// Beam cone (30°)
	ctx.fillStyle = "rgba(34,211,238,0.08)";
	ctx.beginPath(); ctx.moveTo(cx, cy);
	ctx.arc(cx, cy, mr, -Math.PI / 2 - Math.PI / 12, -Math.PI / 2 + Math.PI / 12);
	ctx.closePath(); ctx.fill();

	obs.forEach((o) => {
		const r = Math.min(4, o.distance_m || 2) * (mr / 4);
		const ang = o.lane === "left" ? -0.45 : (o.lane === "right" ? 0.45 : 0);
		const px = cx + Math.sin(ang) * r;
		const py = cy - Math.cos(ang) * r;
		ctx.fillStyle = o.is_emergency ? "#ef4444" : "#f59e0b";
		ctx.beginPath(); ctx.arc(px, py, 5.5, 0, Math.PI * 2); ctx.fill();
	});
	ctx.fillStyle = "#22d3ee"; ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
}

function setMapLayer(key) {
	if (!MapRef.osm) return;
	const cfg = MAP_LAYERS[key] || MAP_LAYERS.g_road;
	St.mapLayer = key;
	if (MapRef.tile) {
		try { MapRef.osm.removeLayer(MapRef.tile); } catch (_) {}
	}
	MapRef.tile = L.tileLayer(cfg.url, {
		subdomains: cfg.subdomains,
		maxZoom: cfg.maxZoom,
		attribution: cfg.attribution,
	}).addTo(MapRef.osm);
}

function initMap() {
	if (typeof L === "undefined") {
		const mbox = el("m_osm");
		if (mbox) mbox.innerHTML = `<div style="display:grid;place-items:center;height:100%;color:#f59e0b;padding:20px;text-align:center">Không tải được thư viện bản đồ Leaflet (cần kết nối Internet để hiển thị Google Maps).</div>`;
		return;
	}
	try {
		const m = L.map("m_osm").setView([16.0738, 108.1499], 18);
		const cfg = MAP_LAYERS.g_road;
		MapRef.tile = L.tileLayer(cfg.url, {
			subdomains: cfg.subdomains,
			maxZoom: cfg.maxZoom,
			attribution: cfg.attribution,
		}).addTo(m);
		MapRef.hom = L.circle([16.0738, 108.1499], { radius: 250, color: "#10b981", fillColor: "#10b981", fillOpacity: 0.09, weight: 2 }).addTo(m);
		MapRef.trl = L.polyline([], { color: "#22d3ee", weight: 3 }).addTo(m);
		MapRef.usr = L.circleMarker([16.0738, 108.1499], { radius: 9, color: "#fff", weight: 3, fillColor: "#0891b2", fillOpacity: 1 }).addTo(m);
		MapRef.osm = m;
	} catch (_) {}
}

function updateGpsUI(g, breach) {
	el("m_crd").textContent = `GPS ${fmt(g.lat, 6)}, ${fmt(g.lng, 6)}${g.simulated ? " (mô phỏng)" : ""}`;
	const ext = el("a_gmap_ext");
	if (ext && g.lat != null && g.lng != null) {
		ext.href = `https://www.google.com/maps?q=${g.lat},${g.lng}`;
	}
	el("g_lat").textContent = fmt(g.lat, 6);
	el("g_lng").textContent = fmt(g.lng, 6);
	el("g_hdg").textContent = `${fmt(g.heading_deg, 0)}°`;
	el("g_spd").textContent = `${fmt((g.speed_mps || 0) * 3.6, 1)} km/h`;
	el("g_hom").textContent = `${fmt(g.home_distance_m, 1)} m`;
	el("g_sat").textContent = `${g.satellites ?? 0} / ${g.hdop != null ? fmt(g.hdop, 1) : "--"}`;
	el("g_tag").textContent = g.has_fix ? "GPS FIX" : (g.simulated ? "MÔ PHỎNG" : "CHỜ FIX");
	el("g_tag").className = "tag " + (g.has_fix ? "ok" : "wrn");
	el("m_gfs").textContent = breach ? "NGOÀI VÙNG AN TOÀN!" : "Trong vùng an toàn";

	if (MapRef.osm && g.lat != null && g.lng != null) {
		MapRef.usr.setLatLng([g.lat, g.lng]);
		MapRef.hom.setLatLng([g.home_lat ?? g.lat, g.home_lng ?? g.lng]);
		MapRef.hom.setRadius(g.geofence_radius_m ?? 250);
		MapRef.hom.setStyle({ color: breach ? "#ef4444" : "#10b981", fillColor: breach ? "#ef4444" : "#10b981" });
		if (Array.isArray(g.trail)) MapRef.trl.setLatLngs(g.trail);
		if (St.lockMap && St.tab === "map") MapRef.osm.panTo([g.lat, g.lng], { animate: true, duration: 0.25 });
	}
}

function renderHardwareTab(hw = {}, warnings = []) {
	const items = [hw.camera, hw.ultrasonic, hw.gps, hw.mpu6050].filter(Boolean);
	el("hw_cards").innerHTML = items.map((c) => {
		const cls = c.status === "ok" ? "ok" : (c.status === "error" ? "error" : "warning");
		const badge = c.available && !c.simulated ? `<span class="tag ok">PHẦN CỨNG THẬT</span>` : `<span class="tag wrn">WARNING / DỰ PHÒNG</span>`;
		const extras = Object.entries(c)
			.filter(([k]) => !["name", "status", "available", "simulated", "message", "last_error"].includes(k))
			.map(([k, v]) => `<div class="hw-kv"><span>${esc(k)}</span><strong>${esc(v === "" || v === null ? "--" : v)}</strong></div>`)
			.join("");
		return `
			<div class="hw-card ${cls}">
				<div class="c_hd" style="margin-bottom:4px">
					<div class="c_tt">${esc(c.name)}</div>
					${badge}
				</div>
				<div class="hw-msg">${esc(c.message)}</div>
				${extras}
			</div>`;
	}).join("");

	el("wrn_cnt_tag").textContent = `${warnings.length} cảnh báo`;
	el("wrn_cnt_tag").className = "tag " + (warnings.length ? "wrn" : "ok");
	el("wrn_list").innerHTML = warnings.length
		? warnings.map((w) => `
			<div class="obs_i" style="border-color:rgba(245,158,11,.42)">
				<div>
					<strong>[${esc(w.source)}] ${esc(w.code)}</strong>
					<div class="mut">${esc(w.message)}</div>
				</div>
				<span class="tag wrn">x${w.count}</span>
			</div>`).join("")
		: `<div class="mut">Tất cả thiết bị phần cứng &amp; AI đang hoạt động không có cảnh báo.</div>`;
}

async function fetchLogs() {
	try {
		const src = el("f_log_src").value;
		const lv = el("f_log_lv").value;
		const q = (el("f_log_q")?.value || "").trim().toLowerCase();
		const res = await apiFetch(`/api/logs?source=${encodeURIComponent(src)}&level=${encodeURIComponent(lv)}&limit=180`);
		St.logs = res.logs || [];
		const warnCnt = St.logs.filter((l) => l.lv === "WARN").length;
		const errCnt = St.logs.filter((l) => l.lv === "ERR").length;
		if (el("log_stat_total")) el("log_stat_total").textContent = St.logs.length;
		if (el("log_stat_warn")) el("log_stat_warn").textContent = warnCnt;
		if (el("log_stat_err")) el("log_stat_err").textContent = errCnt;
		const shown = q ? St.logs.filter((l) => `${l.ts} ${l.src} ${l.lv} ${l.msg}`.toLowerCase().includes(q)) : St.logs;
		const term = el("t_term");
		term.innerHTML = shown.map((l) => `
			<div class="term-ln">
				<span class="term-ts">[${esc(l.ts)}]</span>
				<span class="term-src">${esc(l.src)}</span>
				<span class="term-lv ${esc(l.lv)}">${esc(l.lv)}</span>
				<span>${esc(l.msg)}</span>
			</div>`).join("") || `<div class="mut">Không có dòng nhật ký phù hợp.</div>`;
		if (!St.logPaused) term.scrollTop = term.scrollHeight;
	} catch (_) {}
}

async function fetchAlerts() {
	try {
		const res = await apiFetch("/api/alerts");
		const items = res.items || [];
		const unacked = items.filter((a) => !a.acked);
		el("alr_cnt_lbl").textContent = `${res.unacked || 0} cảnh báo chưa xem`;
		const renderCard = (a) => `
			<div class="alr-card">
				<div class="alr-thumb">${a.snapshot ? `<img src="${a.snapshot}" alt="snapshot">` : `<span class="mut">No Snapshot</span>`}</div>
				<div class="alr-body">
					<div class="alr-top"><strong>${esc(a.class_name)} (${fmt(a.distance_m, 2)} m)</strong><span class="tag ${a.level === "dng" ? "dng" : "wrn"}">${esc(a.ts)}</span></div>
					<div class="mut">${esc(a.message)}</div>
					<div class="sb-mono">Mức độ: ${a.level === "dng" ? "Cao" : "Trung bình"} · Nguồn: ${esc(a.source)}</div>
				</div>
			</div>`;
		if (el("alr_pending_list")) {
			el("alr_pending_list").innerHTML = unacked.length
				? unacked.map(renderCard).join("")
				: `<div class="empty-state">Không có cảnh báo đang chờ xử lý.</div>`;
		}
		el("g_alr_cards").innerHTML = items.length
			? items.map(renderCard).join("")
			: `<div class="empty-state">Chưa có cảnh báo khẩn cấp nào được ghi nhận.</div>`;
	} catch (_) {}
}

async function fetchTrips() {
	const box = el("trip_list");
	if (!box) return;
	try {
		const res = await apiFetch("/api/trips?limit=50");
		const trips = Array.isArray(res.trips) ? res.trips : [];
		if (!trips.length) {
			box.innerHTML = `<div class="empty-state">Chưa có dữ liệu chuyến đi — backend bổ sung sau.</div>`;
			return;
		}
		box.innerHTML = trips.map((tr, i) => `
			<button type="button" class="hist-item" data-trip-idx="${i}">
				<div class="hist-main">
					<div class="hist-title">${esc(tr.from_name || "Điểm A")} → ${esc(tr.to_name || "Điểm B")}</div>
					<div class="hist-sub">${esc(tr.started_at || "--")} – ${esc(tr.ended_at || "--")}${tr.stop_minutes ? ` · Dừng ${esc(tr.stop_minutes)} phút` : ""}</div>
				</div>
				<span class="tag inf">${tr.distance_m != null ? `${fmt(tr.distance_m, 0)} m` : "Xem tuyến"}</span>
			</button>`).join("");
		box.querySelectorAll("[data-trip-idx]").forEach((btn) => {
			btn.addEventListener("click", () => {
				const tr = trips[Number(btn.dataset.tripIdx)];
				box.querySelectorAll(".hist-item").forEach((b) => b.classList.remove("act"));
				btn.classList.add("act");
				if (MapRef.osm && Array.isArray(tr?.points) && tr.points.length >= 2) {
					if (St.tripLine) { MapRef.osm.removeLayer(St.tripLine); St.tripLine = null; }
					St.lockMap = false;
					if (el("b_loc")) el("b_loc").textContent = "Khóa tâm: TẮT";
					St.tripLine = L.polyline(tr.points, { color: "#2563eb", weight: 4, opacity: 0.85 }).addTo(MapRef.osm);
					MapRef.osm.fitBounds(St.tripLine.getBounds(), { padding: [28, 28] });
					if (el("b_clear_trip")) el("b_clear_trip").classList.remove("hid");
				} else {
					toast("Chuyến đi này chưa có tọa độ tuyến.", "wrn");
				}
			});
		});
	} catch (_) {
		box.innerHTML = `<div class="empty-state">Chưa có dữ liệu — backend bổ sung sau.</div>`;
	}
}

async function fetchFallHistory() {
	const box = el("fall_hist_list");
	if (!box) return;
	try {
		const res = await apiFetch("/api/falls/history?limit=50");
		const events = Array.isArray(res.events) ? res.events : [];
		if (!events.length) {
			box.innerHTML = `<div class="empty-state">Chưa có dữ liệu lịch sử té ngã — backend bổ sung sau.</div>`;
			return;
		}
		box.innerHTML = events.map((ev, i) => {
			const probTxt = ev.probability != null ? `${Math.round(Number(ev.probability) * 100)}%` : "--";
			const place = ev.place_name || ((ev.lat != null && ev.lng != null) ? `${fmt(ev.lat, 5)}, ${fmt(ev.lng, 5)}` : "Chưa rõ vị trí");
			return `
				<button type="button" class="hist-item" data-fall-idx="${i}">
					<div class="hist-main">
						<div class="hist-title">${esc(place)}</div>
						<div class="hist-sub">${esc(ev.at || "--")} · Nguy cơ ${probTxt}</div>
					</div>
					<span class="tag ${ev.acked ? "ok" : "dng"}">${ev.acked ? "Đã xem" : "Xem trên bản đồ"}</span>
				</button>`;
		}).join("");
		box.querySelectorAll("[data-fall-idx]").forEach((btn) => {
			btn.addEventListener("click", () => {
				const ev = events[Number(btn.dataset.fallIdx)];
				if (!ev || ev.lat == null || ev.lng == null) {
					toast("Sự kiện này chưa có tọa độ GPS.", "wrn");
					return;
				}
				setTab("map");
				setTimeout(() => {
					if (!MapRef.osm) return;
					St.lockMap = false;
					if (el("b_loc")) el("b_loc").textContent = "Khóa tâm: TẮT";
					if (St.fallMarker) { MapRef.osm.removeLayer(St.fallMarker); St.fallMarker = null; }
					const place = ev.place_name || "Vị trí té ngã";
					St.fallMarker = L.circleMarker([ev.lat, ev.lng], { radius: 9, color: "#dc2626", fillColor: "#ef4444", fillOpacity: 0.85, weight: 2 })
						.addTo(MapRef.osm)
						.bindPopup(`<strong>${esc(place)}</strong><br>Thời gian: ${esc(ev.at || "--")}`)
						.openPopup();
					MapRef.osm.setView([ev.lat, ev.lng], 18);
				}, 130);
			});
		});
	} catch (_) {
		box.innerHTML = `<div class="empty-state">Chưa có dữ liệu — backend bổ sung sau.</div>`;
	}
}

async function loadTrainingModels() {
	const select = el("train_model");
	const badge = el("train_backend_badge");
	const modelLabel = el("train_model_label");
	const flowNote = el("train_flow_note");
	try {
		const res = await apiFetch("/api/training/models");
		const isKaggle = res.backend === "kaggle";
		St.trainingBackend = res.backend || "local";
		if (badge) {
			badge.textContent = isKaggle ? "Remote Kaggle GPU" : "Local PyTorch";
			badge.className = "tag " + (res.training_available ? (isKaggle ? "ok" : "inf") : "wrn");
		}
		if (modelLabel) {
			modelLabel.textContent = isKaggle ? "Checkpoint gốc trên Kaggle (.pt)" : "Checkpoint PyTorch (.pt)";
		}
		if (flowNote) {
			flowNote.textContent = isKaggle
				? "Tự gán nhãn: Bước 1 chạy CPU tạo ảnh duyệt nhãn → Bước 2 chạy GPU huấn luyện sau khi xác nhận. Vẽ box tay: train trực tiếp 1 mạch trên Kaggle GPU."
				: "Tự gán nhãn: tạo ảnh duyệt nhãn cục bộ trước khi huấn luyện trên máy chủ hiện tại.";
		}
		const firstAvailable = res.models.find((model) => model.available);
		select.innerHTML = res.models.length
			? res.models.map((model) => `<option value="${esc(model.id)}" ${model.available ? "" : "disabled"} ${model.id === firstAvailable?.id ? "selected" : ""}>${esc(model.name)}${model.available ? "" : " (runtime chưa sẵn sàng)"}</option>`).join("")
			: `<option value="">Không tìm thấy checkpoint PyTorch (.pt)</option>`;
		if (isKaggle) {
			el("train_runtime_note").textContent = res.training_available
				? "Kaggle API & Cloudflare Tunnel sẵn sàng. Train từ xa trên GPU Kaggle, tự export ONNX/NCNN về Pi 4."
				: "Chưa cấu hình Kaggle API (~/.kaggle/kaggle.json, BLINDNAV_KAGGLE_USERNAME, BLINDNAV_PUBLIC_URL).";
		} else {
			el("train_runtime_note").textContent = res.training_available
				? "Ultralytics/PyTorch sẵn sàng. Tác vụ chạy nền; model live hiện tại chỉ đổi sau khi train thành công."
				: "Máy chủ chưa có Ultralytics/PyTorch. Hãy cài dependencies huấn luyện trên backend trước khi bắt đầu.";
		}
		St.trainingCanTrain = res.training_available && res.models.some((model) => model.available);
		el("b_start_training").disabled = !St.trainingCanTrain || St.trainingActive;
	} catch (err) {
		select.innerHTML = `<option value="">Lỗi tải model: ${esc(err.message)}</option>`;
		if (badge) {
			badge.textContent = "Lỗi kiểm tra";
			badge.className = "tag wrn";
		}
		el("train_runtime_note").textContent = "Không tải được danh sách model: " + err.message;
		St.trainingCanTrain = false;
		St.trainingActive = false;
		el("b_start_training").disabled = true;
	}
}

const trainingReview = { id: null, index: 0, count: 0 };

function showTrainingPreview() {
	const { id, index, count } = trainingReview;
	if (!id || !count) return;
	el("train_review_image").src = apiUrl(`/api/training/jobs/${encodeURIComponent(id)}/preview/${index}`);
	el("train_review_index").textContent = `${index + 1} / ${count}`;
	el("train_review_prev").disabled = index === 0;
	el("train_review_next").disabled = index === count - 1;
}

async function submitTrainingReview(approved) {
	if (!trainingReview.id) return;
	try {
		await apiFetch(`/api/training/jobs/${encodeURIComponent(trainingReview.id)}/review`, {
			method: "POST", body: JSON.stringify({ approved }),
		});
		el("train_review_panel").hidden = true;
		trainingReview.id = null;
		await pollTrainingJob();
	} catch (err) { toast(err.message, "err"); }
}

function renderTrainingJob(job) {
	if (!job) return;
	St.trainingJobId = job.id;
	const labels = {
		queued: "Đang chờ",
		uploading_kaggle: "Đang đẩy dữ liệu lên Kaggle",
		kaggle_cpu_autolabel: "Kaggle CPU đang gán nhãn",
		extracting: "Tự gán nhãn ảnh",
		awaiting_review: "Chờ kiểm tra nhãn",
		uploading_kaggle_gpu: "Đang gửi nhãn sang Kaggle GPU",
		kaggle_gpu_queued: "Đang chờ hàng đợi Kaggle GPU",
		training: "Đang huấn luyện",
		downloading_artifact: "Đang tải model về Pi",
		completed: "Hoàn tất",
		cancelled: "Đã hủy",
		failed: "Thất bại",
	};
	const state = el("train_state");
	state.textContent = labels[job.status] || job.status;
	state.className = "tag " + (job.status === "completed" ? "ok" : (job.status === "failed" ? "dng" : (job.status === "cancelled" ? "wrn" : "inf")));
	St.trainingActive = ACTIVE_TRAINING_STATUSES.includes(job.status);
	el("train_review_panel").hidden = job.status !== "awaiting_review";
	if (job.status === "awaiting_review" && trainingReview.id !== job.id) {
		Object.assign(trainingReview, { id: job.id, index: 0, count: job.image_count });
		el("train_review_classes").textContent = (job.class_names || []).map((name, index) => `${index}: ${name}`).join(" · ");
		showTrainingPreview();
	} else if (job.status !== "awaiting_review") {
		trainingReview.id = null;
		el("train_review_image").removeAttribute("src");
	}
	el("b_start_training").disabled = !St.trainingCanTrain || St.trainingActive;
	el("train_job_message").textContent = job.error
		? `${job.message} ${job.error}`
		: job.message;
	el("train_progress_bar").style.width = `${Math.max(0, Math.min(100, job.progress || 0))}%`;
	const metrics = Object.entries(job.metrics || {}).map(([key, value]) => `${key}: ${fmt(value, 4)}`);
	const stats = [
		`Tiến độ: ${job.progress || 0}%`,
		`Epoch: ${job.epoch || 0}/${job.epochs}`,
		`Model gốc: ${job.model_name}`,
		...(job.backend ? [`Backend: ${job.backend === "kaggle" ? "Remote Kaggle GPU" : "Local PyTorch"}`] : []),
		...metrics,
	];
	if (job.trained_model_id) stats.push(`Model mới: ${job.trained_model_id}`);
	el("train_job_stats").innerHTML = stats.map((item) => `<span class="train-stat">${esc(item)}</span>`).join("");
	el("train_activation").textContent = job.activation === "activated"
		? "Model mới đã được nạp vào pipeline live."
		: job.activation === "failed"
			? `Đã lưu model mới nhưng không thể chuyển model live: ${job.activation_error}`
			: "";
	el("train_job_logs").textContent = (job.logs || []).join("\n") || "Chưa có log.";
	if (job.status === "completed") {
		loadModelsAndTrackers();
	}
}

async function pollTrainingJob() {
	try {
		const job = St.trainingJobId
			? await apiFetch(`/api/training/jobs/${encodeURIComponent(St.trainingJobId)}`).then((item) => item.job)
			: (await apiFetch("/api/training/jobs")).jobs?.[0];
		if (!job) return;
		renderTrainingJob(job);
		if (ACTIVE_TRAINING_STATUSES.includes(job.status)) {
			if (!St.trainingPollTimer) St.trainingPollTimer = setInterval(pollTrainingJob, 2000);
		} else if (St.trainingPollTimer) {
			clearInterval(St.trainingPollTimer);
			St.trainingPollTimer = null;
		}
	} catch (err) {
		el("train_job_message").textContent = `Không đọc được tiến trình: ${err.message}`;
	}
}

function newTrainingClasses() {
	return el("train_new_classes").value.split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
}

async function startTraining() {
	const files = Array.from(el("train_images").files || []);
	if (!files.length) return toast("Hãy chọn ít nhất một ảnh.", "wrn");
	const names = newTrainingClasses();
	const prompts = el("train_text_prompts").value.split(/\r?\n/).map((name) => name.trim()).filter(Boolean);
	if (prompts.length && prompts.length !== names.length) {
		return toast("Số mô tả phải bằng số class mới.", "wrn");
	}
	const button = el("b_start_training");
	button.disabled = true;
	button.textContent = "Đang tải ảnh...";
	const form = new FormData();
	files.forEach((file) => form.append("images", file, file.name));
	form.append("model_id", el("train_model").value);
	form.append("epochs", el("train_epochs").value);
	form.append("imgsz", el("train_imgsz").value);
	form.append("new_classes", JSON.stringify(names));
	form.append("text_prompts", JSON.stringify(prompts));
	try {
		const response = await fetch(apiUrl("/api/training/jobs"), { method: "POST", body: form });
		const data = await response.json();
		if (!response.ok || data.ok === false) {
			throw new Error(data.error || data.detail || `HTTP ${response.status}`);
		}
		St.trainingJobId = data.job.id;
		renderTrainingJob(data.job);
		toast(`Đã nhận ${files.length} ảnh. Fine-tuning chạy nền.`, "ok");
		if (St.trainingPollTimer) clearInterval(St.trainingPollTimer);
		St.trainingPollTimer = setInterval(pollTrainingJob, 2000);
	} catch (err) {
		el("train_job_message").textContent = `Không thể bắt đầu fine-tuning: ${err.message}`;
		toast(err.message, "err");
	} finally {
		button.disabled = !St.trainingCanTrain || St.trainingActive;
		button.textContent = "Bắt đầu fine-tuning";
	}
}

/* ===== WEBSOCKET + FALLBACK POLLING ===== */
function connectWS() {
	const wsHost = API_BASE ? new URL(API_BASE).host : location.host;
	const proto = (API_BASE ? new URL(API_BASE).protocol : location.protocol) === "https:" ? "wss" : "ws";
	try {
		const ws = new WebSocket(`${proto}://${wsHost}/ws/telemetry`);
		St.ws = ws;
		ws.onopen = () => {
			if (St.pollTimer) { clearInterval(St.pollTimer); St.pollTimer = null; }
			if (!St.models.length || !St.trackers.length) loadModelsAndTrackers();
		};
		ws.onmessage = (ev) => {
			try { updateUI(JSON.parse(ev.data)); } catch (_) {}
		};
		ws.onclose = () => {
			el("b_con").textContent = "Mất kết nối API";
			el("b_con").className = "pil emg";
			el("sb_api").textContent = "OFFLINE";
			el("sb_api").style.color = "#ef4444";
			if (!St.pollTimer) {
				St.pollTimer = setInterval(async () => {
					try {
						const res = await apiFetch("/api/status");
						updateUI(res.data);
					} catch (_) {}
				}, 1500);
			}
			setTimeout(connectWS, 2500);
		};
	} catch (_) {
		setTimeout(connectWS, 3000);
	}
}

async function reconnectHardware() {
	toast("Đang thử kết nối lại Camera, HC-SR04, GPS...", "wrn");
	try {
		await apiFetch("/api/hardware/reconnect", { method: "POST" });
		const res = await apiFetch("/api/status");
		updateUI(res.data);
		toast("Đã hoàn tất kiểm tra lại phần cứng.", "ok");
	} catch (err) {
		toast("Lỗi kết nối lại: " + err.message, "err");
	}
}

function mountImu3DTo(slotId) {
	const card = el("imu_3d_card");
	const slot = el(slotId);
	if (card && slot && card.parentElement !== slot) {
		slot.appendChild(card);
		setTimeout(() => window.dispatchEvent(new Event("resize")), 40);
	}
}

function setCfgSubtab(sub) {
	document.querySelectorAll(".subtab").forEach((b) => b.classList.toggle("act", b.dataset.subtab === sub));
	document.querySelectorAll(".subpg").forEach((p) => p.classList.toggle("act", p.id === `cfg_sub_${sub}`));
	if (sub === "ai") {
		loadModelsAndTrackers();
		loadTrainingModels();
		pollTrainingJob();
	}
	if (sub === "imu") {
		mountImu3DTo("imu_cal_3d_slot");
	}
}

function setTab(t) {
	St.tab = t;
	el("pg_ttl").textContent = Titles[t] || "BlindNav Edge";
	el("sidebar").classList.remove("open");
	document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("act", b.dataset.tab === t));
	document.querySelectorAll(".pg").forEach((p) => p.classList.toggle("act", p.id === `p_${t}`));
	if (t === "map") {
		if (MapRef.osm) setTimeout(() => MapRef.osm.invalidateSize(), 90);
		fetchTrips();
	}
	if (t === "fall") {
		mountImu3DTo("fall_3d_slot");
		fetchFallHistory();
		window.dispatchEvent(new Event("resize"));
	}
	if (t === "hw" && St.lastTel) renderHardwareTab(St.lastTel.hardware, St.lastTel.warnings);
	if (t === "log") fetchLogs();
	if (t === "alr") fetchAlerts();
	if (t === "cfg") {
		loadSettings();
		const activeSub = document.querySelector(".subtab.act")?.dataset?.subtab;
		if (activeSub === "imu") mountImu3DTo("imu_cal_3d_slot");
	}
}

function init() {
	resizeBg();
	window.addEventListener("resize", resizeBg);
	window.addEventListener("pointermove", (e) => {
		if (isEmptyBgTarget(e.target)) spawnAgDot(e.clientX, e.clientY);
	}, { passive: true });
	window.addEventListener("touchmove", (e) => {
		const t = e.touches && e.touches[0];
		if (t && isEmptyBgTarget(e.target)) spawnAgDot(t.clientX, t.clientY);
	}, { passive: true });

	initMap();
	loadModelsAndTrackers().then((ok) => {
		if (!ok) setTimeout(() => loadModelsAndTrackers(), 2500);
	});
	loadSettings();
	connectWS();

	// Video image graceful fallback (attached after API calls so MJPEG never delays initial load)
	const vImg = el("v_img");
	vImg.addEventListener("error", () => {
		el("v_ph").classList.remove("hid");
		setTimeout(() => { vImg.src = apiUrl(`/api/video_feed?t=${Date.now()}`); }, 2500);
	});
	vImg.addEventListener("load", () => el("v_ph").classList.add("hid"));
	setTimeout(() => { vImg.src = apiUrl("/api/video_feed"); }, 120);

	// Nav & controls
	document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
	document.querySelectorAll(".subtab").forEach((b) => b.addEventListener("click", () => setCfgSubtab(b.dataset.subtab)));
	el("b_menu").addEventListener("click", () => el("sidebar").classList.toggle("open"));
	if (el("b_go_fall")) el("b_go_fall").addEventListener("click", () => setTab("fall"));
	if (el("b_hdr_sos")) el("b_hdr_sos").addEventListener("click", () => setTab("fall"));
	if (el("b_refresh_trips")) el("b_refresh_trips").addEventListener("click", fetchTrips);
	if (el("b_clear_trip")) el("b_clear_trip").addEventListener("click", () => {
		if (St.tripLine && MapRef.osm) { MapRef.osm.removeLayer(St.tripLine); St.tripLine = null; }
		el("b_clear_trip").classList.add("hid");
	});
	if (el("b_refresh_falls")) el("b_refresh_falls").addEventListener("click", fetchFallHistory);
	if (el("f_log_q")) el("f_log_q").addEventListener("input", fetchLogs);
	if (el("b_log_pause")) el("b_log_pause").addEventListener("click", () => {
		St.logPaused = !St.logPaused;
		el("b_log_pause").textContent = St.logPaused ? "Tiếp tục cuộn" : "Tạm dừng cuộn";
	});
	el("b_thm").addEventListener("click", () => {
		St.theme = St.theme === "dark" ? "light" : "dark";
		document.documentElement.setAttribute("data-theme", St.theme);
		el("t_thm").textContent = St.theme === "dark" ? "Chế độ Sáng" : "Chế độ Tối";
	});
	el("speaker_volume").addEventListener("input", (event) => setSpeakerVolume(event.target.value));
	el("speaker_volume").addEventListener("change", async (event) => {
		try {
			await apiFetch("/api/settings", {
				method: "PUT", body: JSON.stringify({ speaker_volume: Number(event.target.value) }),
			});
			toast("Đã lưu âm lượng loa.", "ok");
		} catch (err) {
			toast("Không lưu được âm lượng: " + err.message, "err");
			await loadSettings();
		}
	});
	el("sel_map_layer").addEventListener("change", (e) => setMapLayer(e.target.value));

	// AI controls
	el("b_apply_ai").addEventListener("click", applyModelAndTracker);
	el("b_reload_models").addEventListener("click", () => loadModelsAndTrackers(true));
	el("r_conf").addEventListener("input", () => { el("v_conf").textContent = fmt(el("r_conf").value, 2); });
	el("r_nms").addEventListener("input", () => { el("v_nms").textContent = fmt(el("r_nms").value, 2); });
	el("b_save_thr").addEventListener("click", async () => {
		try {
			await apiFetch("/api/settings", {
				method: "PUT",
				body: JSON.stringify({
					conf_threshold: parseFloat(el("r_conf").value),
					nms_threshold: parseFloat(el("r_nms").value),
				}),
			});
			toast("Đã cập nhật ngưỡng Confidence / NMS!", "ok");
		} catch (err) { toast(err.message, "err"); }
	});

	// Fine-tuning controls must be wired during startup, not after saving AI thresholds.
	el("train_review_prev").addEventListener("click", () => {
		if (trainingReview.index > 0) { trainingReview.index--; showTrainingPreview(); }
	});
	el("train_review_next").addEventListener("click", () => {
		if (trainingReview.index + 1 < trainingReview.count) { trainingReview.index++; showTrainingPreview(); }
	});
	el("train_review_approve").addEventListener("click", () => submitTrainingReview(true));
	el("train_review_cancel").addEventListener("click", () => submitTrainingReview(false));
	el("train_images").addEventListener("change", (event) => {
		const files = Array.from(event.target.files || []);
		if (!files.length) {
			el("train_image_summary").textContent = "Có thể chọn tối đa 200 ảnh JPG, PNG, BMP hoặc WebP. Nhãn được tạo tự động từ model đã chọn.";
			return;
		}
		const preview = files.slice(0, 4).map((file) => file.name).join(", ");
		const suffix = files.length > 4 ? ` và ${files.length - 4} ảnh khác` : "";
		el("train_image_summary").textContent = `Đã chọn ${files.length} ảnh: ${preview}${suffix}`;
	});
	el("b_start_training").addEventListener("click", startTraining);

	// Camera actions
	el("sel_cam_mode").addEventListener("change", async (e) => {
		try {
			const res = await apiFetch("/api/hardware/camera/source", {
				method: "POST",
				body: JSON.stringify({ mode: e.target.value }),
			});
			toast(res.camera.message, res.camera.simulated ? "wrn" : "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_snp").addEventListener("click", () => {
		const a = document.createElement("a");
		a.href = apiUrl(`/api/snapshot?t=${Date.now()}`);
		a.download = `blindnav_${Date.now()}.jpg`;
		a.click();
	});
	el("b_ful").addEventListener("click", () => {
		const box = el("v_wrp");
		if (document.fullscreenElement) document.exitFullscreen();
		else box.requestFullscreen?.();
	});

	// Distance mode 3-way selector
	document.querySelectorAll("[data-dmode]").forEach((b) => b.addEventListener("click", async () => {
		try {
			const res = await apiFetch("/api/distance/mode", {
				method: "POST",
				body: JSON.stringify({ mode: b.dataset.dmode }),
			});
			document.querySelectorAll("[data-dmode]").forEach((x) => x.classList.toggle("act", x === b));
			toast(res.label || "Đã đổi chế độ đo khoảng cách.", "ok");
		} catch (err) { toast(err.message, "err"); }
	}));

	// Quick scenarios
	document.querySelectorAll("[data-scn]").forEach((b) => b.addEventListener("click", async () => {
		try {
			await apiFetch("/api/hardware/simulate", {
				method: "POST",
				body: JSON.stringify({ scenario: b.dataset.scn }),
			});
			toast(`Đã kích hoạt kịch bản: ${b.dataset.scn}`, b.dataset.scn === "normal" ? "ok" : "wrn");
		} catch (err) { toast(err.message, "err"); }
	}));

	// Task 1: Fall Detection SOS actions
	const simSos = async (action) => {
		try {
			await apiFetch("/api/sos/simulate", { method: "POST", body: JSON.stringify({ action }) });
			toast(action === "head_shake" ? "Đã mô phỏng lắc đầu hủy SOS." : "Đã kích hoạt mô phỏng té ngã (đếm ngược 10s).", action === "head_shake" ? "ok" : "wrn");
		} catch (err) { toast(err.message, "err"); }
	};
	el("b_sim_fall").addEventListener("click", () => simSos("fall"));
	el("b_imu_fall").addEventListener("click", () => simSos("fall"));
	el("b_imu_shake").addEventListener("click", () => simSos("head_shake"));
	el("b_sos_cancel").addEventListener("click", async () => {
		try {
			await apiFetch("/api/sos/cancel", { method: "POST" });
			el("sos-modal").classList.add("hid");
			toast("Đã hủy cảnh báo SOS.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});

	// Inline low-height fall threshold controls on MPU-6050 card
	const rngFallThr = el("rng_imu_fall_thr");
	const inpFallThr = el("inp_imu_fall_thr");
	const chkFallThrEn = el("chk_imu_fall_thr_en");
	const btnFallThrSave = el("b_imu_fall_thr_save");
	const syncFallThr = (val) => {
		const v = Math.max(0.15, Math.min(1.50, Number(val) || 0.50));
		if (rngFallThr) rngFallThr.value = v.toFixed(2);
		if (inpFallThr) inpFallThr.value = v.toFixed(2);
		if (el("imu_h_thr")) el("imu_h_thr").style.left = `${Math.max(0, Math.min(100, (v / 1.5) * 100))}%`;
		if (el("imu_h_thr_lbl")) el("imu_h_thr_lbl").textContent = `Ngưỡng ngã: ${v.toFixed(2)}m (${Math.round(v * 100)}cm)`;
		if (typeof window.setImu3DDangerThreshold === "function") window.setImu3DDangerThreshold(v);
		return v;
	};
	if (rngFallThr) rngFallThr.addEventListener("input", () => syncFallThr(rngFallThr.value));
	if (inpFallThr) inpFallThr.addEventListener("input", () => syncFallThr(inpFallThr.value));
	if (btnFallThrSave) {
		btnFallThrSave.addEventListener("click", async () => {
			const thr = syncFallThr(inpFallThr?.value ?? rngFallThr?.value ?? 0.50);
			const enabled = chkFallThrEn ? Boolean(chkFallThrEn.checked) : true;
			try {
				await apiFetch("/api/settings", {
					method: "PUT",
					body: JSON.stringify({ fall_low_height_m: thr, fall_low_height_enabled: enabled }),
				});
				if (el("cfg_fall_low_h")) el("cfg_fall_low_h").value = thr.toFixed(2);
				if (el("cfg_fall_low_h_en")) el("cfg_fall_low_h_en").value = String(enabled);
				toast(`Đã lưu ngưỡng té ngã: ${thr.toFixed(2)}m (${Math.round(thr * 100)}cm) — ${enabled ? "BẬT" : "TẮT"}.`, "ok");
			} catch (err) {
				toast("Lỗi lưu ngưỡng té ngã: " + err.message, "err");
			}
		});
	}

	// IMU 3D Zero & Guided Multi-Direction Calibration Wizard ("Set trục / Reset")
	if (el("b_imu_flip_v")) {
		el("b_imu_flip_v").addEventListener("click", async () => {
			const flipAi = Boolean(el("chk_imu_flip_ai")?.checked);
			try {
				const res = await apiFetch("/api/imu/flip_vertical", {
					method: "POST",
					body: JSON.stringify({ flip_ai_axis: flipAi }),
				});
				if (res.imu && typeof window.updateImu3D === "function") window.updateImu3D(res.imu);
				const vs = res.vert_sign < 0 ? "ĐẢO CHIỀU (-)" : "BÌNH THƯỜNG (+)";
				toast(
					res.flip_ai_axis
						? `Đã đổi trục lên/xuống → ${vs} và lật 180° trục +Y cho AI té ngã (det=${res.rot_det}).`
						: `Đã đổi chiều lên/xuống 3D → ${vs}.`,
					"ok",
				);
			} catch (err) { toast("Lỗi đổi trục lên/xuống: " + err.message, "err"); }
		});
	}
	if (el("b_imu_zero")) {
		el("b_imu_zero").addEventListener("click", async () => {
			const applyToAi = Boolean(el("chk_imu_zero_ai")?.checked);
			try {
				const res = await apiFetch("/api/imu/set_zero", {
					method: "POST",
					body: JSON.stringify({ apply_to_ai: applyToAi }),
				});
				if (res.imu && typeof window.updateImu3D === "function") window.updateImu3D(res.imu);
				toast(applyToAi ? "Đã đặt Zero 3D & xoay luôn trục AI 1 bước (Rodrigues)." : "Đã đặt tư thế hiện tại làm Zero 3D (Pitch/Roll/Yaw = 0°).", "ok");
			} catch (err) { toast("Lỗi đặt Zero: " + err.message, "err"); }
		});
	}
	if (el("b_imu_reset_zero")) {
		el("b_imu_reset_zero").addEventListener("click", async () => {
			try {
				const res = await apiFetch("/api/imu/reset_zero", { method: "POST" });
				if (res.imu && typeof window.updateImu3D === "function") window.updateImu3D(res.imu);
				toast("Đã reset góc gốc 3D về mặc định theo mpu_axis.json.", "ok");
			} catch (err) { toast("Lỗi reset gốc: " + err.message, "err"); }
		});
	}
	const calPanel = el("imu_cal_panel");
	const calDesc = el("imu_cal_desc");
	const calStatus = el("imu_cal_status");
	const btnDirOk = el("b_imu_dir_ok");
	const btnDirApply = el("b_imu_dir_apply");
	const btnDirReset = el("b_imu_dir_reset");
	const rngHeight = el("rng_imu_height");
	const inpHeight = el("inp_imu_height");
	const btnHeightSet = el("b_imu_height_set");

	const WIZARD_STEPS = [
		{
			dir: "zero",
			btn: "Set OK (Bước 0: Về 0)",
			desc: "<b>Bước 0 — Đặt đứng yên &amp; Set độ cao:</b> Đặt hộp đứng yên hoàn toàn ở độ cao đã nhập phía trên rồi bấm <b>Set OK</b> để đưa về 0°/0°/0° và khử nhiễu trôi gyro.",
		},
		{
			dir: "front",
			btn: "Set OK (↑ Hướng TRƯỚC)",
			desc: "<b>Bước 1 — Hướng TRƯỚC (úp mặt hộp):</b> Đưa hộp nghiêng về phía <b>TRƯỚC 45°–90°</b> so với phương thẳng đứng, giữ yên rồi bấm <b>Set OK</b>.",
		},
		{
			dir: "back",
			btn: "Set OK (↓ Hướng SAU)",
			desc: "<b>Bước 2 — Hướng SAU (ngửa mặt hộp):</b> Đưa hộp nghiêng về phía <b>SAU 45°–90°</b> so với phương thẳng đứng, giữ yên rồi bấm <b>Set OK</b>.",
		},
		{
			dir: "right",
			btn: "Set OK (→ Hướng PHẢI)",
			desc: "<b>Bước 3 — Hướng PHẢI:</b> Đưa hộp nghiêng sang bên <b>PHẢI 45°–90°</b> so với phương thẳng đứng, giữ yên rồi bấm <b>Set OK</b>.",
		},
		{
			dir: "left",
			btn: "Set OK (← Hướng TRÁI)",
			desc: "<b>Bước 4 — Hướng TRÁI:</b> Đưa hộp nghiêng sang bên <b>TRÁI 45°–90°</b> so với phương thẳng đứng, giữ yên rồi bấm <b>Set OK</b>.",
		},
	];
	let curWizIdx = 0;

	const selectWizDir = (dir) => {
		const idx = WIZARD_STEPS.findIndex((s) => s.dir === dir);
		curWizIdx = idx >= 0 ? idx : 0;
		const st = WIZARD_STEPS[curWizIdx];
		document.querySelectorAll(".imu-dir-chip").forEach((ch) => {
			ch.classList.toggle("act", ch.dataset.dir === st.dir);
		});
		if (calDesc) calDesc.innerHTML = st.desc;
		if (btnDirOk) btnDirOk.textContent = st.btn;
	};

	const syncHeightInputs = (val) => {
		const h = Math.max(0, Math.min(3.0, Number(val) || 0));
		if (rngHeight) rngHeight.value = String(Math.min(2.5, h));
		if (inpHeight) inpHeight.value = h.toFixed(2);
		if (typeof window.setImu3DHeight === "function") window.setImu3DHeight(h);
		return h;
	};
	if (rngHeight) rngHeight.addEventListener("input", () => syncHeightInputs(rngHeight.value));
	if (inpHeight) inpHeight.addEventListener("input", () => syncHeightInputs(inpHeight.value));
	if (btnHeightSet) {
		btnHeightSet.addEventListener("click", async () => {
			const h = syncHeightInputs(inpHeight?.value ?? rngHeight?.value ?? 1.0);
			try {
				const res = await apiFetch("/api/imu/set_height", {
					method: "POST",
					body: JSON.stringify({ height_m: h }),
				});
				if (res.imu && typeof window.updateImu3D === "function") window.updateImu3D(res.imu);
				toast(`Đã lưu độ cao hộp gốc: ${fmt(res.box_height_m, 2)} m.`, "ok");
			} catch (err) { toast("Lỗi lưu độ cao: " + err.message, "err"); }
		});
	}

	if (el("b_imu_wizard") && calPanel) {
		el("b_imu_wizard").addEventListener("click", () => {
			calPanel.classList.toggle("hid");
			if (!calPanel.classList.contains("hid")) {
				const h = Number(St.lastTel?.imu?.box_height_m ?? inpHeight?.value ?? 1.0);
				syncHeightInputs(h);
				selectWizDir("zero");
			}
		});
	}
	if (el("b_imu_cal_close") && calPanel) {
		el("b_imu_cal_close").addEventListener("click", () => calPanel.classList.add("hid"));
	}
	document.querySelectorAll(".imu-dir-chip").forEach((ch) => {
		ch.addEventListener("click", () => selectWizDir(ch.dataset.dir));
	});

	if (btnDirOk) {
		btnDirOk.addEventListener("click", async () => {
			const st = WIZARD_STEPS[curWizIdx];
			const h = Math.max(0, Math.min(3.0, Number(inpHeight?.value ?? 1.0) || 1.0));
			btnDirOk.disabled = true;
			if (calStatus) calStatus.textContent = `Đang lấy mẫu '${st.dir.toUpperCase()}' (~1.2s), hãy giữ yên hộp...`;
			try {
				const res = await apiFetch("/api/imu/calibrate_direction", {
					method: "POST",
					body: JSON.stringify({ direction: st.dir, height_m: st.dir === "zero" ? h : null, duration_s: 1.2 }),
				});
				if (res.imu && typeof window.updateImu3D === "function") window.updateImu3D(res.imu);
				if (Array.isArray(res.recorded_directions)) {
					document.querySelectorAll(".imu-dir-chip").forEach((ch) => {
						ch.classList.toggle("done", res.recorded_directions.includes(ch.dataset.dir));
					});
				}
				const extra = st.dir === "zero"
					? `Đã về 0 & khử nhiễu gyro (h=${fmt(res.box_height_m, 2)}m, mẫu=${res.samples})`
					: `Đã ghi ${st.dir.toUpperCase()} (nghiêng ${fmt(res.tilt_deg, 1)}°, trục ${res.dominant_axis})`;
				if (calStatus) calStatus.textContent = `${extra}${res.simulated ? " [mô phỏng]" : ""}.`;
				toast(extra, "ok");
				if (curWizIdx < WIZARD_STEPS.length - 1) {
					selectWizDir(WIZARD_STEPS[curWizIdx + 1].dir);
				} else if (calDesc) {
					calDesc.innerHTML = "<b>Hoàn tất các hướng!</b> Kiểm tra xoay hộp trên mô hình 3D rồi bấm <b>Lưu trục vào AI</b> để ghi vào <code>mpu_axis.json</code>.";
				}
			} catch (err) {
				if (calStatus) calStatus.textContent = `Lỗi: ${err.message}`;
				toast("Lỗi Set trục: " + err.message, "err");
			} finally {
				btnDirOk.disabled = false;
			}
		});
	}
	if (btnDirApply) {
		btnDirApply.addEventListener("click", async () => {
			const h = Math.max(0, Math.min(3.0, Number(inpHeight?.value ?? 1.0) || 1.0));
			btnDirApply.disabled = true;
			try {
				const res = await apiFetch("/api/imu/calibrate_direction", {
					method: "POST",
					body: JSON.stringify({ direction: "apply", height_m: h, duration_s: 0.2 }),
				});
				if (res.imu && typeof window.updateImu3D === "function") window.updateImu3D(res.imu);
				if (calStatus) calStatus.textContent = `Đã lưu! Up=${res.dominant_up_axis}, Fwd=${res.fwd_axis || "-"}, det=${res.det}, h=${fmt(res.box_height_m, 2)}m (đã backup mpu_axis.json & cập nhật nóng AI).`;
				toast(`Đã lưu trục vào AI (det=${res.det}).`, "ok");
			} catch (err) {
				if (calStatus) calStatus.textContent = `Lỗi lưu: ${err.message}`;
				toast("Lỗi lưu trục: " + err.message, "err");
			} finally {
				btnDirApply.disabled = false;
			}
		});
	}
	if (btnDirReset) {
		btnDirReset.addEventListener("click", async () => {
			try {
				const res = await apiFetch("/api/imu/calibrate_direction", {
					method: "POST",
					body: JSON.stringify({ direction: "reset", duration_s: 0.1 }),
				});
				document.querySelectorAll(".imu-dir-chip").forEach((ch) => ch.classList.remove("done"));
				selectWizDir("zero");
				if (res.imu && typeof window.updateImu3D === "function") window.updateImu3D(res.imu);
				if (calStatus) calStatus.textContent = "Đã reset về cấu hình mặc định trong mpu_axis.json.";
				toast("Đã reset trục về mặc định.", "wrn");
			} catch (err) {
				toast("Lỗi reset: " + err.message, "err");
			}
		});
	}

	// On-demand VLM Toggle Button (click once to run ultra-short description, click again to stop/cancel)
	el("b_vlm_toggle").addEventListener("click", async () => {
		try {
			const res = await apiFetch("/api/vlm/describe", {
				method: "POST",
				body: JSON.stringify({ action: "toggle" }),
			});
			if (res.action === "stopped") {
				try { window.speechSynthesis?.cancel(); } catch (_) {}
				toast("Đã tắt VLM.", "wrn");
			} else if (res.action === "started") {
				toast("Đang mô tả cảnh bằng qwen2.5vl:3b...", "ok");
			} else if (res.message) {
				toast(res.message, res.ok ? "ok" : "wrn");
			}
		} catch (err) {
			toast("Lỗi VLM: " + err.message, "err");
		}
	});

	// TTS + Browser Audio
	const updateVoiceBtn = () => {
		const btn = el("b_voice_tog");
		btn.textContent = St.browserVoice ? "🔊 Loa trình duyệt: BẬT" : "🔇 Bật loa trình duyệt";
		btn.className = St.browserVoice ? "btn sm dng" : "btn sm ok";
		el("p_st").textContent = St.browserVoice ? "Loa web: BẬT" : "Sẵn sàng";
	};
	el("b_voice_tog").addEventListener("click", () => {
		St.browserVoice = !St.browserVoice;
		if (St.browserVoice) {
			ensureAudioCtx();
			if ("speechSynthesis" in window) window.speechSynthesis.getVoices();
			speakBrowser("Đã bật giọng nói cảnh báo tiếng Việt", "normal");
			toast("Đã bật tự động đọc cảnh báo trên trình duyệt!", "ok");
		} else {
			try { window.speechSynthesis?.cancel(); } catch (_) {}
			toast("Đã tắt loa trình duyệt.", "wrn");
		}
		updateVoiceBtn();
	});
	el("b_voice_test").addEventListener("click", () => {
		if (!St.browserVoice) {
			St.browserVoice = true;
			ensureAudioCtx();
			updateVoiceBtn();
		}
		speakBrowser("Hệ thống đang hoạt động bình thường. Phát hiện người phía trước hai mét", "normal");
	});
	const sendTts = async (txt) => {
		if (!txt.trim()) return;
		try {
			const res = await apiFetch("/api/tts", { method: "POST", body: JSON.stringify({ text: txt }) });
			if (!res.hardware_played) {
				speakBrowser(txt, "normal");
			}
			toast(res.hardware_played ? `Đã phát loa Pi: "${txt}"` : `Đã phát lên trình duyệt: "${txt}"`, "ok");
		} catch (err) { toast(err.message, "err"); }
	};
	el("b_tts").addEventListener("click", () => { sendTts(el("i_tts").value); el("i_tts").value = ""; });
	document.querySelectorAll(".chp").forEach((c) => c.addEventListener("click", () => sendTts(c.dataset.tts)));

	// Hardware buttons
	el("b_sb_rec").addEventListener("click", reconnectHardware);
	el("b_retry_hw").addEventListener("click", reconnectHardware);
	el("b_hw_reconnect").addEventListener("click", reconnectHardware);
	el("b_open_hw").addEventListener("click", () => setTab("hw"));
	el("b_gom").addEventListener("click", () => setTab("map"));
	el("b_emg_ack").addEventListener("click", () => el("b_emg").classList.add("hid"));

	// Map buttons
	el("b_loc").addEventListener("click", () => {
		St.lockMap = !St.lockMap;
		el("b_loc").textContent = `Khóa tâm: ${St.lockMap ? "BẬT" : "TẮT"}`;
		el("b_loc").classList.toggle("pri", St.lockMap);
	});
	el("b_hom").addEventListener("click", async () => {
		try {
			await apiFetch("/api/gps/set_home", { method: "POST" });
			toast("Đã đặt vị trí hiện tại làm Tâm An toàn!", "ok");
		} catch (err) { toast(err.message, "err"); }
	});

	// Alerts & Logs & Settings
	el("b_ack_all").addEventListener("click", async () => {
		await apiFetch("/api/alerts/ack", { method: "POST" });
		fetchAlerts();
		toast("Đã đánh dấu tất cả cảnh báo là đã xem.", "ok");
	});
	el("f_log_src").addEventListener("change", fetchLogs);
	el("f_log_lv").addEventListener("change", fetchLogs);
	el("b_clr_log").addEventListener("click", async () => { await apiFetch("/api/logs", { method: "DELETE" }); fetchLogs(); });
	el("b_exp_log").addEventListener("click", () => {
		const txt = St.logs.map((l) => `[${l.ts}] [${l.src}] [${l.lv}] ${l.msg}`).join("\n");
		const a = document.createElement("a");
		a.href = URL.createObjectURL(new Blob([txt], { type: "text/plain" }));
		a.download = "blindnav_edge.log";
		a.click();
	});
	el("b_sav_cfg").addEventListener("click", saveSettings);
	el("b_rst_cfg").addEventListener("click", async () => {
		await apiFetch("/api/settings/reset", { method: "POST" });
		await loadSettings();
		toast("Đã khôi phục cài đặt mặc định.", "wrn");
	});
}

window.addEventListener("DOMContentLoaded", init);
