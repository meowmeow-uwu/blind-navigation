/* BlindNav Edge Dashboard — Real-time API & WebSocket client */
const Titles = {
	live: "Tổng quan & AI",
	map: "Bản đồ GPS Thời gian thực",
	alr: "Cảnh báo khẩn cấp",
	hw: "Phần cứng & Cảnh báo",
	log: "Nhật ký hệ thống",
	cfg: "Cài đặt hệ thống",
	ft: "Fine-tuning YOLO",
};

const St = {
	tab: "live",
	theme: (() => {
		try { return localStorage.getItem("blindnav_theme") === "dark" ? "dark" : "light"; }
		catch { return "light"; }
	})(),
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
	ftSamples: [],
	ftClasses: [],
	ftCurrentId: null,
	ftAnnotations: [],
	ftImage: null,
	ftSelectedBox: -1,
	ftDrawMode: false,
	ftDrag: null,
	ftWs: null,
	ftLastFinishedJob: null,
};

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
	if (!St.browserVoice) return;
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
		gain.gain.linearRampToValueAtTime(0.04, now + 0.015);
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
		utt.volume = 1.0;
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

/* ===== 3D PLEXUS CANVAS ===== */
const bgCanvas = el("bg-canvas"), bgCtx = bgCanvas.getContext("2d");
let pts = [], mx = 0, my = 0, tmx = 0, tmy = 0, bgRaf = null;
function initPts() {
	const n = window.innerWidth < 640 ? 28 : 56;
	pts = Array.from({ length: n }, (_, i) => ({
		x: (Math.random() - 0.5) * 1600,
		y: (Math.random() - 0.5) * 950,
		z: Math.random() * 900 + 100,
		vx: (Math.random() - 0.5) * 0.35,
		vy: (Math.random() - 0.5) * 0.35,
		vz: (Math.random() - 0.5) * 0.5,
		c: i % 3 === 0 ? "#22d3ee" : (i % 3 === 1 ? "#818cf8" : "#10b981"),
	}));
}
function resizeBg() { bgCanvas.width = window.innerWidth; bgCanvas.height = window.innerHeight; initPts(); }
function renderBg() {
	if (!St.bg) { bgRaf = null; return; }
	const w = bgCanvas.width, h = bgCanvas.height, dk = St.theme === "dark", fov = 520;
	mx += (tmx - mx) * 0.06; my += (tmy - my) * 0.06;
	bgCtx.clearRect(0, 0, w, h);
	const proj = pts.map((p) => {
		p.x += p.vx; p.y += p.vy; p.z += p.vz;
		if (p.x < -850 || p.x > 850) p.vx *= -1;
		if (p.y < -520 || p.y > 520) p.vy *= -1;
		if (p.z < 100 || p.z > 1000) p.vz *= -1;
		const s = fov / (fov + p.z);
		return { sx: w / 2 + (p.x + mx * 160) * s, sy: h / 2 + (p.y + my * 110) * s, s, c: p.c };
	});
	for (let i = 0; i < proj.length; i++) {
		for (let j = i + 1; j < proj.length; j++) {
			const a = proj[i], b = proj[j];
			const dist = Math.hypot(a.sx - b.sx, a.sy - b.sy);
			if (dist < 130) {
				const alpha = (1 - dist / 130) * (dk ? 0.24 : 0.16) * Math.min(a.s, b.s) * 1.4;
				bgCtx.strokeStyle = dk ? `rgba(34,211,238,${alpha})` : `rgba(2,132,199,${alpha})`;
				bgCtx.beginPath(); bgCtx.moveTo(a.sx, a.sy); bgCtx.lineTo(b.sx, b.sy); bgCtx.stroke();
			}
		}
	}
	for (const p of proj) {
		bgCtx.beginPath(); bgCtx.arc(p.sx, p.sy, Math.max(1.2, p.s * 3.2), 0, Math.PI * 2);
		bgCtx.fillStyle = p.c; bgCtx.globalAlpha = Math.min(1, p.s * (dk ? 0.9 : 0.6)); bgCtx.fill();
	}
	bgCtx.globalAlpha = 1;
	bgRaf = requestAnimationFrame(renderBg);
}
function toggleBg() {
	St.bg = !St.bg;
	el("b_bg").classList.toggle("on", St.bg);
	el("t_bg").textContent = St.bg ? "Nền 3D" : "Nền tĩnh";
	bgCanvas.classList.toggle("hid", !St.bg);
	if (St.bg && !bgRaf) bgRaf = requestAnimationFrame(renderBg);
}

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
	} catch (_) {}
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
	el("kp_us").textContent = dist !== null && dist !== undefined ? `${fmt(dist, 2)} m` : "-- m";
	el("kp_us_st").textContent = us.simulated ? "Mô phỏng (thiếu HC-SR04)" : "Cảm biến thật";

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
	const isUrgentVoice = (tts.last_priority === "emergency" || tts.last_priority === "priority");
	if (tts.mode === "emergency") {
		el("p_st").textContent = "KHẨN CẤP (BÍP)";
		el("p_st").className = "tag dng";
		el("tts_last").textContent = `Chế độ khẩn cấp (<0.8m): bíp trầm 700Hz (${fmt(tts.beep_interval_s, 2)}s/lần) — tự tắt sau 3s nếu đứng yên`;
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
			const ivMs = Math.max(600, (tts.beep_interval_s || 0.85) * 1000);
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

	// Task 1: IMU MPU-6050 & Fall Detection FSM + Red SOS Popup
	const imu = d.imu || {};
	el("imu_p").textContent = `${fmt(imu.pitch_deg, 1)}°`;
	el("imu_r").textContent = `${fmt(imu.roll_deg, 1)}°`;
	el("imu_g").textContent = `${fmt(imu.svm_g, 2)}g`;
	const fall = d.fall || {};
	const fState = fall.state || "NORMAL";
	el("fall_st").textContent = fState;
	el("fall_st").className = "tag " + (fState === "NORMAL" ? "ok" : (fState === "FREE_FALL" || fState === "POST_FALL_CHECK" ? "wrn" : "dng"));

	const sosModal = el("sos-modal");
	const showSos = Boolean(fall.is_countdown || fall.sos_active);
	sosModal.classList.toggle("hid", !showSos);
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
		const res = await apiFetch(`/api/logs?source=${encodeURIComponent(src)}&level=${encodeURIComponent(lv)}&limit=180`);
		St.logs = res.logs || [];
		el("t_term").innerHTML = St.logs.map((l) => `
			<div class="term-ln">
				<span class="term-ts">[${esc(l.ts)}]</span>
				<span class="term-src">${esc(l.src)}</span>
				<span class="term-lv ${esc(l.lv)}">${esc(l.lv)}</span>
				<span>${esc(l.msg)}</span>
			</div>`).join("");
	} catch (_) {}
}

async function fetchAlerts() {
	try {
		const res = await apiFetch("/api/alerts");
		const items = res.items || [];
		el("alr_cnt_lbl").textContent = `${res.unacked || 0} cảnh báo chưa xem`;
		el("g_alr_cards").innerHTML = items.length
			? items.map((a) => `
				<div class="alr-card">
					<div class="alr-thumb">${a.snapshot ? `<img src="${a.snapshot}" alt="snapshot">` : `<span class="mut">No Snapshot</span>`}</div>
					<div class="alr-body">
						<div class="alr-top"><strong>${esc(a.class_name)} (${fmt(a.distance_m, 2)} m)</strong><span class="tag ${a.level === "dng" ? "dng" : "wrn"}">${esc(a.ts)}</span></div>
						<div class="mut">${esc(a.message)}</div>
						<div class="sb-mono">Risk: ${fmt(a.risk_score, 2)} · Source: ${esc(a.source)}</div>
					</div>
				</div>`).join("")
			: `<div class="mut">Chưa có cảnh báo khẩn cấp nào được ghi nhận.</div>`;
	} catch (_) {}
}

async function loadTrainingModels() {
	const select = el("train_model");
	try {
		const res = await apiFetch("/api/training/models");
		const firstAvailable = res.models.find((model) => model.available);
		select.innerHTML = res.models.length
			? res.models.map((model) => `<option value="${esc(model.id)}" ${model.available ? "" : "disabled"} ${model.id === firstAvailable?.id ? "selected" : ""}>${esc(model.name)}${model.available ? "" : " (runtime chưa sẵn sàng)"}</option>`).join("")
			: `<option value="">Không tìm thấy checkpoint PyTorch (.pt)</option>`;
		el("train_runtime_note").textContent = res.training_available
			? "Ultralytics/PyTorch sẵn sàng. Tác vụ chạy nền; model live hiện tại chỉ đổi sau khi train thành công."
			: "Máy chủ chưa có Ultralytics/PyTorch. Hãy cài dependencies huấn luyện trên backend trước khi bắt đầu.";
		St.trainingCanTrain = res.training_available && res.models.some((model) => model.available);
		el("b_start_training").disabled = !St.trainingCanTrain || St.trainingActive;
	} catch (err) {
		select.innerHTML = `<option value="">Lỗi tải model: ${esc(err.message)}</option>`;
		el("train_runtime_note").textContent = "Không tải được danh sách model: " + err.message;
		St.trainingCanTrain = false;
		St.trainingActive = false;
		el("b_start_training").disabled = true;
	}
}

function renderTrainingJob(job) {
	if (!job) return;
	St.trainingJobId = job.id;
	const labels = {
		queued: "Đang chờ",
		extracting: "Tự gán nhãn ảnh",
		training: "Đang huấn luyện",
		completed: "Hoàn tất",
		failed: "Thất bại",
	};
	const state = el("train_state");
	state.textContent = labels[job.status] || job.status;
	state.className = "tag " + (job.status === "completed" ? "ok" : (job.status === "failed" ? "dng" : "inf"));
	St.trainingActive = ["queued", "extracting", "training"].includes(job.status);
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
		if (["queued", "extracting", "training"].includes(job.status)) {
			if (!St.trainingPollTimer) St.trainingPollTimer = setInterval(pollTrainingJob, 2000);
		} else if (St.trainingPollTimer) {
			clearInterval(St.trainingPollTimer);
			St.trainingPollTimer = null;
		}
	} catch (err) {
		el("train_job_message").textContent = `Không đọc được tiến trình: ${err.message}`;
	}
}

async function startTraining() {
	const files = Array.from(el("train_images").files || []);
	if (!files.length) return toast("Hãy chọn ít nhất một ảnh.", "wrn");
	const button = el("b_start_training");
	button.disabled = true;
	button.textContent = "Đang tải ảnh...";
	const form = new FormData();
	files.forEach((file) => form.append("images", file, file.name));
	form.append("model_id", el("train_model").value);
	form.append("epochs", el("train_epochs").value);
	form.append("imgsz", el("train_imgsz").value);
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

/* ===== YOLO FINE-TUNING ===== */
function ftPin() { return el("ft_pin").value.trim(); }
function ftAuthBody(payload = {}) { return { ...payload, admin_pin: ftPin() }; }
function ftClassLabel(classId) {
	const cls = St.ftClasses.find((item) => Number(item.id) === Number(classId));
	return cls ? cls.display_name : `Lớp ${classId}`;
}

async function loadFineTuning() {
	try {
		const data = await apiFetch("/api/finetuning/state");
		St.ftClasses = data.classes || [];
		St.ftSamples = data.samples || [];
		renderFtClasses();
		renderFtSamples();
		renderFtVersions(data.versions || []);
		el("ft_state").textContent = data.enabled ? `${St.ftClasses.length} lớp · ${St.ftSamples.length} ảnh` : "Cần cấu hình PIN";
		el("ft_state").className = `tag ${data.enabled ? "ok" : "wrn"}`;
		if (St.ftCurrentId && St.ftSamples.some((item) => item.id === St.ftCurrentId)) {
			const current = St.ftSamples.find((item) => item.id === St.ftCurrentId);
			if (current.status === "approved" || current.status === "rejected") {
				St.ftAnnotations = current.annotations || [];
				el("ft_negative").checked = !!current.is_negative;
				renderFtCanvas(); renderFtAnnotations();
			}
		} else if (St.ftSamples.length) {
			await selectFtSample(St.ftSamples[0].id);
		}
		if (data.job) { renderFtJob(data.job); if (data.job.status === "running") followFtJob(data.job.id); }
	} catch (err) {
		el("ft_state").textContent = "API chưa sẵn sàng";
		toast("Không tải được fine-tuning: " + err.message, "err");
	}
}

function renderFtClasses() {
	const options = St.ftClasses.map((item) => `<option value="${item.id}">${item.id} · ${esc(item.display_name)}</option>`).join("");
	el("ft_new_box_class").innerHTML = options;
	el("ft_classes").innerHTML = St.ftClasses.map((item) => `<div class="ft-class-chip"><span><strong>${item.id}</strong> ${esc(item.display_name)} <small>${esc(item.name)}</small></span><span>${Number(item.danger).toFixed(2)}${item.builtin ? " · mặc định" : " · mới"}</span></div>`).join("");
	renderFtAnnotations();
}

function renderFtSamples() {
	const box = el("ft_samples");
	if (!St.ftSamples.length) { box.innerHTML = `<div class="mut">Chưa có ảnh. Chọn ảnh hoặc chụp camera để bắt đầu.</div>`; return; }
	box.innerHTML = St.ftSamples.map((sample) => `<button type="button" class="ft-sample ${sample.id === St.ftCurrentId ? "act" : ""}" data-sample="${esc(sample.id)}"><img src="${apiUrl(sample.image_url)}" alt=""><span><strong>${esc(sample.filename)}</strong><small>${sample.status === "approved" ? (sample.is_negative ? "Đã duyệt · ảnh nền" : `Đã duyệt · ${sample.annotations.length} hộp`) : sample.status === "rejected" ? "Bỏ qua" : "Chờ duyệt"}</small></span></button>`).join("");
	box.querySelectorAll("[data-sample]").forEach((button) => button.addEventListener("click", () => selectFtSample(button.dataset.sample)));
}

async function selectFtSample(sampleId) {
	const sample = St.ftSamples.find((item) => item.id === sampleId);
	if (!sample) return;
	St.ftCurrentId = sampleId;
	St.ftSelectedBox = -1;
	St.ftAnnotations = (sample.annotations || []).map((item) => ({ ...item }));
	St.ftDrawMode = false;
	el("ft_negative").checked = !!sample.is_negative;
	el("ft_add_box").disabled = !!sample.is_negative;
	el("ft_review_title").textContent = sample.filename;
	el("ft_review_hint").textContent = `${sample.width}×${sample.height} · ${sample.status === "pending" ? "chờ duyệt" : sample.status}`;
	const image = new Image();
	image.onload = () => { St.ftImage = image; renderFtCanvas(); };
	image.onerror = () => toast("Không tải được ảnh xem trước.", "err");
	image.src = `${apiUrl(sample.image_url)}?t=${Date.now()}`;
	renderFtSamples(); renderFtAnnotations();
}

function renderFtCanvas() {
	const canvas = el("ft_canvas"), empty = el("ft_canvas_empty");
	if (!St.ftImage) { canvas.classList.add("hid"); empty.classList.remove("hid"); return; }
	canvas.classList.remove("hid"); empty.classList.add("hid");
	canvas.width = St.ftImage.naturalWidth; canvas.height = St.ftImage.naturalHeight;
	const ctx = canvas.getContext("2d"); ctx.clearRect(0, 0, canvas.width, canvas.height); ctx.drawImage(St.ftImage, 0, 0);
	St.ftAnnotations.forEach((box, index) => {
		const x = box.x1 * canvas.width, y = box.y1 * canvas.height;
		const w = (box.x2 - box.x1) * canvas.width, h = (box.y2 - box.y1) * canvas.height;
		ctx.lineWidth = Math.max(2, canvas.width / 500); ctx.strokeStyle = index === St.ftSelectedBox ? "#facc15" : "#22d3ee"; ctx.fillStyle = index === St.ftSelectedBox ? "rgba(250,204,21,.12)" : "rgba(34,211,238,.10)";
		ctx.fillRect(x, y, w, h); ctx.strokeRect(x, y, w, h);
		const title = `${ftClassLabel(box.class_id)}${box.confidence ? ` ${Math.round(box.confidence * 100)}%` : ""}`;
		ctx.font = `bold ${Math.max(12, canvas.width / 65)}px sans-serif`; const labelW = ctx.measureText(title).width + 12;
		ctx.fillStyle = index === St.ftSelectedBox ? "#facc15" : "#22d3ee"; ctx.fillRect(x, Math.max(0, y - 26), labelW, 25); ctx.fillStyle = "#08111d"; ctx.fillText(title, x + 6, Math.max(18, y - 8));
		ctx.fillRect(x + w - 9, y + h - 9, 18, 18);
	});
	if (St.ftDrag?.mode === "draw") {
		const box = St.ftDrag.preview; ctx.strokeStyle = "#facc15"; ctx.lineWidth = Math.max(2, canvas.width / 500); ctx.setLineDash([8, 5]); ctx.strokeRect(box.x1 * canvas.width, box.y1 * canvas.height, (box.x2-box.x1)*canvas.width, (box.y2-box.y1)*canvas.height); ctx.setLineDash([]);
	}
}

function renderFtAnnotations() {
	const host = el("ft_annotations");
	if (!St.ftAnnotations.length) { host.innerHTML = `<span class="mut">${el("ft_negative").checked ? "Ảnh nền được xác nhận." : "Chưa có hộp. Bấm “Vẽ hộp” rồi kéo trên ảnh."}</span>`; return; }
	host.innerHTML = St.ftAnnotations.map((box, index) => `<div class="ft-ann ${index === St.ftSelectedBox ? "act" : ""}" data-ann="${index}"><strong>${index + 1}</strong><select aria-label="Lớp bounding box">${St.ftClasses.map((item) => `<option value="${item.id}" ${Number(item.id) === Number(box.class_id) ? "selected" : ""}>${esc(item.display_name)}</option>`).join("")}</select><button class="btn sm dng" type="button" data-delete="${index}">Xóa</button></div>`).join("");
	host.querySelectorAll(".ft-ann").forEach((row) => {
		row.addEventListener("click", () => { St.ftSelectedBox = Number(row.dataset.ann); renderFtAnnotations(); renderFtCanvas(); });
		row.querySelector("select").addEventListener("change", (event) => { St.ftAnnotations[Number(row.dataset.ann)].class_id = Number(event.target.value); renderFtCanvas(); });
		row.querySelector("[data-delete]").addEventListener("click", (event) => { event.stopPropagation(); St.ftAnnotations.splice(Number(event.currentTarget.dataset.delete), 1); St.ftSelectedBox = -1; renderFtAnnotations(); renderFtCanvas(); });
	});
}

function ftPoint(event) {
	const rect = el("ft_canvas").getBoundingClientRect();
	return { x: Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)), y: Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height)) };
}
function initFtCanvasEvents() {
	const canvas = el("ft_canvas");
	canvas.addEventListener("pointerdown", (event) => {
		if (!St.ftImage) return;
		const p = ftPoint(event);
		if (St.ftDrawMode) { St.ftDrag = { mode: "draw", start: p, preview: { x1: p.x, y1: p.y, x2: p.x, y2: p.y } }; canvas.setPointerCapture(event.pointerId); renderFtCanvas(); return; }
		let hit = -1;
		for (let i = St.ftAnnotations.length - 1; i >= 0; i--) { const b = St.ftAnnotations[i]; if (p.x >= b.x1 && p.x <= b.x2 && p.y >= b.y1 && p.y <= b.y2) { hit = i; break; } }
		if (hit < 0) return;
		St.ftSelectedBox = hit; const b = St.ftAnnotations[hit];
		const resize = Math.abs(p.x - b.x2) < .035 && Math.abs(p.y - b.y2) < .035;
		St.ftDrag = { mode: resize ? "resize" : "move", start: p, original: { ...b } }; canvas.setPointerCapture(event.pointerId); renderFtAnnotations();
	});
	canvas.addEventListener("pointermove", (event) => {
		if (!St.ftDrag) return; const p = ftPoint(event), drag = St.ftDrag;
		if (drag.mode === "draw") drag.preview = { x1: Math.min(drag.start.x, p.x), y1: Math.min(drag.start.y, p.y), x2: Math.max(drag.start.x, p.x), y2: Math.max(drag.start.y, p.y) };
		else {
			const b = St.ftAnnotations[St.ftSelectedBox], dx = p.x - drag.start.x, dy = p.y - drag.start.y;
			if (drag.mode === "move") { const w = drag.original.x2-drag.original.x1, h=drag.original.y2-drag.original.y1; b.x1=Math.max(0,Math.min(1-w,drag.original.x1+dx)); b.y1=Math.max(0,Math.min(1-h,drag.original.y1+dy)); b.x2=b.x1+w; b.y2=b.y1+h; }
			else { b.x2=Math.max(b.x1+.005,Math.min(1,drag.original.x2+dx)); b.y2=Math.max(b.y1+.005,Math.min(1,drag.original.y2+dy)); }
		}
		renderFtCanvas();
	});
	canvas.addEventListener("pointerup", () => {
		if (St.ftDrag?.mode === "draw") { const b = St.ftDrag.preview; if (b.x2-b.x1 > .005 && b.y2-b.y1 > .005) { St.ftAnnotations.push({ class_id: Number(el("ft_new_box_class").value || 0), ...b }); St.ftSelectedBox = St.ftAnnotations.length-1; } St.ftDrawMode = false; }
		St.ftDrag = null; renderFtCanvas(); renderFtAnnotations();
	});
}

async function uploadFtFile(file) {
	if (file.size > 12 * 1024 * 1024) throw new Error(`${file.name}: vượt quá 12 MB.`);
	const encoded = await new Promise((resolve, reject) => { const reader = new FileReader(); reader.onload = () => resolve(reader.result); reader.onerror = () => reject(new Error(`Không đọc được ${file.name}.`)); reader.readAsDataURL(file); });
	const response = await apiFetch("/api/finetuning/samples", { method: "POST", body: JSON.stringify(ftAuthBody({ filename: file.name, image_base64: encoded })) });
	const sample = response.sample;
	St.ftSamples.unshift(sample); renderFtSamples(); await selectFtSample(sample.id);
	toast(`${file.name}: ${sample.suggestion_count || 0} hộp được gợi ý.`, "ok");
}

async function persistFtSample(status) {
	if (!St.ftCurrentId) return toast("Hãy chọn một ảnh trước.", "wrn");
	try {
		const response = await apiFetch(`/api/finetuning/samples/${St.ftCurrentId}`, { method: "PUT", body: JSON.stringify(ftAuthBody({ annotations: el("ft_negative").checked ? [] : St.ftAnnotations, status, is_negative: el("ft_negative").checked })) });
		const updated = response.sample; const index = St.ftSamples.findIndex((item) => item.id === updated.id); if (index >= 0) St.ftSamples[index] = updated;
		St.ftAnnotations = updated.annotations; renderFtSamples(); renderFtAnnotations(); renderFtCanvas();
		toast(status === "approved" ? "Đã duyệt nhãn và lưu mẫu cho các lượt train sau." : "Đã bỏ qua ảnh.", status === "approved" ? "ok" : "wrn");
	} catch (err) { toast("Không lưu được nhãn: " + err.message, "err"); }
}

function renderFtJob(job) {
	if (!job) return;
	el("ft_job_msg").textContent = job.message || job.status;
	el("ft_job_progress").textContent = `${Math.round(job.progress || 0)}%`;
	el("ft_progress_fill").style.width = `${Math.max(0, Math.min(100, Number(job.progress || 0)))}%`;
	const metrics = job.metrics || {};
	const latest = metrics.latest && typeof metrics.latest === "object" ? metrics.latest : metrics;
	const metricText = Object.entries(latest).filter(([, value]) => Number.isFinite(Number(value))).slice(0, 5).map(([key, value]) => `${key}: ${Number(value).toFixed(4)}`).join(" · ");
	const historyText = metrics.history?.length ? ` · Đã ghi ${metrics.history.length} epoch` : "";
	el("ft_job_metrics").textContent = job.error || ((metricText || (job.epoch ? `Epoch ${job.epoch}/${job.epochs}` : "")) + historyText);
	if ((job.status === "completed" || job.status === "failed") && St.ftLastFinishedJob !== job.id) {
		St.ftLastFinishedJob = job.id;
		if (job.status === "completed") loadModelsAndTrackers();
	}
}

function followFtJob(jobId) {
	if (St.ftWs) St.ftWs.close();
	const host = API_BASE || `${location.protocol}//${location.host}`;
	const ws = new WebSocket(`${host.replace(/^http/, "ws")}/ws/finetuning/${encodeURIComponent(jobId)}`); St.ftWs = ws;
	ws.onmessage = (event) => { const data = JSON.parse(event.data); if (data.job) renderFtJob(data.job); };
	ws.onclose = () => { if (St.ftWs === ws) St.ftWs = null; };
}

function renderFtVersions(versions) {
	const host = el("ft_versions");
	if (!versions.length) { host.innerHTML = `<div class="mut">Chưa có phiên bản model nào.</div>`; return; }
	host.innerHTML = versions.map((version) => { const meta = version.metadata || {}; const warnings = (meta.warnings || []).map((warning) => `<div class="ft-version-warning">${esc(warning)}</div>`).join(""); return `<div class="ft-version"><div><strong>${esc(meta.name || version.id)}</strong><small>${esc(version.id)} · ${esc(meta.samples?.train ?? "?")} train / ${esc(meta.samples?.validation ?? "?")} validation · ${esc(meta.num_classes ?? "?")} lớp</small>${warnings}</div><span class="tag ok">ONNX + NCNN + PT</span></div>`; }).join("");
}

function initFineTuning() {
	initFtCanvasEvents();
	el("ft_files").addEventListener("change", async (event) => {
		const files = Array.from(event.target.files || []); event.target.value = "";
		for (const file of files) { try { await uploadFtFile(file); } catch (err) { toast(err.message, "err"); } }
		loadFineTuning();
	});
	el("ft_capture").addEventListener("click", async () => {
		try { const response = await fetch(apiUrl(`/api/snapshot?t=${Date.now()}`)); if (!response.ok) throw new Error("Không có khung hình từ camera."); const file = new File([await response.blob()], `camera_${Date.now()}.jpg`, { type: "image/jpeg" }); await uploadFtFile(file); } catch (err) { toast("Không chụp được ảnh: " + err.message, "err"); }
	});
	el("ft_add_class").addEventListener("click", async () => {
		try { await apiFetch("/api/finetuning/classes", { method: "POST", body: JSON.stringify(ftAuthBody({ name: el("ft_class_name").value.trim(), display_name: el("ft_class_display").value.trim(), danger: Number(el("ft_class_danger").value || .5) })) }); el("ft_class_name").value = ""; el("ft_class_display").value = ""; await loadFineTuning(); toast("Đã thêm lớp mới ở cuối danh sách; ID các lớp cũ được giữ nguyên.", "ok"); } catch (err) { toast("Không thêm được lớp: " + err.message, "err"); }
	});
	el("ft_add_box").addEventListener("click", () => { if (!St.ftImage) return toast("Hãy chọn ảnh trước.", "wrn"); St.ftDrawMode = true; el("ft_review_hint").textContent = "Kéo trên ảnh để vẽ một bounding box."; });
	el("ft_negative").addEventListener("change", () => { if (el("ft_negative").checked) { St.ftAnnotations = []; St.ftSelectedBox = -1; } el("ft_add_box").disabled = el("ft_negative").checked; renderFtAnnotations(); renderFtCanvas(); });
	el("ft_approve").addEventListener("click", () => persistFtSample("approved"));
	el("ft_reject").addEventListener("click", () => persistFtSample("rejected"));
	el("ft_delete_sample").addEventListener("click", async () => { if (!St.ftCurrentId) return; try { await apiFetch(`/api/finetuning/samples/${St.ftCurrentId}`, { method: "DELETE", headers: { "X-Admin-PIN": ftPin() } }); St.ftSamples = St.ftSamples.filter((item) => item.id !== St.ftCurrentId); St.ftCurrentId = null; St.ftImage = null; renderFtCanvas(); renderFtSamples(); await loadFineTuning(); } catch (err) { toast("Không xóa được ảnh: " + err.message, "err"); } });
	el("ft_train").addEventListener("click", async () => { try { const data = await apiFetch("/api/finetuning/train", { method: "POST", body: JSON.stringify(ftAuthBody({ epochs: Number(el("ft_epochs").value || 50) })) }); renderFtJob(data.job); followFtJob(data.job.id); toast("Job YOLO đã chạy nền.", "ok"); } catch (err) { toast("Không khởi chạy được train: " + err.message, "err"); } });
	loadFineTuning().then((state) => { void state; });
}

function setTab(t) {
	St.tab = t;
	el("pg_ttl").textContent = Titles[t] || "BlindNav Edge";
	el("sidebar").classList.remove("open");
	document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("act", b.dataset.tab === t));
	document.querySelectorAll(".pg").forEach((p) => p.classList.toggle("act", p.id === `p_${t}`));
	if (t === "map" && MapRef.osm) setTimeout(() => MapRef.osm.invalidateSize(), 90);
	if (t === "hw" && St.lastTel) renderHardwareTab(St.lastTel.hardware, St.lastTel.warnings);
	if (t === "log") fetchLogs();
	if (t === "alr") fetchAlerts();
	if (t === "cfg") loadSettings();
	if (t === "ft") loadFineTuning();
}

function init() {
	document.documentElement.setAttribute("data-theme", St.theme);
	el("t_thm").textContent = St.theme === "dark" ? "Chế độ Sáng" : "Chế độ Tối";
	resizeBg();
	bgRaf = requestAnimationFrame(renderBg);
	window.addEventListener("resize", resizeBg);
	window.addEventListener("mousemove", (e) => { tmx = e.clientX / window.innerWidth - 0.5; tmy = e.clientY / window.innerHeight - 0.5; });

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
	initFineTuning();
	el("b_menu").addEventListener("click", () => el("sidebar").classList.toggle("open"));
	el("b_bg").addEventListener("click", toggleBg);
	el("b_thm").addEventListener("click", () => {
		St.theme = St.theme === "dark" ? "light" : "dark";
		document.documentElement.setAttribute("data-theme", St.theme);
		el("t_thm").textContent = St.theme === "dark" ? "Chế độ Sáng" : "Chế độ Tối";
		try { localStorage.setItem("blindnav_theme", St.theme); } catch {}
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
