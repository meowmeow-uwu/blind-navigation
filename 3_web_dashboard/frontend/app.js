/* BlindNav Dashboard — Tree dropdown admin & simple caregiver client */
const Titles = {
	user_home: "Trang chủ",
	map: "Bản đồ",
	alr: "Cảnh báo & Té ngã",
	user_cfg: "Cài đặt",
	cfg_ai_model: "Mô hình & Tracking",
	cfg_ai_train: "Fine-tuning YOLO",
	cfg_ai_vlm: "VLM mô tả cảnh",
	cfg_ai_fall: "Phát hiện té ngã",
	cfg_hw_conn: "Cảm biến & Kết nối",
	cfg_hw_audio: "Âm thanh & Giọng nói",
	cfg_hw_imu: "Cảm biến IMU",
	test_live: "Giám sát trực tiếp",
	test_sim: "Mô phỏng kịch bản",
	log: "Nhật ký",
};

const VI_OBS_NAMES = {
	person: "Người",
	bike: "Xe đạp",
	bicycle: "Xe đạp",
	car: "Ô tô",
	motorcycle: "Xe máy",
	bus: "Xe buýt",
	truck: "Xe tải",
	train: "Tàu",
	stairs: "Cầu thang",
	manhole: "Hố ga",
	"electrical pole": "Cột",
	pole: "Cột",
	"electrical box": "Tủ điện",
	"guard rail": "Lan can",
	fence: "Hàng rào",
	"road barrier": "Rào chắn",
	board: "Bảng",
	"traffic cone": "Cọc chắn",
	"traffic sign": "Biển báo",
	"teraffic barrel": "Thùng chắn",
	"traffic barrel": "Thùng chắn",
	"fire hydrant": "Trụ nước",
	dustbin: "Thùng rác",
	bench: "Ghế dài",
	chair: "Ghế",
	couch: "Ghế dài",
	"dining table": "Bàn",
	table: "Bàn",
	door: "Cửa",
	bed: "Giường",
	tree: "Cây",
	"plant pot": "Chậu cây",
	"potted plant": "Chậu cây",
	"bicycle rack": "Giá xe",
	dog: "Chó",
	cat: "Mèo",
	backpack: "Ba lô",
	suitcase: "Vali",
	obstacle: "Vật cản",
	"vật cản": "Vật cản",
	"vật cản (siêu âm)": "Vật cản",
};

const St = {
	user: null,
	tab: "user_home",
	theme: "light",
	speakerVolume: 1,
	lockMap: true,
	ws: null,
	wsClosing: false,
	pollTimer: null,
	reconnectTimer: null,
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
	dismissedSosKey: "",
	lastSilenceSeq: 0,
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

const MapRef = { osm: null, tile: null, usr: null, trl: null };
const MAP_LAYERS = {
	g_road: { url: "https://mt{s}.google.com/vt/lyrs=m&hl=vi&x={x}&y={y}&z={z}", subdomains: ["0", "1", "2", "3"], maxZoom: 21, attribution: "© Google Maps" },
	g_sat: { url: "https://mt{s}.google.com/vt/lyrs=s&hl=vi&x={x}&y={y}&z={z}", subdomains: ["0", "1", "2", "3"], maxZoom: 21, attribution: "© Google Satellite" },
	g_hybrid: { url: "https://mt{s}.google.com/vt/lyrs=y&hl=vi&x={x}&y={y}&z={z}", subdomains: ["0", "1", "2", "3"], maxZoom: 21, attribution: "© Google Hybrid" },
	carto_dark: { url: "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", subdomains: "abcd", maxZoom: 20, attribution: "© CartoDB" },
};

const el = (id) => document.getElementById(id);
const fmt = (v, d = 2) => (v !== null && v !== undefined && v !== "" && Number.isFinite(Number(v))) ? Number(v).toFixed(d) : "--";
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const isAdmin = () => St.user?.role === "admin";
const viObsName = (name) => VI_OBS_NAMES[String(name || "").trim().toLowerCase()] || "Vật cản";
const VN_DT_FMT = new Intl.DateTimeFormat("vi-VN", {
	timeZone: "Asia/Ho_Chi_Minh",
	hour: "2-digit",
	minute: "2-digit",
	second: "2-digit",
	day: "2-digit",
	month: "2-digit",
	year: "numeric",
	hour12: false,
});
const VN_WK_FMT = new Intl.DateTimeFormat("vi-VN", {
	timeZone: "Asia/Ho_Chi_Minh",
	weekday: "long",
});
function parseEventDate(raw) {
	if (!raw) return null;
	const s = String(raw).trim();
	const d = new Date(s);
	return Number.isNaN(d.getTime()) ? null : d;
}
function formatVnDateTime(raw) {
	const d = parseEventDate(raw);
	if (!d) return raw ? String(raw) : "--";
	const p = {};
	for (const part of VN_DT_FMT.formatToParts(d)) p[part.type] = part.value;
	const wk = VN_WK_FMT.format(d);
	return `${p.hour}:${p.minute}:${p.second}, ${wk} ${p.day}/${p.month}/${p.year}`;
}
function formatRelativeVn(raw) {
	const d = parseEventDate(raw);
	if (!d) return "";
	const diffS = Math.floor((Date.now() - d.getTime()) / 1000);
	if (diffS < 60) return "Vừa xong";
	const m = Math.floor(diffS / 60);
	if (m < 60) return `${m} phút trước`;
	const h = Math.floor(m / 60);
	if (h < 24) return `${h} giờ trước`;
	const days = Math.floor(h / 24);
	return `${days} ngày trước`;
}
const GeoCache = new Map();
async function reverseGeocodeVn(lat, lng) {
	const key = `${Number(lat).toFixed(4)},${Number(lng).toFixed(4)}`;
	if (GeoCache.has(key)) return GeoCache.get(key);
	try {
		const url = `https://nominatim.openstreetmap.org/reverse?format=jsonv2&lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lng)}&accept-language=vi`;
		const res = await fetch(url, { headers: { Accept: "application/json" } });
		if (!res.ok) return "";
		const data = await res.json();
		const addr = data?.address || {};
		const parts = [
			[addr.house_number, addr.road].filter(Boolean).join(" "),
			addr.suburb || addr.quarter || addr.neighbourhood || addr.village,
			addr.city_district || addr.district || addr.county || addr.town,
			addr.city || addr.state || addr.province,
		].filter(Boolean);
		const name = parts.length ? parts.join(", ") : String(data?.display_name || "").split(",").slice(0, 4).join(",").trim();
		if (name) GeoCache.set(key, name);
		return name;
	} catch (_) {
		return "";
	}
}
const DomCache = new Map();
const setText = (id, txt) => {
	const s = String(txt ?? "");
	const n = el(id);
	if (n && n.textContent !== s) n.textContent = s;
};
const setHtml = (id, html) => {
	if (DomCache.get(id) === html) return;
	const n = el(id);
	if (!n) return;
	n.innerHTML = html;
	DomCache.set(id, html);
};
let lastRadarKey = "";
let lastGpsKey = "";

function toast(msg, kind = "ok") {
	const box = el("toast-box");
	if (!box) return;
	const div = document.createElement("div");
	div.className = `toast ${kind}`;
	div.textContent = msg;
	box.appendChild(div);
	setTimeout(() => div.remove(), 3600);
}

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
	const res = await fetch(apiUrl(url), { ...opts, method, headers, credentials: "include" });
	let data = {};
	try { data = await res.json(); } catch (_) {}
	if (res.status === 401 && !url.startsWith("/api/auth/")) {
		showAuthGate();
		throw new Error("Phiên đăng nhập đã hết hạn.");
	}
	if (!res.ok || data.ok === false) {
		throw new Error(data.error || data.detail || `HTTP ${res.status}`);
	}
	return data;
}

/* ===== AUDIO HELPERS ===== */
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

/* ===== BACKGROUND DOT TRAIL ===== */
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
	if (target.closest(".crd,.k-box,.hw-card,.sb,.hdr,.v_box,.m_box,.alr-card,.sos-card,.auth-card,button,a,input,select,textarea,label,summary,.term,.hist-item")) return false;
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

/* ===== THEME ===== */
function syncThemeUI() {
	document.documentElement.setAttribute("data-theme", St.theme);
	const nextLbl = St.theme === "dark" ? "Chế độ Sáng" : "Chế độ Tối";
	setText("t_thm", nextLbl);
	setText("t_auth_thm", nextLbl);
	setText("b_u_thm", `Chuyển sang ${nextLbl}`);
}
function toggleTheme() {
	St.theme = St.theme === "dark" ? "light" : "dark";
	syncThemeUI();
}

/* ===== TREE SIDEBAR NAVIGATION ===== */
function toggleNavGroup(groupName) {
	const grp = document.querySelector(`[data-nav-group="${groupName}"]`);
	if (!grp) return;
	const open = grp.classList.toggle("open");
	const btn = grp.querySelector(`:scope > [data-nav-toggle="${groupName}"]`);
	if (btn) btn.setAttribute("aria-expanded", open ? "true" : "false");
}

function setTab(t) {
	St.tab = t;
	setText("pg_ttl", Titles[t] || "BlindNav");
	el("sidebar")?.classList.remove("open");

	const activeNav = el(isAdmin() ? "nav_admin" : "nav_user");
	document.querySelectorAll(".tab-btn, #nav_user .tab").forEach((b) => {
		b.classList.toggle("act", b.dataset.tab === t && activeNav?.contains(b));
	});
	document.querySelectorAll(".nav-grp").forEach((g) => g.classList.remove("has-act"));
	if (activeNav) {
		const activeBtn = activeNav.querySelector(`[data-tab="${t}"]`);
		let parentGrp = activeBtn?.closest(".nav-grp");
		while (parentGrp && activeNav.contains(parentGrp)) {
			parentGrp.classList.add("has-act", "open");
			const tog = parentGrp.querySelector(":scope > .nav-parent");
			if (tog) tog.setAttribute("aria-expanded", "true");
			parentGrp = parentGrp.parentElement?.closest(".nav-grp");
		}
	}

	document.querySelectorAll(".pg").forEach((p) => p.classList.toggle("act", p.id === `p_${t}`));
	if (t === "map") {
		if (!MapRef.osm) initMap();
		lastGpsKey = "";
		setTimeout(() => MapRef.osm?.invalidateSize(), 90);
		fetchTrips();
		if (St.lastTel) updateGpsUI(St.lastTel.gps || {}, St.lastTel.hardware?.gps);
	}
	if (t === "test_live" && St.lastTel) {
		lastRadarKey = "";
		drawRadar(St.lastTel.obstacles || []);
	}
	if (t === "alr") { fetchAlerts(); fetchFallHistory(); }
	if (t === "cfg_hw_conn" && St.lastTel) {
		DomCache.delete("hw_cards");
		DomCache.delete("wrn_list");
		renderHardwareTab(St.lastTel.hardware, St.lastTel.warnings);
	}
	if (t === "cfg_hw_imu") setTimeout(() => window.dispatchEvent(new Event("resize")), 60);
	if (t === "cfg_ai_model") loadModelsAndTrackers();
	if (t === "cfg_ai_train") { loadTrainingModels(); pollTrainingJob(); }
	if (t === "log") fetchLogs();
	if (["user_cfg", "cfg_hw_conn", "cfg_hw_audio", "cfg_hw_imu", "cfg_ai_vlm", "cfg_ai_fall"].includes(t)) loadSettings();
}

/* ===== AUTH & ROLE SHELL ===== */
function stopRealtime() {
	St.wsClosing = true;
	if (St.reconnectTimer) { clearTimeout(St.reconnectTimer); St.reconnectTimer = null; }
	if (St.pollTimer) { clearInterval(St.pollTimer); St.pollTimer = null; }
	if (St.trainingPollTimer) { clearInterval(St.trainingPollTimer); St.trainingPollTimer = null; }
	if (St.ws) { try { St.ws.close(); } catch (_) {} St.ws = null; }
	const vImg = el("v_img");
	if (vImg) vImg.removeAttribute("src");
	const vWrp = el("v_wrp"), park = el("video_parking");
	if (vWrp && park && vWrp.parentElement !== park) park.appendChild(vWrp);
	DomCache.clear();
	lastRadarKey = "";
	lastGpsKey = "";
}

function showAuthGate(errMsg = "") {
	stopRealtime();
	St.user = null;
	el("app-shell")?.classList.add("hid");
	el("sos-modal")?.classList.add("hid");
	el("auth-gate")?.classList.remove("hid");
	const errEl = el("auth_err");
	if (errEl) {
		errEl.textContent = errMsg;
		errEl.classList.toggle("hid", !errMsg);
	}
	if (el("lg_pwd")) el("lg_pwd").value = "";
}

function enterApp(user) {
	St.user = user;
	const admin = user.role === "admin";
	el("auth-gate")?.classList.add("hid");
	el("auth_err")?.classList.add("hid");
	el("app-shell")?.classList.remove("hid");

	el("nav_admin")?.classList.toggle("hid", !admin);
	el("nav_user")?.classList.toggle("hid", admin);
	document.querySelectorAll("[data-admin-only]").forEach((n) => n.classList.toggle("hid", !admin));
	document.querySelectorAll("[data-user-only]").forEach((n) => n.classList.toggle("hid", admin));

	setText("sb_ver", admin ? "Admin" : "Care");
	setText("sb_sub", admin ? "Quản trị kỹ thuật" : "Theo dõi người thân");
	setText("sb_usr_name", user.display_name || user.username);
	const rt = el("sb_role_tag");
	if (rt) {
		rt.textContent = admin ? "ADMIN" : "NGƯỜI THÂN";
		rt.className = "tag " + (admin ? "wrn" : "inf");
	}

	const vWrp = el("v_wrp");
	const slot = el(admin ? "a_video_slot" : "u_video_slot");
	if (vWrp && slot) slot.appendChild(vWrp);
	const vImg = el("v_img");
	if (vImg) vImg.src = apiUrl(`/api/video_feed?t=${Date.now()}`);

	if (admin) {
		setTab("cfg_ai_model");
		loadModelsAndTrackers();
		loadTrainingModels();
		pollTrainingJob();
	} else {
		if (!MapRef.osm) initMap();
		setTab("user_home");
	}
	loadSettings();
	St.wsClosing = false;
	connectWS();
}

/* ===== SETTINGS (STREAMLINED) ===== */
function setSpeakerVolume(value) {
	const volume = Math.max(0, Math.min(100, Number(value) || 0));
	St.speakerVolume = volume / 100;
	if (el("speaker_volume")) el("speaker_volume").value = String(volume);
	setText("speaker_volume_value", `${volume}%`);
	if (el("u_speaker_volume")) el("u_speaker_volume").value = String(volume);
	setText("u_speaker_volume_val", `${volume}%`);
}

async function saveSpeakerVolume(value) {
	try {
		await apiFetch("/api/settings", {
			method: "PUT",
			body: JSON.stringify({ speaker_volume: Number(value) }),
		});
		toast("Đã lưu âm lượng loa.", "ok");
	} catch (err) {
		toast("Không lưu được âm lượng: " + err.message, "err");
		await loadSettings();
	}
}

function setEmergencyDistance(value) {
	const num = Number(value);
	const clamped = Number.isFinite(num) ? num : 1.0;
	const dist = Math.max(0.2, Math.min(3.5, Math.round(clamped * 20) / 20));
	if (el("u_emergency_distance_m")) el("u_emergency_distance_m").value = dist.toFixed(2);
	setText("u_emergency_distance_m_val", `${dist.toFixed(2)} m`);
	if (el("cfg_emg")) el("cfg_emg").value = dist.toFixed(2);
	setText("u_thr", `${dist.toFixed(2)}m`);
}

async function saveEmergencyDistance(value) {
	const num = Number(value);
	const clamped = Number.isFinite(num) ? num : 1.0;
	const dist = Math.max(0.2, Math.min(3.5, Math.round(clamped * 20) / 20));
	try {
		await apiFetch("/api/settings", {
			method: "PUT",
			body: JSON.stringify({ emergency_distance_m: dist }),
		});
		setEmergencyDistance(dist);
		toast(`Đã lưu khoảng cách cảnh báo: ${dist.toFixed(2)} m.`, "ok");
	} catch (err) {
		toast("Không lưu được khoảng cách cảnh báo: " + err.message, "err");
		await loadSettings();
	}
}

async function loadSettings() {
	if (!St.user) return;
	try {
		const res = await apiFetch("/api/settings");
		const s = res.settings || {};
		setSpeakerVolume(s.speaker_volume ?? 100);
		setEmergencyDistance(s.emergency_distance_m ?? 1.0);
		if (el("u_tts_enabled")) el("u_tts_enabled").checked = s.tts_enabled !== false;
		if (!isAdmin()) return;

		if (el("cfg_tts_enabled")) el("cfg_tts_enabled").checked = s.tts_enabled !== false;
		if (el("cfg_tts_cd")) el("cfg_tts_cd").value = s.tts_cooldown_s ?? 4.0;
		if (el("cfg_dev_name")) el("cfg_dev_name").value = s.device_name || "";
		if (el("cfg_emg")) el("cfg_emg").value = s.emergency_distance_m ?? 1.0;
		if (el("cfg_trig")) el("cfg_trig").value = s.ultrasonic_trig_pin ?? 27;
		if (el("cfg_echo")) el("cfg_echo").value = s.ultrasonic_echo_pin ?? 17;
		if (el("cfg_gps_port")) el("cfg_gps_port").value = s.gps_port ?? "auto";
		if (el("cfg_gps_baud")) el("cfg_gps_baud").value = String(s.gps_baudrate ?? 9600);
		if (el("cfg_vlm_provider")) el("cfg_vlm_provider").value = s.vlm_provider || "openrouter";
		if (el("cfg_vlm_url")) el("cfg_vlm_url").value = s.vlm_url ?? "https://openrouter.ai/api/v1/chat/completions";
		if (el("cfg_vlm_model")) el("cfg_vlm_model").value = s.vlm_model ?? "google/gemma-4-26b-a4b-it:free";
		if (el("cfg_vlm_pin")) el("cfg_vlm_pin").value = s.vlm_button_pin ?? 12;

		if (el("r_conf")) el("r_conf").value = s.conf_threshold ?? 0.50;
		setText("v_conf", fmt(s.conf_threshold ?? 0.50, 2));
		if (el("r_nms")) el("r_nms").value = s.nms_threshold ?? 0.45;
		setText("v_nms", fmt(s.nms_threshold ?? 0.45, 2));

		if (el("cfg_fall_mode")) el("cfg_fall_mode").value = s.fall_detect_mode ?? "ml";
		if (el("cfg_fall_ml_thr")) el("cfg_fall_ml_thr").value = s.fall_ml_threshold ?? 0.60;
		if (el("cfg_fall_low_h")) el("cfg_fall_low_h").value = s.fall_low_height_m ?? 0.65;
		if (el("cfg_fall_low_h_en")) el("cfg_fall_low_h_en").value = String(s.fall_low_height_enabled ?? true);
	} catch (_) {}
}

async function saveHwConnSettings() {
	if (!isAdmin()) return;
	const payload = {
		device_name: el("cfg_dev_name")?.value.trim() || "BlindNav-Pi4-01",
		emergency_distance_m: parseFloat(el("cfg_emg")?.value || "1.0"),
		ultrasonic_trig_pin: parseInt(el("cfg_trig")?.value || "27", 10),
		ultrasonic_echo_pin: parseInt(el("cfg_echo")?.value || "17", 10),
		gps_port: el("cfg_gps_port")?.value.trim() || "auto",
		gps_baudrate: parseInt(el("cfg_gps_baud")?.value || "9600", 10),
	};
	try {
		await apiFetch("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
		setEmergencyDistance(payload.emergency_distance_m);
		toast("Đã lưu cấu hình cảm biến và kết nối.", "ok");
	} catch (err) {
		toast("Lỗi lưu cấu hình: " + err.message, "err");
	}
}

async function saveAudioSettings() {
	if (!isAdmin()) return;
	const payload = {
		speaker_volume: parseInt(el("speaker_volume")?.value || "100", 10),
		tts_enabled: Boolean(el("cfg_tts_enabled")?.checked),
		tts_cooldown_s: parseFloat(el("cfg_tts_cd")?.value || "4"),
	};
	try {
		await apiFetch("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
		setSpeakerVolume(payload.speaker_volume);
		toast("Đã lưu cấu hình âm thanh và giọng nói.", "ok");
	} catch (err) {
		toast("Lỗi lưu cấu hình âm thanh: " + err.message, "err");
	}
}

async function saveFallSettings() {
	if (!isAdmin()) return;
	const payload = {
		fall_detect_mode: el("cfg_fall_mode")?.value || "ml",
		fall_ml_threshold: parseFloat(el("cfg_fall_ml_thr")?.value || "0.60"),
		fall_low_height_m: parseFloat(el("cfg_fall_low_h")?.value || "0.65"),
		fall_low_height_enabled: (el("cfg_fall_low_h_en")?.value ?? "true") === "true",
	};
	try {
		await apiFetch("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
		toast("Đã lưu thông số cảnh báo té ngã.", "ok");
	} catch (err) {
		toast("Lỗi lưu thông số té ngã: " + err.message, "err");
	}
}

async function saveVlmSettings() {
	if (!isAdmin()) return;
	const prov = el("cfg_vlm_provider")?.value || "openrouter";
	const defUrl = prov === "openrouter" ? "https://openrouter.ai/api/v1/chat/completions" : "http://127.0.0.1:11434";
	const defModel = prov === "openrouter" ? "google/gemma-4-26b-a4b-it:free" : "qwen2.5vl:3b";
	const payload = {
		vlm_provider: prov,
		vlm_url: el("cfg_vlm_url")?.value.trim() || defUrl,
		vlm_model: el("cfg_vlm_model")?.value.trim() || defModel,
		vlm_button_pin: parseInt(el("cfg_vlm_pin")?.value || "12", 10),
	};
	try {
		await apiFetch("/api/settings", { method: "PUT", body: JSON.stringify(payload) });
		toast("Đã lưu cấu hình VLM và nút bấm GPIO.", "ok");
	} catch (err) {
		toast("Lỗi lưu cấu hình VLM: " + err.message, "err");
	}
}

/* ===== MODELS & TRACKERS ===== */
async function loadModelsAndTrackers(showToast = false) {
	if (!isAdmin()) return false;
	const sm = el("sel_model"), st = el("sel_tracker");
	if (!sm || !st) return false;
	let modelOk = false, trackerOk = false;

	try {
		const mRes = await apiFetch("/api/models");
		St.models = mRes.models || [];
		const availCnt = St.models.filter((m) => m.available).length;
		setText("ai_cnt_tag", `${availCnt}/${St.models.length} models`);
		if (!St.models.length) {
			sm.innerHTML = `<option value="">Không tìm thấy file model trong weights/</option>`;
		} else {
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
			if (el("r_conf")) el("r_conf").value = mRes.active.conf_threshold ?? 0.50;
			setText("v_conf", fmt(mRes.active.conf_threshold ?? 0.50, 2));
			if (el("r_nms")) el("r_nms").value = mRes.active.nms_threshold ?? 0.45;
			setText("v_nms", fmt(mRes.active.nms_threshold ?? 0.45, 2));
		}
		modelOk = St.models.length > 0;
	} catch (err) {
		sm.innerHTML = `<option value="">Lỗi tải model: ${esc(err.message)}</option>`;
	}

	try {
		const tRes = await apiFetch("/api/trackers");
		St.trackers = tRes.trackers || [];
		st.innerHTML = St.trackers.map((t) =>
			`<option value="${esc(t.id)}" ${t.id === tRes.active_tracker_id ? "selected" : ""}>${esc(t.name)} - ${esc(t.badge)}</option>`
		).join("");
		if (tRes.active_tracker_id) st.value = tRes.active_tracker_id;
		renderTrackerCards(tRes.active_tracker_id);
		trackerOk = St.trackers.length > 0;
	} catch (err) {
		st.innerHTML = `<option value="">Lỗi tải tracker: ${esc(err.message)}</option>`;
	}

	if (showToast && modelOk && trackerOk) {
		toast(`Đã tải ${St.models.length} model và ${St.trackers.length} tracker.`, "ok");
	}
	return modelOk && trackerOk;
}

function renderTrackerCards(activeId) {
	const box = el("trk_cards");
	if (!box) return;
	box.innerHTML = St.trackers.map((t) => `
		<button type="button" class="trk-opt ${t.id === activeId ? "act" : ""}" data-tid="${esc(t.id)}">
			<strong>${esc(t.name)} <span class="tag ${t.recommended ? "ok" : "inf"}" style="font-size:9.5px">${esc(t.badge)}</span></strong>
			<span>${esc(t.description)}</span>
		</button>
	`).join("");
	box.querySelectorAll(".trk-opt").forEach((btn) => {
		btn.addEventListener("click", () => {
			if (el("sel_tracker")) el("sel_tracker").value = btn.dataset.tid;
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
		toast(res.message || "Đã đổi thuật toán tracking.", "ok");
		renderTrackerCards(trackerId);
	} catch (err) {
		toast("Lỗi đổi tracker: " + err.message, "err");
	}
}

async function applyModelAndTracker() {
	const btn = el("b_apply_ai");
	const modelId = el("sel_model")?.value;
	const trackerId = el("sel_tracker")?.value;
	const conf = parseFloat(el("r_conf")?.value || "0.5");
	const nms = parseFloat(el("r_nms")?.value || "0.45");
	if (btn) { btn.disabled = true; btn.textContent = "Đang nạp..."; }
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
		if (btn) { btn.disabled = false; btn.textContent = "Áp dụng Model & Tracker"; }
	}
}

/* ===== SHARED VOICE SYNC & SOS POPUP ===== */
function syncVoiceOutput(d, emg) {
	const tts = d.tts || {};
	const hasNewTtsId = Boolean(tts.last_id && tts.last_id !== St.lastSpokenTtsId);
	const isUrgentVoice = ["emergency", "sos", "stop", "priority", "caregiver", "sos_ack"].includes(tts.last_priority);
	const stLabel = tts.mode === "emergency"
		? "KHẨN CẤP (BÍP)"
		: (tts.hardware_played ? "Loa Pi: Đang dùng" : (St.browserVoice ? "Loa web: BẬT" : "Sẵn sàng"));
	const stCls = tts.mode === "emergency" ? "tag dng" : "tag ok";
	setText("p_st", stLabel);
	if (el("p_st")) el("p_st").className = stCls;
	setText("p_st_audio", stLabel);
	if (el("p_st_audio")) el("p_st_audio").className = stCls;

	if (tts.mode === "emergency") {
		const emgDistTxt = fmt((d.ultrasonic && d.ultrasonic.emergency_distance_m != null) ? d.ultrasonic.emergency_distance_m : 1.0, 2);
		setText("tts_last", `Chế độ khẩn cấp (<${emgDistTxt}m): Dừng lại + bíp 700Hz (${fmt(tts.beep_interval_s, 2)}s/lần)`);
		setText("u_tts_last", "Cảnh báo: Có vật cản rất gần phía trước.");
		if (hasNewTtsId && St.lastSpokenTtsId !== 0 && isUrgentVoice && tts.last_text && !tts.hardware_played) {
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
			setText("tts_last", `Dẫn hướng gần nhất (${tts.hardware_played ? "Loa Pi" : "Trình duyệt"}): "${tts.last_text}"`);
			setText("u_tts_last", `Lời nhắc gần nhất: "${tts.last_text}"`);
		}
		if (tts.last_id && tts.last_id !== St.lastSpokenTtsId) {
			if (St.lastSpokenTtsId !== 0 && tts.last_text && !tts.hardware_played) {
				speakBrowser(tts.last_text, tts.last_priority || "normal");
			}
			St.lastSpokenTtsId = tts.last_id;
		}
	}
	void emg;
}

function updateSosModal(fall, emg) {
	const silSeq = Number(fall.silence_seq || 0);
	if (silSeq > St.lastSilenceSeq) {
		St.lastSilenceSeq = silSeq;
		try { window.speechSynthesis?.cancel(); } catch (_) {}
	}
	const sosModal = el("sos-modal");
	if (!sosModal) return;
	const showSos = Boolean(fall.is_countdown || fall.sos_active);
	const ev = fall.sos_event || {};
	const sosKey = showSos ? (ev.timestamp || "active") : "";
	if (!showSos) {
		St.dismissedSosKey = "";
		sosModal.classList.add("hid");
		el("b_hdr_sos")?.classList.toggle("hid", !emg);
		return;
	}
	const isDismissed = St.dismissedSosKey !== "" && St.dismissedSosKey === sosKey;
	sosModal.classList.toggle("hid", isDismissed);
	el("b_hdr_sos")?.classList.remove("hid");
	if (isDismissed) return;

	const gp = ev.gps || {};
	const im = ev.imu || {};
	setText("sos_title", "CẢNH BÁO TÉ NGÃ KHẨN CẤP");
	const silNote = fall.silenced ? " · Đã tắt âm trên hộp" : "";
	setText("sos_sub", `Lúc ${formatVnDateTime(ev.timestamp)} · ${gp.fix ? "Có định vị" : "Không có tọa độ GPS"}${silNote}`);
	setText("sos_badge", "SOS");
	el("sos_body")?.classList.remove("hid");
	const imgEl = el("sos_img");
	if (imgEl) {
		const snapUrl = apiUrl(`${ev.snapshot_path || "/api/sos/latest_image"}?t=${encodeURIComponent(ev.timestamp || Date.now())}`);
		if (imgEl.dataset.ts !== (ev.timestamp || "1")) {
			imgEl.dataset.ts = ev.timestamp || "1";
			imgEl.src = snapUrl;
		}
	}
	const gpsMeta = gp.lat != null && gp.lon != null ? `${fmt(gp.lat, 6)}, ${fmt(gp.lon, 6)}` : "Không có GPS";
	setText("sos_meta", isAdmin()
		? `GPS: ${gpsMeta} | Va đập: ${fmt(im.impact_g, 2)}g | Nghiêng: ${fmt(im.tilt_change_deg, 1)}°`
		: `Tọa độ: ${gpsMeta}${fall.acked ? ` · Đã xác nhận bởi ${fall.acked_by || "Người thân"}` : ""}`);
	const mapLink = el("sos_maps_link");
	if (mapLink) {
		if (gp.maps_url) {
			mapLink.href = gp.maps_url;
			mapLink.classList.remove("hid");
		} else {
			mapLink.classList.add("hid");
		}
	}
	el("b_sos_ack")?.classList.toggle("hid", Boolean(fall.acked));
}

/* ===== HONEST GPS LABEL ===== */
function getGpsText(g = {}) {
	if (g.has_fix && g.lat != null && g.lng != null) {
		return (g.satellites ?? 0) >= 6 ? "Tốt" : "Yếu";
	}
	if (g.simulated && g.lat != null && g.lng != null) return "Mô phỏng";
	if (g.status === "error") return "Lỗi định vị";
	return "Chưa có tín hiệu";
}

function getPostureState(imu = {}, fall = {}) {
	if (fall.sos_active) return { text: "Cần giúp đỡ", isErr: false };
	if (!imu.available && !imu.simulated) return { text: "Lỗi cảm biến", isErr: true };
	const absP = Math.abs(Number(imu.pitch_deg || 0)), absR = Math.abs(Number(imu.roll_deg || 0));
	if (absP > 55 || absR > 55) return { text: "Nghiêng mạnh / Nằm", isErr: false };
	if (absP > 22 || absR > 22) return { text: "Đang cúi / Nghiêng", isErr: false };
	return { text: "Đang đứng thẳng", isErr: false };
}

function renderVlmState(vlm = {}, camIsError = false) {
	const applyBtn = (btnId, stId, txtId, compact) => {
		const btn = el(btnId), st = el(stId), tx = el(txtId);
		if (!st || !tx) return;
		if (camIsError && !vlm.running && !vlm.active) {
			if (btn) { btn.textContent = compact ? "Mô tả xung quanh" : "Mô tả VLM"; btn.className = "btn sm pri"; }
			st.textContent = "Lỗi camera"; st.className = "tag err";
			tx.textContent = "Không thể mô tả vì camera đang lỗi.";
			return;
		}
		if (vlm.running || vlm.active) {
			if (btn) { btn.textContent = compact ? "Dừng mô tả" : "Tắt VLM"; btn.className = "btn sm dng"; }
			st.textContent = "Đang mô tả"; st.className = "tag inf";
		} else {
			if (btn) { btn.textContent = compact ? "Mô tả xung quanh" : "Mô tả VLM"; btn.className = "btn sm pri"; }
			if (vlm.last_error && !vlm.last_text) {
				st.textContent = "Lỗi VLM"; st.className = "tag err";
			} else if (vlm.last_text) {
				st.textContent = compact ? "Đã xong" : `VLM: ${fmt(vlm.last_latency_s, 1)}s`;
				st.className = "tag ok";
			} else {
				st.textContent = compact ? "Sẵn sàng" : "VLM: TẮT";
				st.className = "tag";
			}
		}
		if (vlm.last_text) tx.textContent = vlm.last_text;
		else if (vlm.last_error) tx.textContent = `Lỗi VLM: ${vlm.last_error}`;
	};
	applyBtn("b_vlm_toggle_u", "u_vlm_state", "u_vlm_txt", true);
	applyBtn("b_vlm_toggle", "vlm_state", "vlm_txt", false);
	applyBtn("b_vlm_test_cfg", "cfg_vlm_state", "cfg_vlm_txt", false);
	const kEl = el("cfg_vlm_key_status");
	if (kEl) {
		const prov = vlm.provider || el("cfg_vlm_provider")?.value || "openrouter";
		if (prov === "openrouter") {
			kEl.textContent = vlm.openrouter_key_set
				? "Đã nhận biến môi trường OPENROUTER_API_KEY."
				: "Thiếu OPENROUTER_API_KEY trong môi trường hoặc file 3_web_dashboard/.env.";
			kEl.className = vlm.openrouter_key_set ? "mut" : "mut u-err-inline";
		} else {
			kEl.textContent = "Chế độ Ollama không cần OPENROUTER_API_KEY.";
			kEl.className = "mut";
		}
	}
}

/* ===== TELEMETRY UI UPDATE ===== */
function updateUI(d) {
	if (!St.user) return;
	St.lastTel = d;
	const admin = isAdmin();
	setText("sb_dev", d.device_name || "BlindNav-Pi4-01");
	setText("sb_api", admin ? "ONLINE" : "Đang hoạt động");
	if (el("sb_api")) el("sb_api").style.color = "#10b981";

	const emg = Boolean(d.emergency);
	const g = d.gps || {};
	const fall = d.fall || {};
	const vlm = d.vlm || {};
	const obs = d.obstacles || [];
	const imu = d.imu || {};
	const us = d.ultrasonic || {};
	const warnings = d.warnings || [];
	const fp = d.free_path || {};
	const hw = d.hardware || {};
	const cam = hw.camera || {};

	const hwItems = [cam, hw.ultrasonic, hw.gps, hw.mpu6050, hw.vlm_button].filter(Boolean);
	const errItems = hwItems.filter((it) => it.status === "error" && !it.simulated);
	const camIsError = admin
		? (cam.mode === "error" || cam.status === "error")
		: (d.camera_status === "error" || d.camera_mode === "error" || !d.camera_available);
	const camErrMsg = admin ? (cam.last_error || cam.message || "") : (d.camera_error || "");

	el("v_alr")?.classList.toggle("hid", !emg);
	el("b_emg")?.classList.toggle("hid", !emg);
	const bCon = el("b_con");
	if (bCon) {
		if (emg) {
			bCon.textContent = "KHẨN CẤP"; bCon.className = "pil emg";
			setText("t_emg", admin ? `CẢNH BÁO KHẨN CẤP: ${d.emergency_reason || "Vật cản quá gần"}` : "CẢNH BÁO: Có tình huống cần chú ý ngay.");
		} else if (admin && errItems.length > 0) {
			bCon.textContent = `LỖI PHẦN CỨNG (${errItems.length})`; bCon.className = "pil err";
		} else if (admin && warnings.length > 0) {
			bCon.textContent = `Cảnh báo (${warnings.length})`; bCon.className = "pil wrn";
		} else if (!admin && (camIsError || imu.status === "error" || us.status === "error")) {
			bCon.textContent = "Lỗi thiết bị"; bCon.className = "pil err";
		} else {
			bCon.textContent = admin ? "Phần cứng ổn định" : "An toàn"; bCon.className = "pil ok";
		}
	}

	const lanVi = { left: "Bên trái", center: "Trước mặt", right: "Bên phải" };
	const gpsText = getGpsText(g);
	setText("h_gps_lbl", gpsText);
	if (el("h_gps_lbl")) el("h_gps_lbl").className = g.status === "error" ? "u-err-inline" : "";
	setText("map_gps_lbl", `Tín hiệu định vị: ${gpsText}${g.status === "error" && (g.message || hw.gps?.message) ? ` - ${g.message || hw.gps?.message}` : ""}`);
	updateGpsUI(g, hw.gps);

	const unacked = String(d.unacked_alerts ?? 0);
	setText("bdg_alr_u", unacked);
	setText("bdg_alr_a", unacked);
	if (el("bdg_alr_u")) el("bdg_alr_u").className = (d.unacked_alerts ?? 0) > 0 ? "bdg dng" : "bdg";
	if (el("bdg_alr_a")) el("bdg_alr_a").className = (d.unacked_alerts ?? 0) > 0 ? "bdg dng" : "bdg";

	updateSosModal(fall, emg);
	syncVoiceOutput(d, emg);
	renderVlmState(vlm, camIsError);

	const posture = getPostureState(imu, fall);
	const cm = d.caregiver_last_message;
	if (cm && cm.text) {
		setText("u_msg_last", `Vừa gửi: "${cm.text}"`);
		setText("a_msg_last", `Vừa gửi: "${cm.text}"`);
	}

	if (!admin) {
		setText("u_posture", posture.text);
		if (el("u_posture")) el("u_posture").className = posture.isErr ? "u-err-inline" : "";
		setText("u_gps_lbl", gpsText);
		if (el("u_gps_lbl")) el("u_gps_lbl").className = g.status === "error" ? "u-err-inline" : "";
		el("u_cam_err")?.classList.toggle("hid", !camIsError);
		setText("u_cam_err_txt", camErrMsg || "Không kết nối được camera.");

		const stTag = el("u_safe_tag");
		if (stTag) {
			if (fall.sos_active || emg) { stTag.textContent = "Khẩn cấp"; stTag.className = "tag dng"; }
			else if (fall.is_countdown) { stTag.textContent = "Cần chú ý"; stTag.className = "tag wrn"; }
			else if (camIsError || imu.status === "error" || us.status === "error") { stTag.textContent = "Lỗi thiết bị"; stTag.className = "tag err"; }
			else { stTag.textContent = "An toàn"; stTag.className = "tag ok"; }
		}

		setText("v_badge", camIsError ? "LỖI CAMERA" : (d.camera_mode === "video" ? "VIDEO MẪU" : "LIVE"));
		if (el("v_dot")) el("v_dot").className = "dot" + (camIsError ? " dng" : (d.camera_mode === "video" ? " wrn" : ""));

		const seen = new Set();
		const simpleObs = [];
		for (const o of obs) {
			const nm = viObsName(o.class_name);
			const dir = lanVi[o.lane] || "Trước mặt";
			const k = `${nm}|${dir}`;
			if (seen.has(k)) continue;
			seen.add(k);
			simpleObs.push({ nm, dir, emg: Boolean(o.is_emergency) });
		}
		setText("u_obs_cnt", String(simpleObs.length));
		setHtml("u_obs_list", simpleObs.length
			? simpleObs.map((it) => `
				<div class="obs_i ${it.emg ? "emg" : ""}">
					<strong>${esc(it.nm)}</strong>
					<span class="mut">${esc(it.dir)}</span>
				</div>`).join("")
			: `<div class="mut">${camIsError && us.distance_m == null ? "Không có dữ liệu từ camera và siêu âm." : "Chưa phát hiện vật cản."}</div>`);
		if (St.tab === "alr" && Date.now() - St.lastAlertFetch > 1800) {
			St.lastAlertFetch = Date.now();
			fetchAlerts();
		}
		return;
	}

	// ============ ADMIN UI UPDATE ============
	setText("sb_plat", d.system?.is_raspberry_pi ? "RPi 4" : (d.system?.platform || "EDGE"));
	setText("sb_mdl", d.model?.family ? `${d.model.family} (${d.model.imgsz})` : "--");
	setText("sb_trk", d.tracker?.id || "--");

	const dist = us.distance_m;
	const usIsErr = us.status === "error" && !us.simulated;
	setText("h_us", dist != null ? `${fmt(dist, 2)}m${us.simulated ? " (mô phỏng)" : ""}` : (usIsErr ? "Lỗi" : "--"));
	if (el("h_us")) el("h_us").className = usIsErr ? "u-err-inline" : "";
	setText("h_fps", fmt(d.fps, 1));
	setText("kp_fps", `${fmt(d.fps, 1)} FPS`);
	setText("kp_inf", `${fmt(d.model?.last_inference_ms, 1)} ms`);
	setText("kp_trk", `${fmt(d.tracker?.last_tracking_ms, 1)} ms`);

	const sys = d.system || {};
	setText("h_cpu", sys.cpu_percent != null ? `${fmt(sys.cpu_percent, 0)}%` : "--");
	setText("kp_ram", sys.ram_percent != null ? `${fmt(sys.ram_percent, 0)}%` : "--");
	setText("h_tmp", sys.cpu_temp_c != null ? `${fmt(sys.cpu_temp_c, 1)}°C` : "--");
	setText("h_tmp_lbl", sys.cpu_temp_c != null ? `${fmt(sys.cpu_temp_c, 0)}°C` : "--");
	setText("kp_sat", g.simulated ? "Mô phỏng" : String(g.satellites ?? 0));

	setText("h_dev_lbl", errItems.length > 0 ? `${errItems.length} lỗi` : (warnings.length > 0 ? `${warnings.length} cảnh báo` : "Ổn định"));
	if (el("h_dev_lbl")) el("h_dev_lbl").className = errItems.length > 0 ? "u-err-inline" : "";

	setText("a_posture", posture.text);
	if (el("a_posture")) el("a_posture").className = posture.isErr ? "u-err-inline" : "";
	setText("a_gps_lbl", gpsText);
	if (el("a_gps_lbl")) el("a_gps_lbl").className = g.status === "error" ? "u-err-inline" : "";
	const aSafeTag = el("a_safe_tag");
	if (aSafeTag) {
		if (fall.sos_active || emg) { aSafeTag.textContent = "Khẩn cấp"; aSafeTag.className = "tag dng"; }
		else if (errItems.length > 0) { aSafeTag.textContent = `${errItems.length} lỗi phần cứng`; aSafeTag.className = "tag err"; }
		else { aSafeTag.textContent = "Ổn định"; aSafeTag.className = "tag ok"; }
	}

	setText("ai_rt_tag", `RUNTIME: ${(d.model?.runtime || "--").toUpperCase()} ${(d.model?.precision || "").toUpperCase()}`);
	setText("ai_sz_tag", `IMGSZ: ${d.model?.imgsz || "--"} · ${d.model?.dataset || "--"}`);
	setHtml("ai_meta", `
		<span>Đang chạy: <strong style="color:var(--tx)">${esc(d.model?.name || "--")}</strong></span>
		<span>· Tracker: <strong style="color:var(--tx)">${esc(d.tracker?.name || "--")}</strong></span>
		${d.tracker?.backend_note ? `<span>· Re-ID: ${esc(d.tracker.backend_note)}</span>` : ""}
	`);

	const camModeTxt = cam.mode === "camera" ? "CAMERA THẬT" : (cam.mode === "video" ? "VIDEO MẪU" : (cam.mode === "standby" ? "STANDBY" : "LỖI CAMERA"));
	const camModeCls = cam.mode === "camera" ? "ok" : (cam.mode === "video" || cam.mode === "standby" ? "wrn" : "err");
	setText("c_cam_mode", camModeTxt);
	if (el("c_cam_mode")) el("c_cam_mode").className = `tag ${camModeCls}`;
	setText("v_badge", cam.mode === "camera" ? "LIVE" : (cam.mode === "video" ? "VIDEO MẪU" : (cam.mode === "standby" ? "STANDBY" : "LỖI CAMERA")));
	if (el("v_dot")) el("v_dot").className = "dot" + (cam.mode === "camera" ? "" : (cam.mode === "error" ? " dng" : " wrn"));
	el("a_cam_err")?.classList.toggle("hid", !camIsError);
	setText("a_cam_err_txt", camErrMsg || "Không kết nối được camera.");
	if (el("sel_cam_mode") && (cam.requested_mode === "camera" || cam.requested_mode === "standby")) {
		el("sel_cam_mode").value = cam.requested_mode;
	}

	// Sidebar error/warning strip & badges
	const wStrip = el("warn-strip");
	const badgeCount = errItems.length || warnings.length;
	if (wStrip) {
		wStrip.classList.toggle("hid", badgeCount === 0);
		wStrip.classList.toggle("is-err", errItems.length > 0);
	}
	setHtml("warn-chips", errItems.length > 0
		? errItems.map((it) => `<span class="warn-chip">${esc(it.name)}: LỖI</span>`).join("")
		: warnings.map((w) => `<span class="warn-chip">${esc(w.source)}: ${esc(w.code)}</span>`).join(""));
	if (el("bdg_wrn")) {
		el("bdg_wrn").textContent = String(badgeCount);
		el("bdg_wrn").className = `bdg ${errItems.length > 0 ? "" : "wrn"}${badgeCount === 0 ? " hid" : ""}`;
	}
	if (el("bdg_hw_err")) {
		el("bdg_hw_err").textContent = String(errItems.length);
		el("bdg_hw_err").classList.toggle("hid", errItems.length === 0);
	}

	// Ultrasonic
	const emgDist = us.emergency_distance_m ?? 1.0;
	setText("u_dst", dist != null ? `${fmt(dist, 2)} m` : (usIsErr ? "Lỗi" : "-- m"));
	setText("u_beam", String(us.beam_angle_deg ?? 30));
	setText("u_thr", `${fmt(emgDist, 2)}m`);
	if (el("u_bar")) {
		el("u_bar").style.width = (dist != null ? Math.min(100, Math.max(0, (dist / 4.0) * 100)) : 0) + "%";
		el("u_bar").style.background = dist == null ? "#ef4444" : (dist < emgDist ? "#ef4444" : (dist < 2.2 ? "#f59e0b" : "#10b981"));
	}
	if (el("u_mrk")) el("u_mrk").style.left = Math.min(100, Math.max(0, (emgDist / 4.0) * 100)) + "%";
	setText("u_tag", us.simulated ? "Mô phỏng" : (dist == null ? "Lỗi" : (dist < emgDist ? "Khẩn cấp" : (dist < 2.2 ? "Chú ý" : "An toàn"))));
	if (el("u_tag")) el("u_tag").className = "tag " + (us.simulated ? "wrn" : (dist == null ? "err" : (dist < emgDist ? "dng" : (dist < 2.2 ? "wrn" : "ok"))));

	const DMODE_NOTES = {
		ultrasonic_only: "Chỉ dùng HC-SR04 cho cảnh báo khẩn cấp.",
		camera_only: "Chỉ dùng Camera AI ước lượng khoảng cách.",
		auto_fusion: "Ưu tiên HC-SR04, chuyển camera khi mất echo.",
	};
	const activeDmode = d.distance_mode || "ultrasonic_only";
	document.querySelectorAll("[data-dmode]").forEach((b) => b.classList.toggle("act", b.dataset.dmode === activeDmode));
	setText("dmode_note", DMODE_NOTES[activeDmode] || "");

	// Technical obstacle list
	const srcTag = { ultrasonic_only: "US", camera_only: "CAM", fused_us_cam: "US+CAM", "fused_us+cam": "US+CAM", us_hold: "US*", no_distance: "--" };
	setHtml("l_obs", obs.length
		? obs.map((o) => {
			const dmTxt = o.distance_m != null ? `${fmt(o.distance_m, 2)}m` : "--";
			return `<div class="obs_i ${o.is_emergency ? "emg" : ""}"><div><strong>${o.track_id >= 0 ? "#" + o.track_id + " " : ""}${esc(viObsName(o.class_name))}</strong> · ${lanVi[o.lane] || o.lane} <span class="mut">(${Math.round((o.confidence || 0) * 100)}% · ${esc(srcTag[o.source] || o.source || "")})</span></div><strong>${dmTxt}</strong></div>`;
		}).join("")
		: `<div class="mut">${camIsError && dist == null ? "Không có dữ liệu do camera và siêu âm đang lỗi." : "Chưa có vật cản trong khung hình."}</div>`);
	setText("o_cnt", String(obs.length));
	if (St.tab === "test_live") drawRadar(obs);

	// Zone distance indicators
	const zd = fp.zone_distances || {}, zc = fp.zone_clear || {};
	[["LEFT", "fp_left", "fp_left_d"], ["CENTER", "fp_center", "fp_center_d"], ["RIGHT", "fp_right", "fp_right_d"]].forEach(([z, boxId, valId]) => {
		const isClr = zc[z] !== false;
		if (el(boxId)) el(boxId).className = `fp-z ${isClr ? "clear" : "blocked"}`;
		setText(valId, zd[z] != null ? `${fmt(zd[z], 1)}m` : "--");
	});
	const prio = fp.priority || "NONE";
	const obsStatusMap = {
		P0: ["Vật cản rất gần", "dng"],
		P1: ["Có vật cản phía trước", "wrn"],
		P2: ["Có vật cản bên cạnh", "inf"],
		NONE: ["Chưa phát hiện vật cản", "ok"],
	};
	const [stTxt, stCls] = obsStatusMap[prio] || obsStatusMap.NONE;
	setText("fp_dir", stTxt);
	if (el("fp_dir")) el("fp_dir").className = `tag ${stCls}`;
	setText("fp_prio", `Mức: ${prio}`);
	if (el("fp_prio")) el("fp_prio").className = `tag ${prio === "P0" ? "dng" : (prio === "P1" ? "wrn" : (prio === "P2" ? "inf" : ""))}`;
	setText("fp_ttc", (fp.top_ttc_sec != null && Number.isFinite(fp.top_ttc_sec)) ? `TTC: ${fmt(fp.top_ttc_sec, 1)}s` : "TTC: ∞");

	// Simulation banner status
	const isSim = Boolean(us.simulated || g.simulated || cam.mode === "video");
	const simParts = [];
	if (cam.mode === "video") simParts.push("Video mẫu");
	if (us.simulated) simParts.push(`Siêu âm ${fmt(dist, 2)} m`);
	if (g.simulated) simParts.push("GPS mô phỏng");
	setText("sim_cur_tag", isSim ? "Đang mô phỏng" : "Phần cứng thật");
	if (el("sim_cur_tag")) el("sim_cur_tag").className = "tag " + (isSim ? "wrn" : "ok");
	if (el("sim_banner")) el("sim_banner").className = `sim-banner${isSim ? "" : " real"}`;
	setText("sim_banner_txt", isSim
		? `Đang bật mô phỏng: ${simParts.join(" · ")}. Bấm Về phần cứng thật khi kiểm thử xong.`
		: "Đang dùng dữ liệu phần cứng thật. Thiết bị thiếu hoặc lỗi sẽ hiển thị đúng lỗi.");
	if (el("b_sim_video")) {
		el("b_sim_video").textContent = cam.mode === "video" ? "Tắt video mẫu" : "Chạy video mẫu";
		el("b_sim_video").className = cam.mode === "video" ? "btn wrn" : "btn pri";
	}

	// Admin IMU pose (honest error display)
	const imuOk = Boolean(imu.available || imu.simulated);
	el("imu_err_box")?.classList.toggle("hid", imuOk);
	setText("imu_err_txt", imu.message || imu.last_error || "Chưa kết nối được MPU-6050.");
	el("fall_imu_err_box")?.classList.toggle("hid", imuOk);
	setText("fall_imu_err_txt", imu.message || imu.last_error || "Kiểm tra kết nối ở mục Phần cứng → Cảm biến IMU.");

	const lowThr = Number(imu.low_height_threshold_m ?? 0.65);
	const editingThr = (document.activeElement === el("rng_imu_fall_thr") || document.activeElement === el("inp_imu_fall_thr"));
	if (!editingThr) {
		if (el("rng_imu_fall_thr")) el("rng_imu_fall_thr").value = lowThr.toFixed(2);
		if (el("inp_imu_fall_thr")) el("inp_imu_fall_thr").value = lowThr.toFixed(2);
	}
	if (el("chk_imu_fall_thr_en") && typeof imu.low_height_enabled === "boolean") {
		el("chk_imu_fall_thr_en").checked = imu.low_height_enabled;
	}
	if (el("imu_h_thr")) el("imu_h_thr").style.left = `${Math.max(0, Math.min(100, (lowThr / 1.5) * 100))}%`;
	setText("imu_h_thr_lbl", `Ngưỡng ngã: ${fmt(lowThr, 2)}m (${Math.round(lowThr * 100)}cm)`);

	if (!imuOk) {
		setText("imu_p", "--");
		setText("imu_r", "--");
		setText("imu_y", "--");
		setText("imu_h", "--");
		setText("imu_g", "--");
		setText("imu_h_big", "--");
		setText("imu_h_cm", "");
		setText("imu_h_sub", "Chưa có dữ liệu từ MPU-6050");
		if (el("imu_h_hero")) el("imu_h_hero").className = "imu-h-hero";
		if (el("imu_h_fill")) el("imu_h_fill").style.width = "0%";
		if (el("imu_h_badge")) { el("imu_h_badge").textContent = "LỖI CẢM BIẾN"; el("imu_h_badge").className = "tag err imu-h-badge"; }
		if (el("imu_still_lbl")) { el("imu_still_lbl").textContent = "Không có tín hiệu"; el("imu_still_lbl").className = "imu-still-tag"; }
	} else {
		const baseH = Number(imu.box_height_m ?? 1.0);
		const estH = Math.max(0, Number(imu.est_height_m ?? baseH));
		const minH = Math.max(0, Number(imu.min_height_m ?? estH));
		const dz = Number(imu.dz_m ?? 0);
		setText("imu_p", `${fmt(imu.display_pitch_deg ?? imu.pitch_deg, 1)}°`);
		setText("imu_r", `${fmt(imu.display_roll_deg ?? imu.roll_deg, 1)}°`);
		setText("imu_y", `${fmt(imu.display_yaw_deg ?? imu.yaw_deg, 1)}°`);
		setText("imu_h", `${fmt(estH, 2)}m`);
		setText("imu_g", `${fmt(imu.svm_g, 2)}g`);
		const zone = estH < lowThr ? "danger" : (estH < lowThr + 0.20 ? "warn" : "safe");
		if (el("imu_h_hero")) el("imu_h_hero").className = `imu-h-hero ${zone}`;
		setText("imu_h_big", `${fmt(estH, 2)} m`);
		setText("imu_h_cm", `(${Math.round(estH * 100)} cm)`);
		if (el("imu_h_badge")) {
			el("imu_h_badge").textContent = zone === "danger" ? `NGUY HIỂM (< ${Math.round(lowThr * 100)}cm)` : (zone === "warn" ? "HỘP THẤP" : "AN TOÀN");
			el("imu_h_badge").className = `tag imu-h-badge ${zone === "danger" ? "dng" : (zone === "warn" ? "wrn" : "ok")}`;
		}
		if (el("imu_h_fill")) el("imu_h_fill").style.width = `${Math.max(0, Math.min(100, (estH / 1.5) * 100))}%`;
		setText("imu_h_sub", `Gốc: ${fmt(baseH, 2)}m · Δh: ${dz >= 0 ? "+" : ""}${fmt(dz, 2)}m · Thấp nhất: ${fmt(minH, 2)}m`);
		if (el("imu_still_lbl")) {
			const isStill = Boolean(imu.stationary);
			el("imu_still_lbl").textContent = isStill ? "Đứng yên" : "Đang chuyển động";
			el("imu_still_lbl").className = "imu-still-tag " + (isStill ? "ok" : "mov");
		}
	}

	if (el("b_imu_flip_v")) {
		const vs = Number(imu.vert_sign ?? 1) < 0 ? -1 : 1;
		el("b_imu_flip_v").textContent = vs < 0 ? "↕ Đổi trục lên/xuống (-)" : "↕ Đổi trục lên/xuống (+)";
		el("b_imu_flip_v").className = vs < 0 ? "btn xs dng" : "btn xs wrn";
	}
	if (el("imu_axis_lbl")) {
		const tags = [];
		if (imu.zero_active) tags.push("Zero góc");
		if (imu.rot_active) tags.push(`Axis det=${fmt(imu.rot_det ?? 1, 3)}`);
		el("imu_axis_lbl").textContent = tags.length ? tags.join(" · ") : "Gốc mặc định";
	}
	if (Array.isArray(imu.recorded_directions)) {
		document.querySelectorAll(".imu-dir-chip").forEach((ch) => ch.classList.toggle("done", imu.recorded_directions.includes(ch.dataset.dir)));
	}

	const fState = fall.state || "NORMAL";
	setText("fall_st", imuOk || fall.sos_active || fall.is_countdown ? fState : "KHÔNG CÓ IMU");
	if (el("fall_st")) {
		el("fall_st").className = "tag " + (!imuOk && fState === "NORMAL"
			? "err"
			: (fState === "NORMAL" ? "ok" : (fState === "FREE_FALL" || fState === "POST_FALL_CHECK" ? "wrn" : "dng")));
	}
	const mlf = fall.ml_fall || {};
	setText("fall_mode_lbl", fall.mode || "ml");
	setText("fall_ml_p", mlf.available ? (mlf.ready ? `${fmt((mlf.last_prob || 0) * 100, 1)}% (${fmt(mlf.infer_ms || 0, 0)}ms)` : `buffer ${mlf.buffer_len || 0}/${mlf.window_size || 128}`) : "Chưa sẵn sàng");

	if (St.tab === "cfg_hw_conn") renderHardwareTab(hw, warnings);
	if (St.tab === "alr" && Date.now() - St.lastAlertFetch > 1800) {
		St.lastAlertFetch = Date.now();
		fetchAlerts();
	}
	if (St.tab === "log" && Date.now() - St.lastLogFetch > 1200) {
		St.lastLogFetch = Date.now();
		fetchLogs();
	}
}

/* ===== RADAR & MAP ===== */
function drawRadar(obs) {
	const rKey = obs.map((o) => `${o.lane}|${o.distance_m != null ? Number(o.distance_m).toFixed(2) : ""}|${o.is_emergency ? 1 : 0}`).join(";");
	if (rKey === lastRadarKey) return;
	lastRadarKey = rKey;
	const cvs = el("c_min");
	if (!cvs) return;
	const ctx = cvs.getContext("2d"), w = cvs.width, h = cvs.height;
	const cx = w / 2, cy = h * 0.84, mr = Math.min(w, h) * 0.74;
	ctx.fillStyle = "#040711"; ctx.fillRect(0, 0, w, h);
	ctx.strokeStyle = "rgba(34,211,238,0.18)";
	for (let i = 1; i <= 4; i++) {
		ctx.beginPath(); ctx.arc(cx, cy, (mr * i) / 4, Math.PI, 0); ctx.stroke();
	}
	ctx.fillStyle = "rgba(34,211,238,0.08)";
	ctx.beginPath(); ctx.moveTo(cx, cy);
	ctx.arc(cx, cy, mr, -Math.PI / 2 - Math.PI / 12, -Math.PI / 2 + Math.PI / 12);
	ctx.closePath(); ctx.fill();
	obs.forEach((o) => {
		const r = Math.min(4, o.distance_m || 2) * (mr / 4);
		const ang = o.lane === "left" ? -0.45 : (o.lane === "right" ? 0.45 : 0);
		ctx.fillStyle = o.is_emergency ? "#ef4444" : "#f59e0b";
		ctx.beginPath(); ctx.arc(cx + Math.sin(ang) * r, cy - Math.cos(ang) * r, 5.5, 0, Math.PI * 2); ctx.fill();
	});
	ctx.fillStyle = "#22d3ee"; ctx.beginPath(); ctx.arc(cx, cy, 6, 0, Math.PI * 2); ctx.fill();
}

function setMapLayer(key) {
	if (!MapRef.osm) return;
	const cfg = MAP_LAYERS[key] || MAP_LAYERS.g_road;
	St.mapLayer = key;
	if (MapRef.tile) { try { MapRef.osm.removeLayer(MapRef.tile); } catch (_) {} }
	MapRef.tile = L.tileLayer(cfg.url, { subdomains: cfg.subdomains, maxZoom: cfg.maxZoom, attribution: cfg.attribution }).addTo(MapRef.osm);
}

function initMap() {
	if (MapRef.osm || !el("m_osm")) return;
	if (typeof L === "undefined") {
		el("m_osm").innerHTML = `<div style="display:grid;place-items:center;height:100%;color:#f59e0b;padding:20px;text-align:center">Không tải được bản đồ.</div>`;
		return;
	}
	try {
		const m = L.map("m_osm").setView([16.0544, 108.2022], 12);
		const cfg = MAP_LAYERS.g_road;
		MapRef.tile = L.tileLayer(cfg.url, { subdomains: cfg.subdomains, maxZoom: cfg.maxZoom, attribution: cfg.attribution }).addTo(m);
		MapRef.trl = L.polyline([], { color: "#22d3ee", weight: 3 }).addTo(m);
		MapRef.usr = null;
		MapRef.osm = m;
	} catch (_) {}
}

function updateGpsUI(g = {}, gpsHw = {}) {
	const hasCoords = g.lat != null && g.lng != null;
	setText("m_crd", hasCoords ? `GPS ${fmt(g.lat, 6)}, ${fmt(g.lng, 6)}${g.simulated ? " (mô phỏng)" : ""}` : "Vị trí: Không có tín hiệu GPS");

	setText("map_adm_st", g.simulated ? "MÔ PHỎNG" : (g.has_fix ? "FIX OK" : (g.status === "error" ? "LỖI" : "CHỜ FIX")));
	setText("map_adm_lat", hasCoords ? fmt(g.lat, 6) : "--");
	setText("map_adm_lng", hasCoords ? fmt(g.lng, 6) : "--");
	setText("map_adm_sat", g.simulated ? "Mô phỏng" : String(g.satellites ?? 0));
	setText("map_adm_hdop", g.hdop != null ? fmt(g.hdop, 1) : "--");

	const ext = el("a_gmap_ext");
	if (ext) {
		if (hasCoords) {
			ext.href = `https://www.google.com/maps?q=${g.lat},${g.lng}`;
			ext.classList.remove("hid");
		} else {
			ext.classList.add("hid");
		}
	}

	const errOv = el("map_err_ov");
	if (errOv) {
		errOv.classList.toggle("hid", hasCoords || Boolean(St.fallMarker));
		if (!hasCoords && !St.fallMarker) {
			errOv.textContent = g.message || gpsHw?.message || "Chưa có tín hiệu GPS thật.";
		}
	}

	if (!MapRef.osm) return;
	const trailLen = Array.isArray(g.trail) ? g.trail.length : 0;
	const gpsKey = `${hasCoords ? `${fmt(g.lat, 6)},${fmt(g.lng, 6)}` : "none"}|${trailLen}|${St.lockMap ? 1 : 0}|${St.tab}`;
	if (gpsKey === lastGpsKey) return;
	lastGpsKey = gpsKey;
	if (hasCoords) {
		if (!MapRef.usr) {
			MapRef.usr = L.circleMarker([g.lat, g.lng], { radius: 9, color: "#fff", weight: 3, fillColor: "#0891b2", fillOpacity: 1 }).addTo(MapRef.osm);
		} else {
			MapRef.usr.setLatLng([g.lat, g.lng]);
		}
		if (Array.isArray(g.trail)) MapRef.trl?.setLatLngs(g.trail);
		if (St.lockMap && St.tab === "map") MapRef.osm.panTo([g.lat, g.lng], { animate: true, duration: 0.25 });
	} else {
		if (MapRef.usr) { MapRef.osm.removeLayer(MapRef.usr); MapRef.usr = null; }
		MapRef.trl?.setLatLngs([]);
	}
}

/* ===== HARDWARE, LOGS, ALERTS, HISTORY ===== */
function renderHardwareTab(hw = {}, warnings = []) {
	const box = el("hw_cards");
	if (!box) return;
	const items = [hw.camera, hw.ultrasonic, hw.gps, hw.mpu6050, hw.vlm_button].filter(Boolean);
	setHtml("hw_cards", items.map((c) => {
		const isOk = c.status === "ok" && c.available && !c.simulated;
		const isSim = Boolean(c.simulated);
		const cls = isOk ? "ok" : (c.status === "error" && !isSim ? "error" : "warning");
		const badge = isOk
			? `<span class="tag ok">HOẠT ĐỘNG</span>`
			: (isSim ? `<span class="tag wrn">MÔ PHỎNG</span>` : (c.status === "warning" ? `<span class="tag wrn">CHỜ TÍN HIỆU</span>` : `<span class="tag err">LỖI</span>`));
		const extras = Object.entries(c)
			.filter(([k]) => !["name", "status", "available", "simulated", "message", "last_error", "fallback_video"].includes(k))
			.map(([k, v]) => `<div class="hw-kv"><span>${esc(k)}</span><strong>${esc(v === "" || v === null || v === undefined ? "--" : v)}</strong></div>`)
			.join("");
		const errDetail = c.last_error && c.last_error !== c.message
			? `<div class="hw-err-note">${esc(c.last_error)}</div>`
			: "";
		return `<div class="hw-card ${cls}"><div class="c_hd" style="margin-bottom:4px"><div class="c_tt">${esc(c.name)}</div>${badge}</div><div class="hw-msg">${esc(c.message || "Không có thông tin.")}</div>${errDetail}${extras}</div>`;
	}).join(""));

	const errCount = items.filter((it) => it.status === "error" && !it.simulated).length;
	const totalIssues = warnings.length + (errCount > warnings.length ? errCount - warnings.length : 0);
	setText("wrn_cnt_tag", `${totalIssues} mục`);
	if (el("wrn_cnt_tag")) el("wrn_cnt_tag").className = "tag " + (errCount ? "err" : (warnings.length ? "wrn" : "ok"));
	setHtml("wrn_list", warnings.length
		? warnings.map((w) => `<div class="obs_i" style="border-color:rgba(239,68,68,.42)"><div><strong>[${esc(w.source)}] ${esc(w.code)}</strong><div class="mut">${esc(w.message)}</div></div><span class="tag ${w.severity === "ERR" ? "err" : "wrn"}">x${w.count}</span></div>`).join("")
		: `<div class="mut">${errCount ? "Có thiết bị đang lỗi ở các thẻ phía trên." : "Tất cả phần cứng đang hoạt động bình thường."}</div>`);
}

async function fetchLogs() {
	if (!isAdmin()) return;
	try {
		const src = el("f_log_src")?.value || "all";
		const lv = el("f_log_lv")?.value || "all";
		const q = (el("f_log_q")?.value || "").trim().toLowerCase();
		const res = await apiFetch(`/api/logs?source=${encodeURIComponent(src)}&level=${encodeURIComponent(lv)}&limit=180`);
		St.logs = res.logs || [];
		setText("log_stat_total", String(St.logs.length));
		setText("log_stat_warn", String(St.logs.filter((l) => l.lv === "WARN").length));
		setText("log_stat_err", String(St.logs.filter((l) => l.lv === "ERR").length));
		const shown = q ? St.logs.filter((l) => `${l.ts} ${l.src} ${l.lv} ${l.msg}`.toLowerCase().includes(q)) : St.logs;
		const term = el("t_term");
		if (!term) return;
		term.innerHTML = shown.map((l) => `<div class="term-ln"><span class="term-ts">[${esc(l.ts)}]</span><span class="term-src">${esc(l.src)}</span><span class="term-lv ${esc(l.lv)}">${esc(l.lv)}</span><span>${esc(l.msg)}</span></div>`).join("") || `<div class="mut">Không có dòng nhật ký phù hợp.</div>`;
		if (!St.logPaused) term.scrollTop = term.scrollHeight;
	} catch (_) {}
}

async function fetchAlerts() {
	try {
		const res = await apiFetch("/api/alerts");
		const items = res.items || [];
		const unacked = items.filter((a) => !a.acked);
		setText("alr_cnt_lbl", `${res.unacked || 0} cảnh báo chưa xem`);
		const renderCard = (a) => `
			<div class="alr-card">
				<div class="alr-thumb">${a.snapshot ? `<img src="${a.snapshot}" alt="snapshot">` : `<span class="mut">Không có ảnh</span>`}</div>
				<div class="alr-body">
					<div class="alr-top"><strong>${esc(viObsName(a.class_name))}${a.distance_m != null ? ` (${fmt(a.distance_m, 1)} m)` : ""}</strong><span class="tag ${a.level === "dng" ? "dng" : "wrn"}">${esc(a.ts)}</span></div>
					<div class="mut">${esc(a.message)}</div>
				</div>
			</div>`;
		if (el("alr_pending_list")) {
			el("alr_pending_list").innerHTML = unacked.length ? unacked.map(renderCard).join("") : `<div class="empty-state">Không có cảnh báo đang chờ xem.</div>`;
		}
		if (el("g_alr_cards")) {
			el("g_alr_cards").innerHTML = items.length ? items.map(renderCard).join("") : `<div class="empty-state">Chưa có cảnh báo nào được ghi nhận.</div>`;
		}
	} catch (_) {}
}

async function fetchTrips() {
	const box = el("trip_list");
	if (!box) return;
	try {
		const res = await apiFetch("/api/trips?limit=50");
		const trips = Array.isArray(res.trips) ? res.trips : [];
		if (!trips.length) { box.innerHTML = `<div class="empty-state">Chưa có lịch sử di chuyển.</div>`; return; }
		box.innerHTML = trips.map((tr, i) => `
			<button type="button" class="hist-item" data-trip-idx="${i}">
				<div class="hist-main">
					<div class="hist-title">${esc(tr.from_name || "Điểm đi")} → ${esc(tr.to_name || "Điểm đến")}</div>
					<div class="hist-sub">${esc(tr.started_at || "--")} - ${esc(tr.ended_at || "--")}</div>
				</div>
				<span class="tag inf">${tr.distance_m != null ? `${fmt(tr.distance_m, 0)} m` : "Xem tuyến"}</span>
			</button>`).join("");
		box.querySelectorAll("[data-trip-idx]").forEach((btn) => {
			btn.addEventListener("click", () => {
				const tr = trips[Number(btn.dataset.tripIdx)];
				if (MapRef.osm && Array.isArray(tr?.points) && tr.points.length >= 2) {
					if (St.tripLine) { MapRef.osm.removeLayer(St.tripLine); St.tripLine = null; }
					St.lockMap = false;
					setText("b_loc", "Khóa tâm: TẮT");
					St.tripLine = L.polyline(tr.points, { color: "#2563eb", weight: 4, opacity: 0.85 }).addTo(MapRef.osm);
					MapRef.osm.fitBounds(St.tripLine.getBounds(), { padding: [28, 28] });
					el("b_clear_trip")?.classList.remove("hid");
				}
			});
		});
	} catch (_) {
		box.innerHTML = `<div class="empty-state">Chưa có lịch sử di chuyển.</div>`;
	}
}

function openFallOnMap(ev) {
	if (!ev || ev.lat == null || ev.lng == null) {
		toast("Sự kiện này chưa có tọa độ GPS.", "wrn");
		return;
	}
	const lat = Number(ev.lat), lng = Number(ev.lng);
	if (!Number.isFinite(lat) || !Number.isFinite(lng)) {
		toast("Tọa độ sự kiện không hợp lệ.", "wrn");
		return;
	}
	const timeTxt = formatVnDateTime(ev.at);
	const key = `${lat.toFixed(4)},${lng.toFixed(4)}`;
	const placeTxt = ev.place_name || GeoCache.get(key) || `Tọa độ ${fmt(lat, 5)}, ${fmt(lng, 5)}`;

	// Disable follow-live-GPS before switching tab so updateGpsUI does not override focus
	St.lockMap = false;
	lastGpsKey = "";
	setText("b_loc", "Khóa tâm: TẮT");
	el("b_loc")?.classList.remove("pri");

	setTab("map");
	const focusPin = () => {
		if (!MapRef.osm) initMap();
		if (!MapRef.osm) return;
		el("map_err_ov")?.classList.add("hid");
		if (St.fallMarker) { MapRef.osm.removeLayer(St.fallMarker); St.fallMarker = null; }
		const gUrl = `https://www.google.com/maps?q=${lat},${lng}`;
		const popupHtml = `
			<div style="min-width:190px;line-height:1.45">
				<strong style="color:#dc2626">Vị trí té ngã</strong><br>
				<span id="fall_pop_place">${esc(placeTxt)}</span><br>
				<small style="color:#475569">${esc(timeTxt)}</small><br>
				<small style="font-family:monospace;color:#64748b">${fmt(lat, 6)}, ${fmt(lng, 6)}</small><br>
				<a href="${gUrl}" target="_blank" rel="noopener" style="display:inline-block;margin-top:4px;font-weight:600;color:#2563eb">Mở Google Maps</a>
			</div>`;
		St.fallMarker = L.circleMarker([lat, lng], {
			radius: 11,
			color: "#991b1b",
			fillColor: "#ef4444",
			fillOpacity: 0.9,
			weight: 3,
		})
			.addTo(MapRef.osm)
			.bindPopup(popupHtml)
			.openPopup();
		MapRef.osm.invalidateSize();
		MapRef.osm.setView([lat, lng], 18);
		if (!ev.place_name && !GeoCache.has(key)) {
			reverseGeocodeVn(lat, lng).then((resolved) => {
				if (!resolved) return;
				const pEl = el("fall_pop_place");
				if (pEl) pEl.textContent = resolved;
			});
		}
	};
	setTimeout(focusPin, 140);
}

async function fetchFallHistory() {
	const box = el("fall_hist_list");
	if (!box) return;
	try {
		const res = await apiFetch("/api/falls/history?limit=50");
		const events = Array.isArray(res.events) ? res.events : [];
		if (!events.length) {
			box.innerHTML = `<div class="empty-state">Chưa có sự kiện té ngã nào.</div>`;
			return;
		}
		box.innerHTML = events.map((ev, i) => {
			const hasCoord = ev.lat != null && ev.lng != null && Number.isFinite(Number(ev.lat)) && Number.isFinite(Number(ev.lng));
			const lat = hasCoord ? Number(ev.lat) : null;
			const lng = hasCoord ? Number(ev.lng) : null;
			const geoKey = hasCoord ? `${lat.toFixed(4)},${lng.toFixed(4)}` : "";
			const place = ev.place_name || (hasCoord ? (GeoCache.get(geoKey) || "Đang tìm địa chỉ...") : "Chưa có tín hiệu GPS");
			const vnTime = formatVnDateTime(ev.at);
			const ago = formatRelativeVn(ev.at);
			const coordLine = hasCoord ? `Tọa độ: ${fmt(lat, 5)}, ${fmt(lng, 5)}` : "Không có tọa độ để định vị";
			const gUrl = hasCoord ? `https://www.google.com/maps?q=${lat},${lng}` : "";
			return `
				<div class="fall-hist-card">
					<button type="button" class="fall-hist-main" data-fall-idx="${i}">
						<div class="fall-hist-time">
							<span>${esc(vnTime)}</span>
							${ago ? `<span class="fall-hist-ago">${esc(ago)}</span>` : ""}
						</div>
						<div class="fall-hist-place" id="fall_place_${i}">${esc(place)}</div>
						<div class="fall-hist-coord">${esc(coordLine)}</div>
					</button>
					<div class="fall-hist-actions">
						<span class="tag ${ev.acked ? "ok" : "dng"}">${ev.acked ? "Đã xem" : "Chưa xem"}</span>
						${hasCoord ? `<button type="button" class="btn xs pri" data-fall-map="${i}">Xem bản đồ</button>` : ""}
						${hasCoord ? `<a class="btn xs" href="${gUrl}" target="_blank" rel="noopener">Google Maps</a>` : ""}
					</div>
				</div>`;
		}).join("");

		box.querySelectorAll("[data-fall-idx], [data-fall-map]").forEach((btn) => {
			btn.addEventListener("click", () => {
				const idx = Number(btn.dataset.fallIdx ?? btn.dataset.fallMap);
				openFallOnMap(events[idx]);
			});
		});

		// Resolve human-readable Vietnamese addresses asynchronously (cached, max 5 unique coordinates per refresh)
		const queued = new Set();
		events.forEach((ev, i) => {
			if (ev.place_name || ev.lat == null || ev.lng == null) return;
			const lat = Number(ev.lat), lng = Number(ev.lng);
			if (!Number.isFinite(lat) || !Number.isFinite(lng)) return;
			const key = `${lat.toFixed(4)},${lng.toFixed(4)}`;
			if (GeoCache.has(key) || queued.has(key) || queued.size >= 5) return;
			queued.add(key);
			reverseGeocodeVn(lat, lng).then((resolved) => {
				if (!resolved) {
					events.forEach((item, j) => {
						if (item.lat != null && item.lng != null && `${Number(item.lat).toFixed(4)},${Number(item.lng).toFixed(4)}` === key) {
							setText(`fall_place_${j}`, "Chưa xác định được địa chỉ");
						}
					});
					return;
				}
				events.forEach((item, j) => {
					if (item.lat != null && item.lng != null && `${Number(item.lat).toFixed(4)},${Number(item.lng).toFixed(4)}` === key) {
						item.place_name = resolved;
						setText(`fall_place_${j}`, resolved);
					}
				});
			});
		});
	} catch (_) {
		box.innerHTML = `<div class="empty-state">Chưa có sự kiện té ngã nào.</div>`;
	}
}

/* ===== FINE-TUNING ===== */
async function loadTrainingModels() {
	if (!isAdmin()) return;
	const select = el("train_model"), badge = el("train_backend_badge");
	if (!select) return;
	try {
		const res = await apiFetch("/api/training/models");
		const isKaggle = res.backend === "kaggle";
		St.trainingBackend = res.backend || "local";
		if (badge) {
			badge.textContent = isKaggle ? "Remote Kaggle GPU" : "Local PyTorch";
			badge.className = "tag " + (res.training_available ? (isKaggle ? "ok" : "inf") : "wrn");
		}
		setText("train_model_label", isKaggle ? "Checkpoint gốc trên Kaggle (.pt)" : "Checkpoint PyTorch (.pt)");
		const firstAvailable = res.models.find((m) => m.available);
		select.innerHTML = res.models.length
			? res.models.map((m) => `<option value="${esc(m.id)}" ${m.available ? "" : "disabled"} ${m.id === firstAvailable?.id ? "selected" : ""}>${esc(m.name)}${m.available ? "" : " (runtime chưa sẵn sàng)"}</option>`).join("")
			: `<option value="">Không tìm thấy checkpoint PyTorch (.pt)</option>`;
		setText("train_runtime_note", res.training_available
			? (isKaggle ? "Kaggle API sẵn sàng." : "PyTorch/Ultralytics sẵn sàng.")
			: (isKaggle ? "Chưa cấu hình Kaggle API." : "Máy chủ chưa có PyTorch/Ultralytics."));
		St.trainingCanTrain = res.training_available && res.models.some((m) => m.available);
		if (el("b_start_training")) el("b_start_training").disabled = !St.trainingCanTrain || St.trainingActive;
	} catch (err) {
		select.innerHTML = `<option value="">Lỗi tải model: ${esc(err.message)}</option>`;
		St.trainingCanTrain = false;
		if (el("b_start_training")) el("b_start_training").disabled = true;
	}
}

const trainingReview = { id: null, index: 0, count: 0 };

function showTrainingPreview() {
	const { id, index, count } = trainingReview;
	if (!id || !count) return;
	if (el("train_review_image")) el("train_review_image").src = apiUrl(`/api/training/jobs/${encodeURIComponent(id)}/preview/${index}`);
	setText("train_review_index", `${index + 1} / ${count}`);
	if (el("train_review_prev")) el("train_review_prev").disabled = index === 0;
	if (el("train_review_next")) el("train_review_next").disabled = index === count - 1;
}

async function submitTrainingReview(approved) {
	if (!trainingReview.id) return;
	try {
		await apiFetch(`/api/training/jobs/${encodeURIComponent(trainingReview.id)}/review`, { method: "POST", body: JSON.stringify({ approved }) });
		if (el("train_review_panel")) el("train_review_panel").hidden = true;
		trainingReview.id = null;
		await pollTrainingJob();
	} catch (err) { toast(err.message, "err"); }
}

function renderTrainingJob(job) {
	if (!job) return;
	St.trainingJobId = job.id;
	const labels = {
		queued: "Đang chờ", uploading_kaggle: "Đang đẩy dữ liệu", kaggle_cpu_autolabel: "Đang gán nhãn",
		extracting: "Tự gán nhãn ảnh", awaiting_review: "Chờ kiểm tra nhãn", uploading_kaggle_gpu: "Đang gửi GPU",
		kaggle_gpu_queued: "Chờ GPU", training: "Đang huấn luyện", downloading_artifact: "Đang tải model",
		completed: "Hoàn tất", cancelled: "Đã hủy", failed: "Thất bại",
	};
	setText("train_state", labels[job.status] || job.status);
	if (el("train_state")) el("train_state").className = "tag " + (job.status === "completed" ? "ok" : (job.status === "failed" ? "dng" : (job.status === "cancelled" ? "wrn" : "inf")));
	St.trainingActive = ACTIVE_TRAINING_STATUSES.includes(job.status);
	if (el("train_review_panel")) el("train_review_panel").hidden = job.status !== "awaiting_review";
	if (job.status === "awaiting_review" && trainingReview.id !== job.id) {
		Object.assign(trainingReview, { id: job.id, index: 0, count: job.image_count });
		setText("train_review_classes", (job.class_names || []).map((name, i) => `${i}: ${name}`).join(" · "));
		showTrainingPreview();
	} else if (job.status !== "awaiting_review") {
		trainingReview.id = null;
		el("train_review_image")?.removeAttribute("src");
	}
	if (el("b_start_training")) el("b_start_training").disabled = !St.trainingCanTrain || St.trainingActive;
	setText("train_job_message", job.error ? `${job.message} ${job.error}` : job.message);
	if (el("train_progress_bar")) el("train_progress_bar").style.width = `${Math.max(0, Math.min(100, job.progress || 0))}%`;
	const metrics = Object.entries(job.metrics || {}).map(([k, v]) => `${k}: ${fmt(v, 4)}`);
	const stats = [`Tiến độ: ${job.progress || 0}%`, `Epoch: ${job.epoch || 0}/${job.epochs}`, `Model gốc: ${job.model_name}`, ...metrics];
	if (job.trained_model_id) stats.push(`Model mới: ${job.trained_model_id}`);
	if (el("train_job_stats")) el("train_job_stats").innerHTML = stats.map((it) => `<span class="train-stat">${esc(it)}</span>`).join("");
	setText("train_activation", job.activation === "activated" ? "Model mới đã được nạp vào pipeline." : (job.activation === "failed" ? `Lỗi nạp model mới: ${job.activation_error}` : ""));
	setText("train_job_logs", (job.logs || []).join("\n") || "Chưa có log.");
	if (job.status === "completed") loadModelsAndTrackers();
}

async function pollTrainingJob() {
	if (!isAdmin()) return;
	try {
		const job = St.trainingJobId
			? await apiFetch(`/api/training/jobs/${encodeURIComponent(St.trainingJobId)}`).then((i) => i.job)
			: (await apiFetch("/api/training/jobs")).jobs?.[0];
		if (!job) return;
		renderTrainingJob(job);
		if (ACTIVE_TRAINING_STATUSES.includes(job.status)) {
			if (!St.trainingPollTimer) St.trainingPollTimer = setInterval(pollTrainingJob, 2000);
		} else if (St.trainingPollTimer) {
			clearInterval(St.trainingPollTimer);
			St.trainingPollTimer = null;
		}
	} catch (_) {}
}

async function startTraining() {
	const files = Array.from(el("train_images")?.files || []);
	if (!files.length) return toast("Hãy chọn ít nhất một ảnh.", "wrn");
	const names = (el("train_new_classes")?.value || "").split(/\r?\n/).map((n) => n.trim()).filter(Boolean);
	const prompts = (el("train_text_prompts")?.value || "").split(/\r?\n/).map((n) => n.trim()).filter(Boolean);
	if (prompts.length && prompts.length !== names.length) return toast("Số mô tả phải bằng số class mới.", "wrn");
	const button = el("b_start_training");
	if (button) { button.disabled = true; button.textContent = "Đang tải ảnh..."; }
	const form = new FormData();
	files.forEach((f) => form.append("images", f, f.name));
	form.append("model_id", el("train_model")?.value || "");
	form.append("epochs", el("train_epochs")?.value || "50");
	form.append("imgsz", el("train_imgsz")?.value || "320");
	form.append("new_classes", JSON.stringify(names));
	form.append("text_prompts", JSON.stringify(prompts));
	try {
		const res = await fetch(apiUrl("/api/training/jobs"), { method: "POST", body: form, credentials: "include" });
		const data = await res.json();
		if (!res.ok || data.ok === false) throw new Error(data.error || data.detail || `HTTP ${res.status}`);
		St.trainingJobId = data.job.id;
		renderTrainingJob(data.job);
		toast(`Đã nhận ${files.length} ảnh. Fine-tuning chạy nền.`, "ok");
		if (St.trainingPollTimer) clearInterval(St.trainingPollTimer);
		St.trainingPollTimer = setInterval(pollTrainingJob, 2000);
	} catch (err) {
		setText("train_job_message", `Không thể bắt đầu fine-tuning: ${err.message}`);
		toast(err.message, "err");
	} finally {
		if (button) { button.disabled = !St.trainingCanTrain || St.trainingActive; button.textContent = "Bắt đầu fine-tuning"; }
	}
}

/* ===== WEBSOCKET ===== */
function connectWS() {
	if (!St.user || St.wsClosing) return;
	const wsHost = API_BASE ? new URL(API_BASE).host : location.host;
	const proto = (API_BASE ? new URL(API_BASE).protocol : location.protocol) === "https:" ? "wss" : "ws";
	try {
		const ws = new WebSocket(`${proto}://${wsHost}/ws/telemetry`);
		St.ws = ws;
		ws.onopen = () => {
			if (St.pollTimer) { clearInterval(St.pollTimer); St.pollTimer = null; }
		};
		ws.onmessage = (ev) => {
			try { updateUI(JSON.parse(ev.data)); } catch (_) {}
		};
		ws.onclose = (ev) => {
			if (St.wsClosing) return;
			if (ev && ev.code === 4401) { showAuthGate("Phiên đăng nhập đã hết hạn."); return; }
			setText("b_con", "Mất kết nối");
			if (el("b_con")) el("b_con").className = "pil emg";
			setText("sb_api", "OFFLINE");
			if (el("sb_api")) el("sb_api").style.color = "#ef4444";
			if (!St.pollTimer) {
				St.pollTimer = setInterval(async () => {
					if (!St.user) return;
					try { updateUI((await apiFetch("/api/status")).data); } catch (_) {}
				}, 1500);
			}
			St.reconnectTimer = setTimeout(connectWS, 2500);
		};
	} catch (_) {
		St.reconnectTimer = setTimeout(connectWS, 3000);
	}
}

async function reconnectHardware() {
	toast("Đang thử kết nối lại phần cứng...", "wrn");
	try {
		await apiFetch("/api/hardware/reconnect", { method: "POST" });
		updateUI((await apiFetch("/api/status")).data);
		toast("Đã kiểm tra lại toàn bộ phần cứng.", "ok");
	} catch (err) { toast("Lỗi kết nối lại: " + err.message, "err"); }
}

async function toggleVlm() {
	try {
		const res = await apiFetch("/api/vlm/describe", { method: "POST", body: JSON.stringify({ action: "toggle" }) });
		if (res.action === "stopped") {
			try { window.speechSynthesis?.cancel(); } catch (_) {}
			toast("Đã dừng mô tả.", "wrn");
		} else if (res.action === "started") {
			toast("Đang quan sát xung quanh...", "ok");
		} else if (res.message) {
			toast(res.message, res.ok ? "ok" : "err");
		}
	} catch (err) { toast("Lỗi mô tả: " + err.message, "err"); }
}

function downloadSnapshot() {
	const a = document.createElement("a");
	a.href = apiUrl(`/api/snapshot?t=${Date.now()}`);
	a.download = `blindnav_${Date.now()}.jpg`;
	a.click();
}

async function sendCaregiverMsg(rawText) {
	const txt = String(rawText || "").trim();
	if (!txt) return;
	try {
		await apiFetch("/api/caregiver/message", {
			method: "POST",
			body: JSON.stringify({ text: txt, mode: "text" }),
		});
		setText("u_msg_last", `Vừa gửi: "${txt}"`);
		setText("a_msg_last", `Vừa gửi: "${txt}"`);
		toast("Đã gửi lời nhắc tới hộp đeo.", "ok");
	} catch (err) { toast(err.message, "err"); }
}

function encodePcm16Wav(chunks, srcRate, dstRate) {
	let totalLen = 0;
	for (const c of chunks) totalLen += c.length;
	const merged = new Float32Array(totalLen);
	let offset = 0;
	for (const c of chunks) { merged.set(c, offset); offset += c.length; }
	const ratio = srcRate / dstRate;
	const outLen = Math.max(1, Math.floor(merged.length / ratio));
	const buf = new ArrayBuffer(44 + outLen * 2);
	const view = new DataView(buf);
	const wStr = (pos, s) => { for (let i = 0; i < s.length; ++i) view.setUint8(pos + i, s.charCodeAt(i)); };
	wStr(0, "RIFF");
	view.setUint32(4, 36 + outLen * 2, true);
	wStr(8, "WAVE");
	wStr(12, "fmt ");
	view.setUint32(16, 16, true);
	view.setUint16(20, 1, true);
	view.setUint16(22, 1, true);
	view.setUint32(24, dstRate, true);
	view.setUint32(28, dstRate * 2, true);
	view.setUint16(32, 2, true);
	view.setUint16(34, 16, true);
	wStr(36, "data");
	view.setUint32(40, outLen * 2, true);
	for (let i = 0; i < outLen; ++i) {
		const start = Math.floor(i * ratio);
		const end = Math.min(merged.length, Math.floor((i + 1) * ratio));
		let sum = 0;
		let cnt = 0;
		for (let j = start; j < end; ++j) { sum += merged[j]; ++cnt; }
		const sample = Math.max(-1, Math.min(1, cnt ? sum / cnt : merged[start] || 0));
		view.setInt16(44 + i * 2, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
	}
	return new Blob([buf], { type: "audio/wav" });
}

function bindPttButton(btnId, statusId) {
	const btn = el(btnId);
	if (!btn) return;
	let active = false;
	let stream = null;
	let ctx = null;
	let src = null;
	let proc = null;
	let chunks = [];
	let startedAt = 0;
	let tickTimer = null;
	let maxTimer = null;

	const setStatus = (txt) => {
		setText(statusId, txt);
	};

	const cleanup = () => {
		if (tickTimer) { clearInterval(tickTimer); tickTimer = null; }
		if (maxTimer) { clearTimeout(maxTimer); maxTimer = null; }
		try { proc?.disconnect(); } catch (_) {}
		try { src?.disconnect(); } catch (_) {}
		try { ctx?.close(); } catch (_) {}
		try { stream?.getTracks().forEach((t) => t.stop()); } catch (_) {}
		proc = null; src = null; ctx = null; stream = null;
		btn.classList.remove("rec");
		btn.textContent = "Giữ để nói";
	};

	const stopAndSend = async () => {
		if (!active) return;
		active = false;
		const rate = ctx?.sampleRate || 48000;
		const captured = chunks;
		chunks = [];
		const dur = (Date.now() - startedAt) / 1000;
		cleanup();
		if (dur < 0.25 || !captured.length) {
			setStatus("Nhấn giữ lâu hơn một chút để thu âm.");
			return;
		}
		btn.disabled = true;
		setStatus("Đang gửi âm thanh...");
		try {
			const wav = encodePcm16Wav(captured, rate, 16000);
			const fd = new FormData();
			fd.append("audio", wav, "ptt.wav");
			const res = await fetch(apiUrl("/api/caregiver/voice"), {
				method: "POST",
				body: fd,
				credentials: "include",
			});
			const data = await res.json().catch(() => ({}));
			if (!res.ok || data.ok === false) throw new Error(data.error || data.detail || `HTTP ${res.status}`);
			const msg = data.message?.text || `Tin nhắn thoại (${dur.toFixed(1)}s)`;
			setText("u_msg_last", `Vừa gửi: ${msg}`);
			setText("a_msg_last", `Vừa gửi: ${msg}`);
			setStatus("Đã phát qua loa hộp đeo.");
			toast("Đã phát giọng nói qua loa trên hộp.", "ok");
		} catch (err) {
			setStatus(err.message || "Không gửi được âm thanh.");
			toast(err.message || "Không gửi được âm thanh.", "err");
		} finally {
			btn.disabled = false;
		}
	};

	const startRec = async (e) => {
		e.preventDefault();
		if (active || btn.disabled) return;
		if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
			const msg = "Trình duyệt cần HTTPS hoặc localhost để truy cập micro.";
			setStatus(msg);
			toast(msg, "err");
			return;
		}
		active = true;
		try { btn.setPointerCapture?.(e.pointerId); } catch (_) {}
		try {
			stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
			if (!active) { cleanup(); return; }
			const AC = window.AudioContext || window.webkitAudioContext;
			ctx = new AC();
			if (ctx.state === "suspended") await ctx.resume();
			src = ctx.createMediaStreamSource(stream);
			proc = ctx.createScriptProcessor(4096, 1, 1);
			chunks = [];
			proc.onaudioprocess = (ev) => {
				if (!active) return;
				chunks.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
			};
			src.connect(proc);
			proc.connect(ctx.destination);
			startedAt = Date.now();
			btn.classList.add("rec");
			btn.textContent = "Thả để gửi";
			setStatus("Đang thu... 0.0s");
			tickTimer = setInterval(() => {
				setStatus(`Đang thu... ${((Date.now() - startedAt) / 1000).toFixed(1)}s`);
			}, 150);
			maxTimer = setTimeout(() => stopAndSend(), 30000);
		} catch (err) {
			active = false;
			cleanup();
			const msg = err?.name === "NotAllowedError" ? "Bạn chưa cấp quyền micro cho trình duyệt." : (err?.message || "Không mở được micro.");
			setStatus(msg);
			toast(msg, "err");
		}
	};

	btn.addEventListener("pointerdown", startRec);
	btn.addEventListener("pointerup", stopAndSend);
	btn.addEventListener("pointercancel", stopAndSend);
	btn.addEventListener("contextmenu", (e) => e.preventDefault());
}

function updateVoiceButtons() {
	const label = St.browserVoice ? "Tắt loa trình duyệt" : "Bật loa trình duyệt";
	const cls = St.browserVoice ? "btn sm dng" : "btn sm ok";
	["b_voice_tog", "b_voice_tog_a", "b_u_voice_tog"].forEach((id) => {
		const b = el(id);
		if (b) { b.textContent = label; b.className = cls; }
	});
	const stTxt = St.browserVoice ? "Loa web: BẬT" : "Sẵn sàng";
	setText("p_st", stTxt);
	setText("p_st_audio", stTxt);
}

function toggleBrowserVoice() {
	St.browserVoice = !St.browserVoice;
	if (St.browserVoice) {
		ensureAudioCtx();
		if ("speechSynthesis" in window) window.speechSynthesis.getVoices();
		speakBrowser("Đã bật âm thanh trên trình duyệt", "normal");
		toast("Đã bật âm thanh trên trình duyệt.", "ok");
	} else {
		try { window.speechSynthesis?.cancel(); } catch (_) {}
		toast("Đã tắt âm thanh trên trình duyệt.", "wrn");
	}
	updateVoiceButtons();
}

async function init() {
	resizeBg();
	window.addEventListener("resize", resizeBg);
	window.addEventListener("pointermove", (e) => { if (isEmptyBgTarget(e.target)) spawnAgDot(e.clientX, e.clientY); }, { passive: true });
	window.addEventListener("touchmove", (e) => { const t = e.touches?.[0]; if (t && isEmptyBgTarget(e.target)) spawnAgDot(t.clientX, t.clientY); }, { passive: true });
	syncThemeUI();

	// Auth events
	el("af_login")?.addEventListener("submit", async (e) => {
		e.preventDefault();
		const btn = el("b_login");
		if (btn) { btn.disabled = true; btn.textContent = "Đang đăng nhập..."; }
		el("auth_err")?.classList.add("hid");
		try {
			const res = await apiFetch("/api/auth/login", {
				method: "POST",
				body: JSON.stringify({
					username: el("lg_usr")?.value.trim() || "",
					password: el("lg_pwd")?.value || "",
				}),
			});
			enterApp(res.user);
		} catch (err) {
			const errEl = el("auth_err");
			if (errEl) { errEl.textContent = err.message; errEl.classList.remove("hid"); }
		} finally {
			if (btn) { btn.disabled = false; btn.textContent = "Đăng nhập"; }
		}
	});
	document.querySelectorAll("[data-quick-role]").forEach((b) => b.addEventListener("click", async () => {
		const role = b.dataset.quickRole;
		b.disabled = true;
		el("auth_err")?.classList.add("hid");
		try {
			const res = await apiFetch("/api/auth/quick-login", {
				method: "POST",
				body: JSON.stringify({ role }),
			});
			enterApp(res.user);
		} catch (err) {
			const errEl = el("auth_err");
			if (errEl) { errEl.textContent = err.message; errEl.classList.remove("hid"); }
		} finally {
			b.disabled = false;
		}
	}));
	el("b_logout")?.addEventListener("click", async () => {
		try { await apiFetch("/api/auth/logout", { method: "POST" }); } catch (_) {}
		showAuthGate();
	});

	// Video image graceful fallback
	const vImg = el("v_img");
	vImg?.addEventListener("error", () => {
		if (!St.user) return;
		el("v_ph")?.classList.remove("hid");
		setTimeout(() => { if (St.user) vImg.src = apiUrl(`/api/video_feed?t=${Date.now()}`); }, 2500);
	});
	vImg?.addEventListener("load", () => el("v_ph")?.classList.add("hid"));

	// Tree dropdown & tabs
	document.querySelectorAll("[data-nav-toggle]").forEach((btn) => {
		btn.addEventListener("click", () => toggleNavGroup(btn.dataset.navToggle));
	});
	document.querySelectorAll("[data-tab]").forEach((b) => b.addEventListener("click", () => setTab(b.dataset.tab)));
	el("b_menu")?.addEventListener("click", () => el("sidebar")?.classList.toggle("open"));
	el("b_thm")?.addEventListener("click", toggleTheme);
	el("b_auth_thm")?.addEventListener("click", toggleTheme);
	el("b_u_thm")?.addEventListener("click", toggleTheme);
	el("b_hdr_sos")?.addEventListener("click", () => {
		const fall = St.lastTel?.fall || {};
		if (fall.sos_active || fall.is_countdown) {
			St.dismissedSosKey = "";
			updateSosModal(fall, Boolean(St.lastTel?.emergency));
			return;
		}
		setTab(isAdmin() ? "cfg_ai_fall" : "alr");
	});

	// User controls
	el("b_vlm_toggle_u")?.addEventListener("click", toggleVlm);
	el("b_snp_u")?.addEventListener("click", downloadSnapshot);
	el("b_u_go_map")?.addEventListener("click", () => setTab("map"));
	el("b_u_go_alr")?.addEventListener("click", () => setTab("alr"));
	el("b_u_msg_send")?.addEventListener("click", () => {
		const inp = el("u_msg_in");
		if (inp) { sendCaregiverMsg(inp.value); inp.value = ""; }
	});
	el("b_a_msg_send")?.addEventListener("click", () => {
		const inp = el("a_msg_in");
		if (inp) { sendCaregiverMsg(inp.value); inp.value = ""; }
	});
	bindPttButton("b_u_ptt", "u_ptt_status");
	bindPttButton("b_a_ptt", "a_ptt_status");
	document.querySelectorAll("[data-care-msg]").forEach((b) => b.addEventListener("click", () => sendCaregiverMsg(b.dataset.careMsg)));
	el("u_speaker_volume")?.addEventListener("input", (e) => setSpeakerVolume(e.target.value));
	el("u_speaker_volume")?.addEventListener("change", (e) => saveSpeakerVolume(e.target.value));
	el("u_emergency_distance_m")?.addEventListener("input", (e) => setEmergencyDistance(e.target.value));
	el("u_emergency_distance_m")?.addEventListener("change", (e) => saveEmergencyDistance(e.target.value));
	el("u_tts_enabled")?.addEventListener("change", async (e) => {
		try {
			await apiFetch("/api/settings", { method: "PUT", body: JSON.stringify({ tts_enabled: Boolean(e.target.checked) }) });
			toast(e.target.checked ? "Đã bật hướng dẫn giọng nói." : "Đã tắt hướng dẫn giọng nói.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_u_voice_tog")?.addEventListener("click", toggleBrowserVoice);
	el("b_u_voice_test")?.addEventListener("click", () => {
		if (!St.browserVoice) { St.browserVoice = true; ensureAudioCtx(); updateVoiceButtons(); }
		speakBrowser("Hệ thống đang hoạt động bình thường.", "normal");
	});

	// Map controls
	el("sel_map_layer")?.addEventListener("change", (e) => setMapLayer(e.target.value));
	el("b_loc")?.addEventListener("click", () => {
		St.lockMap = !St.lockMap;
		setText("b_loc", `Khóa tâm: ${St.lockMap ? "BẬT" : "TẮT"}`);
		el("b_loc")?.classList.toggle("pri", St.lockMap);
	});
	el("b_refresh_trips")?.addEventListener("click", fetchTrips);
	el("b_clear_trip")?.addEventListener("click", () => {
		if (St.tripLine && MapRef.osm) { MapRef.osm.removeLayer(St.tripLine); St.tripLine = null; }
		el("b_clear_trip")?.classList.add("hid");
	});
	el("b_refresh_falls")?.addEventListener("click", fetchFallHistory);
	el("b_ack_all")?.addEventListener("click", async () => {
		try { await apiFetch("/api/alerts/ack", { method: "POST" }); fetchAlerts(); toast("Đã đánh dấu tất cả cảnh báo là đã xem.", "ok"); }
		catch (err) { toast(err.message, "err"); }
	});
	el("b_emg_ack")?.addEventListener("click", () => el("b_emg")?.classList.add("hid"));

	// SOS popup buttons
	const dismissSosModal = () => {
		const fall = St.lastTel?.fall || {};
		const ev = fall.sos_event || {};
		St.dismissedSosKey = ev.timestamp || "active";
		el("sos-modal")?.classList.add("hid");
	};
	el("b_sos_close")?.addEventListener("click", dismissSosModal);
	el("b_sos_dismiss")?.addEventListener("click", dismissSosModal);
	el("sos-modal")?.addEventListener("click", (e) => {
		if (e.target === el("sos-modal")) dismissSosModal();
	});
	el("b_sos_ack")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/sos/ack", { method: "POST", body: JSON.stringify({}) });
			toast("Đã xác nhận nhận tín hiệu.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_sos_cancel")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/sos/cancel", { method: "POST" });
			St.dismissedSosKey = "";
			el("sos-modal")?.classList.add("hid");
			toast("Đã hủy cảnh báo.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});

	// Admin AI controls
	el("b_vlm_toggle")?.addEventListener("click", toggleVlm);
	el("b_vlm_test_cfg")?.addEventListener("click", toggleVlm);
	el("b_snp")?.addEventListener("click", downloadSnapshot);
	el("v_wrp")?.addEventListener("click", () => {
		const box = el("v_wrp");
		if (document.fullscreenElement) document.exitFullscreen();
		else box?.requestFullscreen?.();
	});
	el("sel_cam_mode")?.addEventListener("change", async (e) => {
		try {
			const res = await apiFetch("/api/hardware/camera/source", { method: "POST", body: JSON.stringify({ mode: e.target.value }) });
			toast(res.camera.message, res.camera.status === "error" ? "err" : (res.camera.simulated ? "wrn" : "ok"));
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_apply_ai")?.addEventListener("click", applyModelAndTracker);
	el("b_reload_models")?.addEventListener("click", () => loadModelsAndTrackers(true));
	el("r_conf")?.addEventListener("input", () => setText("v_conf", fmt(el("r_conf")?.value, 2)));
	el("r_nms")?.addEventListener("input", () => setText("v_nms", fmt(el("r_nms")?.value, 2)));
	el("b_save_thr")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/settings", {
				method: "PUT",
				body: JSON.stringify({
					conf_threshold: parseFloat(el("r_conf")?.value || "0.5"),
					nms_threshold: parseFloat(el("r_nms")?.value || "0.45"),
				}),
			});
			toast("Đã lưu ngưỡng Confidence / NMS.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("cfg_vlm_provider")?.addEventListener("change", (e) => {
		const prov = e.target.value;
		const urlEl = el("cfg_vlm_url"), mdlEl = el("cfg_vlm_model");
		if (prov === "openrouter") {
			if (urlEl && (!urlEl.value.trim() || /11434|nguyendanh/.test(urlEl.value))) urlEl.value = "https://openrouter.ai/api/v1/chat/completions";
			if (mdlEl && (!mdlEl.value.trim() || mdlEl.value.trim() === "qwen2.5vl:3b")) mdlEl.value = "google/gemma-4-26b-a4b-it:free";
		} else {
			if (urlEl && (!urlEl.value.trim() || urlEl.value.includes("openrouter.ai"))) urlEl.value = "http://127.0.0.1:11434";
			if (mdlEl && (!mdlEl.value.trim() || mdlEl.value.includes("gemma-4") || mdlEl.value.includes(":free"))) mdlEl.value = "qwen2.5vl:3b";
		}
	});
	el("b_save_vlm")?.addEventListener("click", saveVlmSettings);

	// Admin fine-tuning
	el("train_review_prev")?.addEventListener("click", () => { if (trainingReview.index > 0) { trainingReview.index--; showTrainingPreview(); } });
	el("train_review_next")?.addEventListener("click", () => { if (trainingReview.index + 1 < trainingReview.count) { trainingReview.index++; showTrainingPreview(); } });
	el("train_review_approve")?.addEventListener("click", () => submitTrainingReview(true));
	el("train_review_cancel")?.addEventListener("click", () => submitTrainingReview(false));
	el("train_images")?.addEventListener("change", (e) => {
		const files = Array.from(e.target.files || []);
		if (!files.length) return setText("train_image_summary", "Tối đa 200 ảnh JPG, PNG, BMP hoặc WebP.");
		const preview = files.slice(0, 4).map((f) => f.name).join(", ");
		setText("train_image_summary", `Đã chọn ${files.length} ảnh: ${preview}${files.length > 4 ? ` và ${files.length - 4} ảnh khác` : ""}`);
	});
	el("b_start_training")?.addEventListener("click", startTraining);

	// Admin hardware controls
	el("speaker_volume")?.addEventListener("input", (e) => setSpeakerVolume(e.target.value));
	el("speaker_volume")?.addEventListener("change", (e) => saveSpeakerVolume(e.target.value));
	el("b_sb_rec")?.addEventListener("click", reconnectHardware);
	el("b_retry_hw")?.addEventListener("click", reconnectHardware);
	el("b_hw_reconnect")?.addEventListener("click", reconnectHardware);
	el("b_open_hw")?.addEventListener("click", () => setTab("cfg_hw_conn"));
	el("b_sav_hw_conn")?.addEventListener("click", saveHwConnSettings);
	el("b_sav_hw_audio")?.addEventListener("click", saveAudioSettings);
	el("b_sav_fall_cfg")?.addEventListener("click", saveFallSettings);
	el("b_rst_cfg")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/settings/reset", { method: "POST" });
			await loadSettings();
			toast("Đã khôi phục cài đặt mặc định.", "wrn");
		} catch (err) { toast(err.message, "err"); }
	});
	document.querySelectorAll("[data-dmode]").forEach((b) => b.addEventListener("click", async () => {
		try {
			const res = await apiFetch("/api/distance/mode", { method: "POST", body: JSON.stringify({ mode: b.dataset.dmode }) });
			document.querySelectorAll("[data-dmode]").forEach((x) => x.classList.toggle("act", x === b));
			toast(res.label || "Đã đổi chế độ đo khoảng cách.", "ok");
		} catch (err) { toast(err.message, "err"); }
	}));

	// Admin test & simulation controls
	document.querySelectorAll("[data-scn]").forEach((b) => b.addEventListener("click", async () => {
		const scn = b.dataset.scn;
		try {
			await apiFetch("/api/hardware/simulate", { method: "POST", body: JSON.stringify({ scenario: scn }) });
			toast(scn === "real" ? "Đã thoát mô phỏng, quay về phần cứng thật." : `Đã bật kịch bản: ${scn}`, scn === "real" ? "ok" : "wrn");
		} catch (err) { toast(err.message, "err"); }
	}));
	el("b_sim_video")?.addEventListener("click", async () => {
		const isVideo = St.lastTel?.hardware?.camera?.mode === "video";
		const targetMode = isVideo ? "camera" : "video";
		try {
			const res = await apiFetch("/api/hardware/camera/source", { method: "POST", body: JSON.stringify({ mode: targetMode }) });
			toast(res.camera.message, res.camera.status === "error" ? "err" : (targetMode === "video" ? "wrn" : "ok"));
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_sim_fall")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/sos/simulate", { method: "POST", body: JSON.stringify({ action: "fall" }) });
			St.dismissedSosKey = "";
			toast("Đã kích hoạt mô phỏng té ngã và gửi cảnh báo ngay.", "wrn");
		} catch (err) { toast(err.message, "err"); }
	});

	const testSpeak = () => {
		if (!St.browserVoice) { St.browserVoice = true; ensureAudioCtx(); updateVoiceButtons(); }
		speakBrowser("Hệ thống đang hoạt động bình thường. Có cột bên phải", "normal");
	};
	el("b_voice_tog")?.addEventListener("click", toggleBrowserVoice);
	el("b_voice_tog_a")?.addEventListener("click", toggleBrowserVoice);
	el("b_voice_test")?.addEventListener("click", testSpeak);
	el("b_voice_test_a")?.addEventListener("click", testSpeak);
	const sendTts = async (txt) => {
		if (!txt.trim()) return;
		try {
			const res = await apiFetch("/api/tts", { method: "POST", body: JSON.stringify({ text: txt }) });
			if (!res.hardware_played) speakBrowser(txt, "normal");
			toast(res.hardware_played ? `Đã phát loa Pi: "${txt}"` : `Đã phát trên trình duyệt: "${txt}"`, "ok");
		} catch (err) { toast(err.message, "err"); }
	};
	el("b_tts")?.addEventListener("click", () => { const inp = el("i_tts"); if (inp) { sendTts(inp.value); inp.value = ""; } });
	document.querySelectorAll(".chp[data-tts]").forEach((c) => c.addEventListener("click", () => sendTts(c.dataset.tts)));

	// Admin logs
	el("f_log_q")?.addEventListener("input", fetchLogs);
	el("f_log_src")?.addEventListener("change", fetchLogs);
	el("f_log_lv")?.addEventListener("change", fetchLogs);
	el("b_log_pause")?.addEventListener("click", () => {
		St.logPaused = !St.logPaused;
		setText("b_log_pause", St.logPaused ? "Tiếp tục cuộn" : "Tạm dừng cuộn");
	});
	el("b_clr_log")?.addEventListener("click", async () => { await apiFetch("/api/logs", { method: "DELETE" }); fetchLogs(); });
	el("b_exp_log")?.addEventListener("click", () => {
		const txt = St.logs.map((l) => `[${l.ts}] [${l.src}] [${l.lv}] ${l.msg}`).join("\n");
		const a = document.createElement("a");
		a.href = URL.createObjectURL(new Blob([txt], { type: "text/plain" }));
		a.download = "blindnav_edge.log";
		a.click();
	});

	// Admin IMU height threshold & axis calibration
	const rngFallThr = el("rng_imu_fall_thr"), inpFallThr = el("inp_imu_fall_thr");
	const syncFallThr = (val) => {
		const v = Math.max(0.15, Math.min(1.50, Number(val) || 0.50));
		if (rngFallThr) rngFallThr.value = v.toFixed(2);
		if (inpFallThr) inpFallThr.value = v.toFixed(2);
		if (el("imu_h_thr")) el("imu_h_thr").style.left = `${Math.max(0, Math.min(100, (v / 1.5) * 100))}%`;
		setText("imu_h_thr_lbl", `Ngưỡng ngã: ${v.toFixed(2)}m (${Math.round(v * 100)}cm)`);
		return v;
	};
	rngFallThr?.addEventListener("input", () => syncFallThr(rngFallThr.value));
	inpFallThr?.addEventListener("input", () => syncFallThr(inpFallThr.value));
	el("b_imu_fall_thr_save")?.addEventListener("click", async () => {
		const thr = syncFallThr(inpFallThr?.value ?? rngFallThr?.value ?? 0.50);
		const enabled = el("chk_imu_fall_thr_en") ? Boolean(el("chk_imu_fall_thr_en").checked) : true;
		try {
			await apiFetch("/api/settings", { method: "PUT", body: JSON.stringify({ fall_low_height_m: thr, fall_low_height_enabled: enabled }) });
			if (el("cfg_fall_low_h")) el("cfg_fall_low_h").value = thr.toFixed(2);
			if (el("cfg_fall_low_h_en")) el("cfg_fall_low_h_en").value = String(enabled);
			toast(`Đã lưu ngưỡng té ngã: ${thr.toFixed(2)}m.`, "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_imu_flip_v")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/imu/flip_vertical", { method: "POST", body: JSON.stringify({ flip_ai_axis: Boolean(el("chk_imu_flip_ai")?.checked) }) });
			toast("Đã đổi trục lên/xuống.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_imu_zero")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/imu/set_zero", { method: "POST", body: JSON.stringify({ apply_to_ai: Boolean(el("chk_imu_zero_ai")?.checked) }) });
			toast("Đã đặt Zero góc.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_imu_reset_zero")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/imu/reset_zero", { method: "POST" });
			toast("Đã bỏ Zero góc.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});

	const WIZARD_STEPS = [
		{ dir: "zero", btn: "Set OK (Bước 0: Về 0)", desc: "<b>Bước 0 - Đặt đứng yên &amp; Set độ cao:</b> Đặt hộp đứng yên rồi bấm <b>Set OK</b>." },
		{ dir: "front", btn: "Set OK (↑ Hướng TRƯỚC)", desc: "<b>Bước 1 - Hướng TRƯỚC:</b> Nghiêng hộp về phía trước 45°–90°, giữ yên rồi bấm <b>Set OK</b>." },
		{ dir: "back", btn: "Set OK (↓ Hướng SAU)", desc: "<b>Bước 2 - Hướng SAU:</b> Nghiêng hộp về phía sau 45°–90°, giữ yên rồi bấm <b>Set OK</b>." },
		{ dir: "right", btn: "Set OK (→ Hướng PHẢI)", desc: "<b>Bước 3 - Hướng PHẢI:</b> Nghiêng hộp sang phải 45°–90°, giữ yên rồi bấm <b>Set OK</b>." },
		{ dir: "left", btn: "Set OK (← Hướng TRÁI)", desc: "<b>Bước 4 - Hướng TRÁI:</b> Nghiêng hộp sang trái 45°–90°, giữ yên rồi bấm <b>Set OK</b>." },
	];
	let curWizIdx = 0;
	const selectWizDir = (dir) => {
		const idx = WIZARD_STEPS.findIndex((s) => s.dir === dir);
		curWizIdx = idx >= 0 ? idx : 0;
		const st = WIZARD_STEPS[curWizIdx];
		document.querySelectorAll(".imu-dir-chip").forEach((ch) => ch.classList.toggle("act", ch.dataset.dir === st.dir));
		if (el("imu_cal_desc")) el("imu_cal_desc").innerHTML = st.desc;
		setText("b_imu_dir_ok", st.btn);
	};
	const syncHeightInputs = (val) => {
		const h = Math.max(0, Math.min(3.0, Number(val) || 0));
		if (el("rng_imu_height")) el("rng_imu_height").value = String(Math.min(2.5, h));
		if (el("inp_imu_height")) el("inp_imu_height").value = h.toFixed(2);
		return h;
	};
	el("rng_imu_height")?.addEventListener("input", () => syncHeightInputs(el("rng_imu_height").value));
	el("inp_imu_height")?.addEventListener("input", () => syncHeightInputs(el("inp_imu_height").value));
	el("b_imu_height_set")?.addEventListener("click", async () => {
		const h = syncHeightInputs(el("inp_imu_height")?.value ?? 1.0);
		try {
			const res = await apiFetch("/api/imu/set_height", { method: "POST", body: JSON.stringify({ height_m: h }) });
			toast(`Đã lưu độ cao: ${fmt(res.box_height_m, 2)} m.`, "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_imu_wizard")?.addEventListener("click", () => {
		el("imu_cal_panel")?.classList.toggle("hid");
		if (!el("imu_cal_panel")?.classList.contains("hid")) {
			syncHeightInputs(Number(St.lastTel?.imu?.box_height_m ?? 1.0));
			selectWizDir("zero");
		}
	});
	el("b_imu_cal_close")?.addEventListener("click", () => el("imu_cal_panel")?.classList.add("hid"));
	document.querySelectorAll(".imu-dir-chip").forEach((ch) => ch.addEventListener("click", () => selectWizDir(ch.dataset.dir)));
	el("b_imu_dir_ok")?.addEventListener("click", async () => {
		const st = WIZARD_STEPS[curWizIdx];
		const h = Math.max(0, Math.min(3.0, Number(el("inp_imu_height")?.value ?? 1.0) || 1.0));
		const btn = el("b_imu_dir_ok");
		if (btn) btn.disabled = true;
		setText("imu_cal_status", `Đang lấy mẫu '${st.dir.toUpperCase()}' (~1.2s)...`);
		try {
			const res = await apiFetch("/api/imu/calibrate_direction", {
				method: "POST",
				body: JSON.stringify({ direction: st.dir, height_m: st.dir === "zero" ? h : null, duration_s: 1.2 }),
			});
			if (Array.isArray(res.recorded_directions)) {
				document.querySelectorAll(".imu-dir-chip").forEach((ch) => ch.classList.toggle("done", res.recorded_directions.includes(ch.dataset.dir)));
			}
			const msg = st.dir === "zero" ? `Đã về 0 (h=${fmt(res.box_height_m, 2)}m)` : `Đã ghi ${st.dir.toUpperCase()} (${res.dominant_axis})`;
			setText("imu_cal_status", msg);
			toast(msg, "ok");
			if (curWizIdx < WIZARD_STEPS.length - 1) selectWizDir(WIZARD_STEPS[curWizIdx + 1].dir);
		} catch (err) {
			setText("imu_cal_status", `Lỗi: ${err.message}`);
			toast(err.message, "err");
		} finally {
			if (btn) btn.disabled = false;
		}
	});
	el("b_imu_dir_apply")?.addEventListener("click", async () => {
		const h = Math.max(0, Math.min(3.0, Number(el("inp_imu_height")?.value ?? 1.0) || 1.0));
		try {
			const res = await apiFetch("/api/imu/calibrate_direction", { method: "POST", body: JSON.stringify({ direction: "apply", height_m: h, duration_s: 0.2 }) });
			setText("imu_cal_status", `Đã lưu ma trận trục (det=${res.det}, h=${fmt(res.box_height_m, 2)}m).`);
			toast("Đã lưu ma trận trục vào AI.", "ok");
		} catch (err) { toast(err.message, "err"); }
	});
	el("b_imu_dir_reset")?.addEventListener("click", async () => {
		try {
			await apiFetch("/api/imu/calibrate_direction", { method: "POST", body: JSON.stringify({ direction: "reset", duration_s: 0.1 }) });
			document.querySelectorAll(".imu-dir-chip").forEach((ch) => ch.classList.remove("done"));
			selectWizDir("zero");
			setText("imu_cal_status", "Đã reset về trục mặc định.");
			toast("Đã reset trục về mặc định.", "wrn");
		} catch (err) { toast(err.message, "err"); }
	});

	// Check existing session
	try {
		const res = await fetch(apiUrl("/api/auth/me"), { credentials: "include" });
		if (res.ok) {
			const data = await res.json();
			if (data.ok && data.user) { enterApp(data.user); return; }
		}
	} catch (_) {}
	showAuthGate();
}

window.addEventListener("DOMContentLoaded", init);
