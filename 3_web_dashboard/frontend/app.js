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
	theme: "dark",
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
		if (!St.models.length) {
			sm.innerHTML = `<option value="">Không tìm thấy file model trong weights/</option>`;
		} else {
			sm.innerHTML = St.models.map((m) => {
				const dis = m.available ? "" : "disabled";
				const badge = m.recommended ? " ⭐" : (m.available ? "" : " (thiếu runtime)");
				return `<option value="${esc(m.id)}" ${m.id === mRes.active_model_id ? "selected" : ""} ${dis}>${esc(m.name)} · ${m.size_mb}MB${badge}</option>`;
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

	// Obstacles
	const obs = d.obstacles || [];
	const lanVi = { left: "Trái", center: "Giữa", right: "Phải" };
	const obsHtml = obs.length
		? obs.map((o) => `
			<div class="obs_i ${o.is_emergency ? "emg" : ""}">
				<div><strong>${o.track_id >= 0 ? "#" + o.track_id + " " : ""}${esc(o.class_name)}</strong> · ${lanVi[o.lane] || o.lane} <span class="mut">(${Math.round((o.confidence || 0) * 100)}%)</span></div>
				<strong>${fmt(o.distance_m, 2)}m</strong>
			</div>`).join("")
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

function initMap() {
	if (typeof L === "undefined") return;
	try {
		const m = L.map("m_osm").setView([16.0738, 108.1499], 18);
		MapRef.tile = L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", { maxZoom: 20 }).addTo(m);
		MapRef.hom = L.circle([16.0738, 108.1499], { radius: 250, color: "#10b981", fillColor: "#10b981", fillOpacity: 0.09, weight: 2 }).addTo(m);
		MapRef.trl = L.polyline([], { color: "#22d3ee", weight: 3 }).addTo(m);
		MapRef.usr = L.circleMarker([16.0738, 108.1499], { radius: 9, color: "#fff", weight: 3, fillColor: "#0891b2", fillOpacity: 1 }).addTo(m);
		MapRef.osm = m;
	} catch (_) {}
}

function updateGpsUI(g, breach) {
	el("m_crd").textContent = `GPS ${fmt(g.lat, 6)}, ${fmt(g.lng, 6)}${g.simulated ? " (mô phỏng)" : ""}`;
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
	const items = [hw.camera, hw.ultrasonic, hw.gps].filter(Boolean);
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
		if (MapRef.tile) {
			MapRef.tile.setUrl(St.theme === "dark"
				? "https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
				: "https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png");
		}
	});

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

	// TTS
	const sendTts = async (txt) => {
		if (!txt.trim()) return;
		try {
			const res = await apiFetch("/api/tts", { method: "POST", body: JSON.stringify({ text: txt }) });
			toast(res.hardware_played ? `Đã phát loa: "${txt}"` : `Đã mô phỏng TTS: "${txt}"`, res.hardware_played ? "ok" : "wrn");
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
