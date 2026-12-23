/**
 * imu3d.js - Offline 3D sensor box visualization (Three.js vendored locally)
 * Uses unit quaternion SLERP (w, x, y, z) from /ws/telemetry to avoid gimbal lock.
 * Prototype box geometry matches the user's real BlindNav enclosure.
 */
import * as THREE from "./vendor/three.module.js";
import { OrbitControls } from "./vendor/addons/controls/OrbitControls.js";

const BOX_W = 0.56;
const BOX_H = 0.68;
const BOX_D = 0.28;

let renderer = null;
let scene = null;
let camera = null;
let controls = null;
let pivotGroup = null;
let heightGuideGroup = null;
let heightLine = null;
let heightDotBot = null;
let heightDotTop = null;
let heightLabel = null;
let dangerZoneGroup = null;
let dangerThreshold = 0.5;
let lastHeightVisualKey = "";
let animId = null;
let resizeObserver = null;

const targetQuat = new THREE.Quaternion(0, 0, 0, 1);
let targetBoxHeight = 1.0;
let curBoxHeight = 1.0;
let lastPose = {
	pitch: 0,
	roll: 0,
	yaw: 0,
	boxHeight: 1.0,
	estHeight: 1.0,
	dz: 0,
	lowThr: 0.5,
	stationary: false,
	zeroActive: false,
	rotActive: false,
	simulated: true,
};

function getTheme() {
	const t = document.documentElement.getAttribute("data-theme")
		|| document.body?.getAttribute("data-theme")
		|| "dark";
	return t === "light" ? "light" : "dark";
}

function makeTextSprite(text, color = "#4fc3f7", scaleW = 0.45, scaleH = 0.18) {
	const cv = document.createElement("canvas");
	cv.width = 256;
	cv.height = 96;
	const cx = cv.getContext("2d");
	cx.clearRect(0, 0, cv.width, cv.height);
	cx.font = "bold 48px sans-serif";
	cx.fillStyle = color;
	cx.textAlign = "center";
	cx.textBaseline = "middle";
	cx.fillText(text, 128, 48);
	const tex = new THREE.CanvasTexture(cv);
	const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true }));
	sp.scale.set(scaleW, scaleH, 1);
	return sp;
}

function createPrototypeBox(isDark) {
	const group = new THREE.Group();

	const whiteMat = new THREE.MeshStandardMaterial({
		color: isDark ? 0xe9eef3 : 0xf6f7f8,
		roughness: 0.72,
		metalness: 0.04,
	});
	const whiteEdgeMat = new THREE.MeshStandardMaterial({
		color: isDark ? 0xd2dbe3 : 0xe2e6ea,
		roughness: 0.78,
		metalness: 0.02,
	});
	const darkHoleMat = new THREE.MeshStandardMaterial({
		color: 0x0b0e12,
		roughness: 0.85,
		metalness: 0.1,
	});
	const lensGlassMat = new THREE.MeshStandardMaterial({
		color: 0x16202b,
		roughness: 0.15,
		metalness: 0.85,
	});
	const silverMat = new THREE.MeshStandardMaterial({
		color: 0xbcc5cf,
		roughness: 0.28,
		metalness: 0.85,
	});
	const meshDarkMat = new THREE.MeshStandardMaterial({
		color: 0x1b1f26,
		roughness: 0.9,
		metalness: 0.3,
	});
	const patchBorderMat = new THREE.MeshStandardMaterial({
		color: 0xc9a882,
		roughness: 0.75,
		metalness: 0.05,
	});

	// 1. Thân hộp chính
	const body = new THREE.Mesh(new THREE.BoxGeometry(BOX_W, BOX_H, BOX_D), whiteMat);
	body.castShadow = true;
	body.receiveShadow = true;
	group.add(body);

	// 2. Nắp trên nhô ra phía trước (+Z)
	const lidOverhangFront = 0.095;
	const lidThick = 0.022;
	const lidD = BOX_D + lidOverhangFront + 0.015;
	const lid = new THREE.Mesh(new THREE.BoxGeometry(BOX_W + 0.015, lidThick, lidD), whiteEdgeMat);
	lid.position.set(0, BOX_H / 2 + lidThick / 2 - 0.002, lidOverhangFront / 2);
	lid.castShadow = true;
	lid.receiveShadow = true;
	group.add(lid);

	// TRÊN NẮP (+Y)
	const topY = BOX_H / 2 + lidThick;
	const ovalHole = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.055, 0.018, 28), darkHoleMat);
	ovalHole.scale.set(1.35, 1, 0.72);
	ovalHole.position.set(-0.115, topY - 0.006, -0.055);
	group.add(ovalHole);

	const patchOuter = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.008, 0.095), patchBorderMat);
	patchOuter.position.set(-0.105, topY + 0.001, 0.095);
	group.add(patchOuter);
	const patchInner = new THREE.Mesh(new THREE.BoxGeometry(0.075, 0.01, 0.065), whiteMat);
	patchInner.position.set(-0.105, topY + 0.0015, 0.095);
	group.add(patchInner);
	const patchDot = new THREE.Mesh(new THREE.BoxGeometry(0.022, 0.012, 0.022), silverMat);
	patchDot.position.set(-0.105, topY + 0.002, 0.095);
	group.add(patchDot);

	const btnBase = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.034, 0.012, 24), whiteEdgeMat);
	btnBase.position.set(0.145, topY + 0.004, 0.03);
	group.add(btnBase);
	const btnCap = new THREE.Mesh(new THREE.CylinderGeometry(0.026, 0.026, 0.024, 24), whiteMat);
	btnCap.position.set(0.145, topY + 0.018, 0.03);
	group.add(btnCap);

	// MẶT TRƯỚC (+Z): Camera + 2 mắt HC-SR04 + khung chữ U dưới
	const frontZ = BOX_D / 2;
	const railH = 0.28;
	const railT = 0.02;
	const railD = 0.022;
	const leftRail = new THREE.Mesh(new THREE.BoxGeometry(railT, railH, railD), whiteEdgeMat);
	leftRail.position.set(-BOX_W / 2 + railT / 2, -BOX_H / 2 + railH / 2, frontZ + railD / 2);
	group.add(leftRail);
	const rightRail = new THREE.Mesh(new THREE.BoxGeometry(railT, railH, railD), whiteEdgeMat);
	rightRail.position.set(BOX_W / 2 - railT / 2, -BOX_H / 2 + railH / 2, frontZ + railD / 2);
	group.add(rightRail);
	const bottomRail = new THREE.Mesh(new THREE.BoxGeometry(BOX_W, railT, railD), whiteEdgeMat);
	bottomRail.position.set(0, -BOX_H / 2 + railT / 2, frontZ + railD / 2);
	group.add(bottomRail);

	const camHole = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.018, 28), darkHoleMat);
	camHole.rotation.x = Math.PI / 2;
	camHole.position.set(0, 0.165, frontZ + 0.002);
	group.add(camHole);
	const camLens = new THREE.Mesh(new THREE.CylinderGeometry(0.022, 0.022, 0.024, 24), lensGlassMat);
	camLens.rotation.x = Math.PI / 2;
	camLens.position.set(0, 0.165, frontZ + 0.005);
	group.add(camLens);

	[-0.068, 0.068].forEach((xPos) => {
		const cyl = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.042, 0.055, 28), silverMat);
		cyl.rotation.x = Math.PI / 2;
		cyl.position.set(xPos, 0.025, frontZ + 0.026);
		cyl.castShadow = true;
		group.add(cyl);
		const inner = new THREE.Mesh(new THREE.CylinderGeometry(0.031, 0.031, 0.058, 24), meshDarkMat);
		inner.rotation.x = Math.PI / 2;
		inner.position.set(xPos, 0.025, frontZ + 0.026);
		group.add(inner);
	});

	// MẶT TRÁI (-X): Trục chiết áp + Lỗ bát giác đen
	const leftX = -BOX_W / 2;
	const nut = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.032, 0.018, 6), silverMat);
	nut.rotation.z = Math.PI / 2;
	nut.position.set(leftX - 0.008, 0.17, -0.07);
	group.add(nut);
	const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.062, 16), silverMat);
	shaft.rotation.z = Math.PI / 2;
	shaft.position.set(leftX - 0.035, 0.17, -0.07);
	shaft.castShadow = true;
	group.add(shaft);
	const octHole = new THREE.Mesh(new THREE.CylinderGeometry(0.068, 0.068, 0.018, 8), darkHoleMat);
	octHole.rotation.z = Math.PI / 2;
	octHole.position.set(leftX - 0.001, -0.03, 0.01);
	group.add(octHole);
	const octInner = new THREE.Mesh(new THREE.CylinderGeometry(0.044, 0.044, 0.022, 24), lensGlassMat);
	octInner.rotation.z = Math.PI / 2;
	octInner.position.set(leftX - 0.002, -0.03, 0.01);
	group.add(octInner);

	// MẶT PHẢI (+X): Khe chữ nhật dọc
	const rightX = BOX_W / 2;
	const slot = new THREE.Mesh(new THREE.BoxGeometry(0.016, 0.21, 0.055), darkHoleMat);
	slot.position.set(rightX + 0.001, -0.01, -0.03);
	group.add(slot);
	for (let i = 0; i < 4; i++) {
		const rib = new THREE.Mesh(new THREE.BoxGeometry(0.018, 0.012, 0.045), meshDarkMat);
		rib.position.set(rightX + 0.002, -0.07 + i * 0.042, -0.03);
		group.add(rib);
	}

	// MẶT SAU (-Z): Ngàm kẹp & 3 cánh tam giác mỗi bên
	const backZ = -BOX_D / 2;
	const mountPlate = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.26, 0.035), whiteEdgeMat);
	mountPlate.position.set(0, 0.0, backZ - 0.0175);
	mountPlate.castShadow = true;
	group.add(mountPlate);

	[-0.055, 0.055].forEach((gx) => {
		const groove = new THREE.Mesh(
			new THREE.BoxGeometry(0.024, 0.19, 0.042),
			new THREE.MeshStandardMaterial({ color: isDark ? 0xa3b0bd : 0xcbd5e1, roughness: 0.8 }),
		);
		groove.position.set(gx, -0.01, backZ - 0.018);
		group.add(groove);
	});

	const finShape = new THREE.Shape();
	finShape.moveTo(0, -0.012);
	finShape.lineTo(0.085, -0.004);
	finShape.lineTo(0.085, 0.004);
	finShape.lineTo(0, 0.018);
	finShape.closePath();
	const finGeo = new THREE.ExtrudeGeometry(finShape, { depth: 0.018, bevelEnabled: false });
	[-0.085, 0.0, 0.085].forEach((fy) => {
		const finR = new THREE.Mesh(finGeo, whiteMat);
		finR.position.set(0.115, fy, backZ - 0.024);
		finR.castShadow = true;
		group.add(finR);
		const finL = new THREE.Mesh(finGeo, whiteMat);
		finL.rotation.y = Math.PI;
		finL.position.set(-0.115, fy, backZ - 0.006);
		finL.castShadow = true;
		group.add(finL);
	});

	// Local 3-axis arrows attached to the box so orientation is unmistakable
	group.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 0), 0.56, 0xff5555, 0.08, 0.05));
	group.add(new THREE.ArrowHelper(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 0), 0.62, 0x38bdf8, 0.08, 0.05));
	group.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0, 0), 0.52, 0x4ade80, 0.08, 0.05));

	const lblFront = makeTextSprite("TRƯỚC", "#4ade80", 0.34, 0.14);
	lblFront.position.set(0, 0.06, frontZ + 0.34);
	group.add(lblFront);

	const lblTop = makeTextSprite("TRÊN", "#38bdf8", 0.28, 0.12);
	lblTop.position.set(0, topY + 0.26, 0);
	group.add(lblTop);

	return group;
}

function heightZoneColor(h, thr, isDark) {
	if (h < thr) return { hex: 0xef4444, css: "#ef4444", bg: "rgba(127,29,29,0.92)", fg: "#fecaca" };
	if (h < thr + 0.20) return { hex: 0xf59e0b, css: "#f59e0b", bg: "rgba(120,53,15,0.90)", fg: "#fde68a" };
	return {
		hex: isDark ? 0x38bdf8 : 0x0284c7,
		css: isDark ? "#38bdf8" : "#0284c7",
		bg: isDark ? "rgba(8,13,26,0.88)" : "rgba(255,255,255,0.94)",
		fg: isDark ? "#38bdf8" : "#0369a1",
	};
}

function drawHeightLabelCanvas(canvas, text, col) {
	const cx = canvas.getContext("2d");
	cx.clearRect(0, 0, canvas.width, canvas.height);
	// Rounded pill backdrop for high contrast
	const padX = 12, padY = 10, r = 22;
	const w = canvas.width - padX * 2, h = canvas.height - padY * 2;
	cx.beginPath();
	cx.moveTo(padX + r, padY);
	cx.lineTo(padX + w - r, padY);
	cx.quadraticCurveTo(padX + w, padY, padX + w, padY + r);
	cx.lineTo(padX + w, padY + h - r);
	cx.quadraticCurveTo(padX + w, padY + h, padX + w - r, padY + h);
	cx.lineTo(padX + r, padY + h);
	cx.quadraticCurveTo(padX, padY + h, padX, padY + h - r);
	cx.lineTo(padX, padY + r);
	cx.quadraticCurveTo(padX, padY, padX + r, padY);
	cx.closePath();
	cx.fillStyle = col.bg;
	cx.fill();
	cx.lineWidth = 4;
	cx.strokeStyle = col.css;
	cx.stroke();
	cx.font = "bold 46px sans-serif";
	cx.fillStyle = col.fg;
	cx.textAlign = "center";
	cx.textBaseline = "middle";
	cx.fillText(text, canvas.width / 2, canvas.height / 2 + 2);
}

function buildDangerZone(thr) {
	if (!dangerZoneGroup) return;
	while (dangerZoneGroup.children.length > 0) {
		dangerZoneGroup.remove(dangerZoneGroup.children[0]);
	}
	const y = Math.max(0.02, thr);
	const plane = new THREE.Mesh(
		new THREE.PlaneGeometry(1.6, 1.6),
		new THREE.MeshBasicMaterial({
			color: 0xef4444,
			transparent: true,
			opacity: 0.14,
			side: THREE.DoubleSide,
			depthWrite: false,
		}),
	);
	plane.rotation.x = -Math.PI / 2;
	plane.position.y = y;
	dangerZoneGroup.add(plane);

	const edges = new THREE.LineSegments(
		new THREE.EdgesGeometry(new THREE.PlaneGeometry(1.6, 1.6)),
		new THREE.LineBasicMaterial({ color: 0xef4444, transparent: true, opacity: 0.72 }),
	);
	edges.rotation.x = -Math.PI / 2;
	edges.position.y = y + 0.002;
	dangerZoneGroup.add(edges);

	const lbl = makeTextSprite(`Ngưỡng ${y.toFixed(2)}m`, "#f87171", 0.56, 0.2);
	lbl.position.set(-0.56, y + 0.09, 0.72);
	dangerZoneGroup.add(lbl);
}

function buildHeightGuide(isDark) {
	while (heightGuideGroup.children.length > 0) {
		heightGuideGroup.remove(heightGuideGroup.children[0]);
	}
	const col = heightZoneColor(curBoxHeight, dangerThreshold, isDark);
	const pts = [new THREE.Vector3(0, 0, 0), new THREE.Vector3(0, curBoxHeight, 0)];
	const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
	const lineMat = new THREE.LineDashedMaterial({ color: col.hex, dashSize: 0.07, gapSize: 0.04 });
	heightLine = new THREE.Line(lineGeo, lineMat);
	heightLine.computeLineDistances();
	heightGuideGroup.add(heightLine);

	const dotGeo = new THREE.SphereGeometry(0.028, 12, 12);
	const dotMat = new THREE.MeshBasicMaterial({ color: col.hex });
	heightDotBot = new THREE.Mesh(dotGeo, dotMat);
	heightDotBot.position.set(0, 0.005, 0);
	heightGuideGroup.add(heightDotBot);
	heightDotTop = new THREE.Mesh(dotGeo, dotMat);
	heightDotTop.position.set(0, curBoxHeight, 0);
	heightGuideGroup.add(heightDotTop);

	const cv = document.createElement("canvas");
	cv.width = 300;
	cv.height = 104;
	const txt = curBoxHeight < dangerThreshold ? `⚠ ${curBoxHeight.toFixed(2)} m` : `${curBoxHeight.toFixed(2)} m`;
	drawHeightLabelCanvas(cv, txt, col);
	const tex = new THREE.CanvasTexture(cv);
	heightLabel = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true }));
	heightLabel.scale.set(0.62, 0.22, 1);
	heightLabel.position.set(0.42, Math.max(0.18, curBoxHeight / 2), 0);
	heightLabel.userData = { canvas: cv, texture: tex };
	heightGuideGroup.add(heightLabel);
	lastHeightVisualKey = `${txt}|${col.css}`;
}

function syncHeightGuide(h) {
	if (!heightLine || !heightDotTop || !heightLabel) return;
	const isDark = getTheme() === "dark";
	const hh = Math.max(0.0, h);
	const col = heightZoneColor(hh, dangerThreshold, isDark);
	const posAttr = heightLine.geometry.getAttribute("position");
	posAttr.setXYZ(1, 0, hh, 0);
	posAttr.needsUpdate = true;
	heightLine.computeLineDistances();
	heightLine.material.color.setHex(col.hex);
	if (heightDotBot) heightDotBot.material.color.setHex(col.hex);
	heightDotTop.material.color.setHex(col.hex);
	heightDotTop.position.y = hh;
	heightLabel.position.y = Math.max(0.18, hh / 2);
	const txt = hh < dangerThreshold ? `⚠ ${hh.toFixed(2)} m` : `${hh.toFixed(2)} m`;
	const key = `${txt}|${col.css}`;
	if (key !== lastHeightVisualKey) {
		lastHeightVisualKey = key;
		drawHeightLabelCanvas(heightLabel.userData.canvas, txt, col);
		heightLabel.userData.texture.needsUpdate = true;
	}
}

function setCameraView(mode) {
	if (!camera || !controls) return;
	const yMid = Math.max(0.25, curBoxHeight) + BOX_H / 2;
	controls.target.set(0, yMid, 0);
	if (mode === "front") camera.position.set(0, yMid + 0.12, 1.9);
	else if (mode === "back") camera.position.set(0, yMid + 0.12, -1.9);
	else if (mode === "left") camera.position.set(-1.9, yMid + 0.12, 0);
	else if (mode === "right") camera.position.set(1.9, yMid + 0.12, 0);
	else camera.position.set(1.55, yMid + 0.65, 1.85);
	controls.update();
}

function buildScene(mount) {
	if (animId) cancelAnimationFrame(animId);
	if (renderer && renderer.domElement.parentNode === mount) {
		mount.removeChild(renderer.domElement);
		renderer.dispose();
	}

	const isDark = getTheme() === "dark";
	scene = new THREE.Scene();
	scene.background = new THREE.Color(isDark ? "#080d1a" : "#eef4ff");

	const width = mount.clientWidth || 320;
	const height = mount.clientHeight || 250;
	camera = new THREE.PerspectiveCamera(38, width / height, 0.05, 50);
	camera.position.set(1.55, curBoxHeight + BOX_H / 2 + 0.65, 1.85);

	renderer = new THREE.WebGLRenderer({ antialias: true });
	renderer.setSize(width, height);
	renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
	renderer.shadowMap.enabled = true;
	renderer.shadowMap.type = THREE.PCFSoftShadowMap;
	mount.appendChild(renderer.domElement);

	controls = new OrbitControls(camera, renderer.domElement);
	controls.target.set(0, curBoxHeight + BOX_H / 2 - 0.12, 0);
	controls.enableDamping = true;
	controls.dampingFactor = 0.08;
	controls.minDistance = 0.9;
	controls.maxDistance = 6.0;
	controls.update();

	// Lighting
	scene.add(new THREE.AmbientLight(0xffffff, isDark ? 0.68 : 0.85));
	const keyLight = new THREE.DirectionalLight(0xffffff, isDark ? 1.15 : 0.98);
	keyLight.position.set(3, 5, 4);
	keyLight.castShadow = true;
	keyLight.shadow.mapSize.set(512, 512);
	scene.add(keyLight);

	const fillLight = new THREE.DirectionalLight(isDark ? 0x6ba6d9 : 0xffe6cc, 0.45);
	fillLight.position.set(-4, 2, -3);
	scene.add(fillLight);

	// Ground floor + shadow + grid
	const floor = new THREE.Mesh(
		new THREE.PlaneGeometry(8, 8),
		new THREE.ShadowMaterial({ opacity: isDark ? 0.45 : 0.18 }),
	);
	floor.rotation.x = -Math.PI / 2;
	floor.receiveShadow = true;
	scene.add(floor);

	const grid = new THREE.GridHelper(
		5,
		18,
		isDark ? "#4a7fa5" : "#0284c7",
		isDark ? "#1e3a50" : "#cbd5e1",
	);
	scene.add(grid);

	// World reference arrows on floor
	scene.add(new THREE.ArrowHelper(new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0.01, 0), 0.78, 0xff5555, 0.08, 0.05));
	scene.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0.01, 0), 0.78, 0x4ade80, 0.08, 0.05));

	dangerZoneGroup = new THREE.Group();
	scene.add(dangerZoneGroup);
	buildDangerZone(dangerThreshold);

	heightGuideGroup = new THREE.Group();
	scene.add(heightGuideGroup);
	buildHeightGuide(isDark);

	pivotGroup = new THREE.Group();
	pivotGroup.position.set(0, curBoxHeight + BOX_H / 2, 0);
	pivotGroup.quaternion.copy(targetQuat);
	pivotGroup.add(createPrototypeBox(isDark));
	scene.add(pivotGroup);

	const animate = () => {
		animId = requestAnimationFrame(animate);
		if (pivotGroup) {
			const ang = pivotGroup.quaternion.angleTo(targetQuat);
			if (ang > 0.004) {
				pivotGroup.quaternion.slerp(targetQuat, lastPose.stationary ? 0.18 : 0.36);
			} else if (ang > 0.0001) {
				pivotGroup.quaternion.copy(targetQuat);
			}
			const dh = targetBoxHeight - curBoxHeight;
			if (Math.abs(dh) > 0.002) {
				curBoxHeight += dh * 0.45;
				pivotGroup.position.y = curBoxHeight + BOX_H / 2;
				syncHeightGuide(curBoxHeight);
			}
		}
		controls.update();
		renderer.render(scene, camera);
	};
	animate();
}

function updateOverlay() {
	const ov = document.getElementById("imu_3d_ov");
	if (ov) {
		const tags = [];
		if (lastPose.stationary) tags.push("YÊN");
		if (lastPose.zeroActive) tags.push("ZERO");
		const suffix = tags.length ? ` · ${tags.join("·")}` : "";
		ov.textContent = `P ${lastPose.pitch.toFixed(1)}° · R ${lastPose.roll.toFixed(1)}° · Y ${lastPose.yaw.toFixed(1)}° · h ${lastPose.estHeight.toFixed(2)}m${suffix}`;
	}
}

export function setImu3DHeight(h) {
	const val = Math.max(0.0, Math.min(3.0, Number(h) || 0));
	targetBoxHeight = val;
	lastPose.boxHeight = val;
	lastPose.estHeight = val;
	updateOverlay();
}

export function updateImu3D(imu = {}) {
	const qArr = Array.isArray(imu.q) && imu.q.length === 4 ? imu.q : null;
	if (qArr) {
		// Backend sends [w, x, y, z]; Three.js Quaternion constructor takes (x, y, z, w)
		const qw = Number(qArr[0]);
		const qx = Number(qArr[1]);
		const qy = Number(qArr[2]);
		const qz = Number(qArr[3]);
		if (Number.isFinite(qw) && Number.isFinite(qx) && Number.isFinite(qy) && Number.isFinite(qz)) {
			targetQuat.set(qx, qy, qz, qw).normalize();
		}
	} else {
		const p = -Number(imu.display_pitch_deg ?? imu.pitch_deg ?? 0) * (Math.PI / 180);
		const r = Number(imu.display_roll_deg ?? imu.roll_deg ?? 0) * (Math.PI / 180);
		const y = Number(imu.display_yaw_deg ?? imu.yaw_deg ?? 0) * (Math.PI / 180);
		const eu = new THREE.Euler(p, y, r, "YXZ");
		targetQuat.setFromEuler(eu);
	}
	const baseH = Number(imu.box_height_m ?? lastPose.boxHeight ?? 1.0);
	const dz = Number(imu.dz_m ?? 0);
	const estH = Math.max(0.0, Math.min(3.0, Number(imu.est_height_m ?? (baseH + dz))));
	const lowThr = Math.max(0.1, Math.min(2.0, Number(imu.low_height_threshold_m ?? dangerThreshold ?? 0.5)));
	if (Math.abs(lowThr - dangerThreshold) > 0.005) {
		dangerThreshold = lowThr;
		buildDangerZone(dangerThreshold);
	}
	targetBoxHeight = estH;
	lastPose = {
		pitch: Number(imu.display_pitch_deg ?? imu.pitch_deg ?? 0),
		roll: Number(imu.display_roll_deg ?? imu.roll_deg ?? 0),
		yaw: Number(imu.display_yaw_deg ?? imu.yaw_deg ?? 0),
		boxHeight: baseH,
		estHeight: estH,
		dz,
		lowThr,
		stationary: Boolean(imu.stationary),
		zeroActive: Boolean(imu.zero_active),
		rotActive: Boolean(imu.rot_active),
		simulated: Boolean(imu.simulated),
	};
	updateOverlay();
}

function initImu3D() {
	const mount = document.getElementById("imu_3d_mount");
	if (!mount) return;
	try {
		buildScene(mount);
	} catch (err) {
		mount.innerHTML = `<div class="mut" style="padding:18px;text-align:center">Không thể khởi tạo WebGL 3D (${err.message}).</div>`;
		return;
	}

	document.querySelectorAll("[data-imu-cam]").forEach((btn) => {
		btn.addEventListener("click", () => setCameraView(btn.dataset.imuCam));
	});

	if (typeof ResizeObserver !== "undefined") {
		resizeObserver = new ResizeObserver(() => {
			if (!renderer || !camera || !mount.clientWidth || !mount.clientHeight) return;
			camera.aspect = mount.clientWidth / mount.clientHeight;
			camera.updateProjectionMatrix();
			renderer.setSize(mount.clientWidth, mount.clientHeight);
		});
		resizeObserver.observe(mount);
	}

	window.addEventListener("resize", () => {
		if (!renderer || !camera || !mount.clientWidth || !mount.clientHeight) return;
		camera.aspect = mount.clientWidth / mount.clientHeight;
		camera.updateProjectionMatrix();
		renderer.setSize(mount.clientWidth, mount.clientHeight);
	});

	const observer = new MutationObserver(() => {
		try {
			buildScene(mount);
		} catch (_) {}
	});
	observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
	if (document.body) {
		observer.observe(document.body, { attributes: true, attributeFilter: ["data-theme"] });
	}
}

export function setImu3DDangerThreshold(thr) {
	const val = Math.max(0.1, Math.min(2.0, Number(thr) || 0.5));
	dangerThreshold = val;
	lastPose.lowThr = val;
	buildDangerZone(dangerThreshold);
	syncHeightGuide(curBoxHeight);
}

window.updateImu3D = updateImu3D;
window.setImu3DCam = setCameraView;
window.setImu3DHeight = setImu3DHeight;
window.setImu3DDangerThreshold = setImu3DDangerThreshold;

if (document.readyState === "loading") {
	document.addEventListener("DOMContentLoaded", initImu3D);
} else {
	initImu3D();
}
