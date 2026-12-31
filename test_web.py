import atexit,glob,json,math,os,re,serial,shutil,struct,subprocess,threading,time,wave
from flask import Flask,Response,request
from smbus2 import SMBus
import RPi.GPIO as GPIO
pin_int=4
pin_trg=27
pin_ech=17
wav_pth='/tmp/tst_spk.wav'
bus=None
adr=0x68
ser=None
run=True
spk_prc=None
tts_prc=None
spk_seq=0
Prt=('/dev/serial0','/dev/ttyS0','/dev/ttyAMA0')
Tns=(523,659,784,1047)
Ctl=('Headphone','PCM','Master','Speaker')
Lck=threading.Lock()
Raw=bytearray()
Dev=[{'id':'default','lbl':'Mặc định (default)'}]
Cmd=[]
Mpu={'ok':0,'adr':'--','who':'--','ax':0.0,'ay':0.0,'az':0.0,'gx':0.0,'gy':0.0,'gz':0.0,'tmp':0.0,'int':0,'cnt':0,'err':''}
Gps={'ok':0,'fix':0,'sat':0,'lat':None,'lon':None,'alt':None,'spd':0.0,'hdp':None,'acc':None,'cog':None,'utc':'','cnt':0,'raw':'','prt':'--','err':''}
Ult={'ok':0,'cm':0.0,'cnt':0,'err':''}
Fan={'ok':0,'cpu':0.0,'err':''}
Spk={'ok':1,'st':'Sẵn sàng','dev':'default','vol':80,'err':'','devs':Dev}
Out={'mpu':Mpu,'gps':Gps,'ult':Ult,'fan':Fan,'spk':Spk}
Pts=[]
Buf=[]
app=Flask(__name__)
html='''<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pi 4 Test Dashboard</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<style>
*{box-sizing:border-box;margin:0;padding:0;}
body{font-family:system-ui,sans-serif;background:#0d1117;color:#e6edf3;padding:16px;}
.hdr{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:16px;padding-bottom:12px;border-bottom:1px solid #30363d;}
h1{font-size:20px;}
.ctl{display:flex;align-items:center;gap:10px;font-size:13px;color:#8b949e;}
button{background:#21262d;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:6px 11px;cursor:pointer;font-size:13px;}
.pri{background:#1f6feb;border-color:#388bfd;}
.btn_sm{padding:4px 9px;font-size:12px;}
.sim{background:#9e6a03;border-color:#d29922;color:#fff;}
.grd{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px;}
.crd{background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px;}
.gps{grid-column:1/-1;}
.g_wr{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(260px,1fr);gap:14px;align-items:stretch;}
@media(max-width:860px){.g_wr{grid-template-columns:1fr;}}
.m_wp{position:relative;min-height:380px;height:440px;border-radius:8px;overflow:hidden;border:1px solid #30363d;background:#e5e3df;}
#map_box{width:100%;height:100%;}
.m_hud{position:absolute;top:10px;left:52px;right:10px;z-index:500;pointer-events:none;display:flex;flex-wrap:wrap;gap:6px;align-items:center;}
.m_pl{background:rgba(13,17,23,0.88);color:#e6edf3;border:1px solid #30363d;border-radius:999px;padding:4px 10px;font-size:12px;font-weight:600;}
.m_er{display:none;position:absolute;top:44px;left:52px;right:10px;z-index:500;background:rgba(110,33,36,0.92);color:#ffa198;border:1px solid #f85149;border-radius:6px;padding:5px 9px;font-size:11px;pointer-events:none;}
.m_lyr{position:absolute;left:10px;bottom:34px;z-index:500;display:flex;gap:4px;flex-wrap:wrap;}
.ly_bt{background:rgba(13,17,23,0.88);color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:5px 9px;font-size:11px;font-weight:600;cursor:pointer;}
.ly_bt.on{background:#1a73e8;border-color:#1a73e8;color:#fff;}
.m_ctl{position:absolute;right:10px;bottom:34px;z-index:500;display:flex;flex-direction:column;gap:8px;align-items:flex-end;}
.m_bt{width:40px;height:40px;border-radius:50%;padding:0;display:flex;align-items:center;justify-content:center;font-size:20px;background:rgba(13,17,23,0.9);color:#e6edf3;border:1px solid #30363d;box-shadow:0 2px 8px rgba(0,0,0,0.45);}
.m_bt.on{background:#1a73e8;border-color:#1a73e8;color:#fff;}
.dot_wp{width:64px;height:64px;position:relative;display:flex;align-items:center;justify-content:center;pointer-events:none;}
.dot_cn{position:absolute;inset:0;border-radius:50%;background:radial-gradient(circle,rgba(26,115,232,0.58) 0%,rgba(26,115,232,0) 70%);clip-path:polygon(50% 50%,22% 0%,78% 0%);z-index:0;}
.dot_pl{position:absolute;width:24px;height:24px;border-radius:50%;background:rgba(26,115,232,0.35);animation:pls 1.8s ease-out infinite;z-index:1;}
.dot_cr{position:relative;width:16px;height:16px;border-radius:50%;background:#1a73e8;border:3px solid #fff;box-shadow:0 0 8px rgba(26,115,232,0.85);z-index:2;}
@keyframes pls{0%{transform:scale(0.8);opacity:0.9;}100%{transform:scale(2.4);opacity:0;}}
.top{display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;}
.sub{font-size:12px;color:#8b949e;margin-bottom:12px;}
.bd{font-size:11px;font-weight:700;padding:3px 8px;border-radius:12px;white-space:nowrap;}
.ok{background:#1f6f3b;color:#7ee787;}
.er{background:#6e2124;color:#ffa198;}
.wn{background:#5c4514;color:#f2cc60;}
.in{background:#1a3f66;color:#79c0ff;}
.row{display:flex;justify-content:space-between;gap:8px;padding:5px 0;border-bottom:1px solid #21262d;font-size:14px;}
.row span:first-child{color:#8b949e;}
.big{font-size:32px;font-weight:700;color:#58a6ff;margin:8px 0;}
.bar{height:10px;background:#21262d;border-radius:5px;overflow:hidden;margin-bottom:10px;}
.fil{height:100%;background:#58a6ff;width:0%;transition:width 0.2s;}
.flx{display:flex;gap:8px;align-items:center;margin-top:8px;flex-wrap:wrap;}
select,input[type=text]{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:6px;padding:6px 8px;font-size:13px;flex:1;min-width:140px;}
input[type=range]{flex:1;}
code{display:block;margin-top:8px;padding:8px;background:#0d1117;border:1px solid #21262d;border-radius:6px;font-size:11px;color:#79c0ff;word-break:break-all;}
.err{margin-top:8px;font-size:12px;color:#ff7b72;min-height:16px;word-break:break-word;}
a{display:none;margin-top:8px;color:#58a6ff;font-size:13px;}
</style>
</head>
<body>
<div class="hdr">
<h1>Raspberry Pi 4 - Test thiết bị</h1>
<div class="ctl"><span id="ts">--:--:--</span><button id="tbtn" onclick="tog()">Tạm dừng</button></div>
</div>
<div class="grd">
<div class="crd gps">
<div class="top"><h2>GPS NEO-6M - Bản đồ trực tiếp</h2><div class="flx" style="margin:0"><button id="btn_sim" class="btn_sm" onclick="tog_sim()">Giả lập</button><button id="btn_clr" class="btn_sm" onclick="clr_trk()">Xóa vệt</button><span id="g_st" class="bd er">ERR</span></div></div>
<div class="sub">UART @9600 | GPIO14→RX, GPIO15→TX | 5V (Pin 2) | GND (Pin 14)</div>
<div class="g_wr">
<div class="m_wp">
<div id="map_box"></div>
<div class="m_hud"><span id="m_md" class="m_pl">Khóa tâm: BẬT</span><span id="m_co" class="m_pl">Chờ GPS fix...</span></div>
<div id="mp_er" class="m_er"></div>
<div class="m_lyr"><button id="ly_rd" class="ly_bt on" onclick="set_lay('rd')">Bản đồ</button><button id="ly_tr" class="ly_bt" onclick="set_lay('tr')">Địa hình</button><button id="ly_st" class="ly_bt" onclick="set_lay('st')">Vệ tinh</button><button id="ly_os" class="ly_bt" onclick="set_lay('os')">OSM</button></div>
<div class="m_ctl"><button id="btn_fol" class="m_bt on" title="Khóa chấm tròn ở giữa" onclick="tog_fol()">◎</button></div>
</div>
<div>
<div class="row"><span>Cổng UART</span><span id="g_pt">--</span></div>
<div class="row"><span>Vệ tinh</span><span id="g_sa">0</span></div>
<div class="row"><span>Vĩ độ (Lat)</span><span id="g_la">--</span></div>
<div class="row"><span>Kinh độ (Lon)</span><span id="g_lo">--</span></div>
<div class="row"><span>Sai số (HDOP)</span><span id="g_ac">--</span></div>
<div class="row"><span>Hướng di chuyển</span><span id="g_hd">--</span></div>
<div class="row"><span>Độ cao / Tốc độ</span><span><b id="g_al">--</b> / <b id="g_sp">--</b></span></div>
<div class="row"><span>Giờ UTC / Số dòng</span><span><b id="g_tm">--</b> / <b id="g_ct">0</b></span></div>
<a id="g_lk" target="_blank">Mở trên Google Maps</a>
<code id="g_rw">--</code>
<div class="err" id="g_er"></div>
</div>
</div>
</div>
<div class="crd">
<div class="top"><h2>GY-521 (MPU-6050)</h2><span id="m_st" class="bd er">ERR</span></div>
<div class="sub">I2C GPIO2/3 (Pin 3,5) | INT GPIO4 (Pin 7) | 3.3V (Pin 1) | GND (Pin 20)</div>
<div class="row"><span>Địa chỉ / WHO_AM_I</span><span id="m_id">--</span></div>
<div class="row"><span>Gia tốc X, Y, Z (g)</span><span id="m_ac">--</span></div>
<div class="row"><span>Con quay X, Y, Z (°/s)</span><span id="m_gy">--</span></div>
<div class="row"><span>Nhiệt độ chip</span><span id="m_tp">--</span></div>
<div class="row"><span>Chân INT (mức / xung)</span><span id="m_in">--</span></div>
<div class="err" id="m_er"></div>
</div>
<div class="crd">
<div class="top"><h2>HC-SR04 (Siêu âm)</h2><span id="u_st" class="bd er">ERR</span></div>
<div class="sub">Trig GPIO27 (Pin 13) | Echo GPIO17 (Pin 11 - phân áp) | 5V (Pin 2) | GND (Pin 9)</div>
<div class="big" id="u_cm">-- cm</div>
<div class="bar"><div class="fil" id="u_br"></div></div>
<div class="row"><span>Số lần đo thành công</span><span id="u_ct">0</span></div>
<div class="err" id="u_er"></div>
</div>
<div class="crd">
<div class="top"><h2>Loa / Audio (TTS)</h2><span id="s_st" class="bd in">Sẵn sàng</span></div>
<div class="sub">3.5mm / USB / Bluetooth (ALSA / PipeWire + espeak-ng)</div>
<div class="flx"><select id="s_dv"></select><button onclick="send_spk('scan')">Quét</button></div>
<div class="flx"><span style="font-size:13px;color:#8b949e">Âm lượng</span><input type="range" id="s_vl" min="0" max="100" value="80" oninput="el('s_vb').textContent=this.value+'%'" onchange="send_spk('vol')"><span id="s_vb" style="font-size:13px;min-width:34px">80%</span></div>
<div class="flx"><input type="text" id="s_tx" value="Xin chào, hệ thống dẫn đường sẵn sàng"></div>
<div class="flx"><button class="pri" onclick="send_spk('tone')">Phát Beep</button><button class="pri" onclick="send_spk('tts')">Đọc TTS</button><button class="pri" onclick="send_spk('stop')">Dừng</button></div>
<div class="err" id="s_er"></div>
</div>
<div class="crd">
<div class="top"><h2>Fan 5V &amp; CPU Pi 4</h2><span class="bd in">LUÔN BẬT</span></div>
<div class="sub">Pin 4 (5V) &amp; Pin 6 (GND) — Quay liên tục (không điều khiển qua GPIO)</div>
<div class="big" id="f_tp">-- °C</div>
<div class="row"><span>Trạng thái quạt</span><span>Cấp nguồn trực tiếp 5V</span></div>
<div class="row"><span>Cách kiểm tra</span><span>Quan sát cánh quay &amp; nhiệt CPU</span></div>
<div class="err" id="f_er"></div>
</div>
</div>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<script>
let paused=0,dev_sig='',fol=1,sim=0,has_fix=0,sim_ang=0,cur_lat=null,cur_lon=null,cur_acc=15,map_obj=null,dot_mkr=null,acc_cir=null,trk_lin=null,cur_lyr=null,last_la=null,last_lo=null,tm_sim=null,til_err=0,def_la=16.073544,def_lo=108.152648,Trk=[],Lyr={};
function el(id)
{
	return document.getElementById(id);
}
function set_bd(id,txt,cls)
{
	let x=el(id);
	x.textContent=txt;
	x.className='bd '+cls;
}
function fmt_utc(s)
{
	if(!s||s.length<6) return '--';
	return s.slice(0,2)+':'+s.slice(2,4)+':'+s.slice(4,6)+' UTC';
}
function tog()
{
	paused=1-paused;
	el('tbtn').textContent=paused?'Tiếp tục':'Tạm dừng';
}
function upd_ctl()
{
	let b=el('btn_fol'),m=el('m_md'),bs=el('btn_sim');
	b.className=fol?'m_bt on':'m_bt';
	if(sim) m.textContent=fol?'MÔ PHỎNG · Khóa tâm':'MÔ PHỎNG · Tự do';
	else m.textContent=fol?'Khóa tâm: BẬT':'Khóa tâm: TẮT (kéo tay)';
	bs.className=sim?'btn_sm sim':'btn_sm';
	bs.textContent=sim?'Tắt giả lập':'Giả lập';
}
function mk_ico()
{
	return L.divIcon({className:'dot_wp',html:'<div class="dot_cn" id="g_cn" style="display:none"></div><div class="dot_pl"></div><div class="dot_cr"></div>',iconSize:[64,64],iconAnchor:[32,32]});
}
function bind_lr(ly)
{
	ly.on('tileerror',()=>
	{
		++til_err;
		let e=el('mp_er');
		e.textContent='Không tải được ảnh nền lớp này — thử đổi sang lớp khác hoặc kiểm tra mạng';
		e.style.display='block';
	});
	ly.on('tileload',()=>
	{
		if(til_err>0)
		{
			til_err=0;
			el('mp_er').style.display='none';
		}
	});
}
function set_lay(k)
{
	if(!map_obj||!Lyr[k]) return;
	if(cur_lyr) map_obj.removeLayer(cur_lyr);
	til_err=0;
	el('mp_er').style.display='none';
	cur_lyr=Lyr[k];
	cur_lyr.addTo(map_obj);
	for(let x in Lyr)
	el('ly_'+x).className=x===k?'ly_bt on':'ly_bt';
}
function init_map()
{
	if(typeof L==='undefined')
	{
		el('m_co').textContent='Không tải được thư viện bản đồ (cần internet)';
		return;
	}
	try
	{
		map_obj=L.map('map_box',{center:[def_la,def_lo],zoom:17,zoomControl:true});
		L.control.scale({position:'bottomleft',imperial:false,metric:true}).addTo(map_obj);
		Lyr.rd=L.tileLayer('https://mt{s}.google.com/vt/lyrs=m&hl=vi&x={x}&y={y}&z={z}',{maxZoom:20,subdomains:'0123',attribution:'© Google'});
		Lyr.tr=L.tileLayer('https://mt{s}.google.com/vt/lyrs=p&hl=vi&x={x}&y={y}&z={z}',{maxNativeZoom:15,maxZoom:20,subdomains:'0123',attribution:'© Google'});
		Lyr.st=L.tileLayer('https://mt{s}.google.com/vt/lyrs=y&hl=vi&x={x}&y={y}&z={z}',{maxZoom:20,subdomains:'0123',attribution:'© Google'});
		Lyr.os=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'© OpenStreetMap'});
		for(let x in Lyr) bind_lr(Lyr[x]);
		set_lay('rd');
		map_obj.on('dragstart',()=>
		{
			if(fol)
			{
				fol=0;
				upd_ctl();
			}
		});
		setTimeout(()=>
		{
			if(map_obj) map_obj.invalidateSize();
		},300);
		window.addEventListener('resize',()=>
		{
			if(map_obj) map_obj.invalidateSize();
		});
	}
	catch(e)
	{
		el('m_co').textContent='Lỗi bản đồ: '+e;
	}
}
function put_pos(la,lo,ac,cg,sp)
{
	cur_lat=la;
	cur_lon=lo;
	cur_acc=ac||15;
	el('m_co').textContent=la.toFixed(6)+', '+lo.toFixed(6)+' (±'+cur_acc+' m)';
	if(!map_obj) return;
	if(!dot_mkr)
	{
		dot_mkr=L.marker([la,lo],{icon:mk_ico(),interactive:false}).addTo(map_obj);
		acc_cir=L.circle([la,lo],{radius:cur_acc,color:'#1a73e8',weight:1,opacity:0.45,fillColor:'#1a73e8',fillOpacity:0.14,interactive:false}).addTo(map_obj);
		trk_lin=L.polyline(Trk,{color:'#1a73e8',weight:4,opacity:0.8,interactive:false}).addTo(map_obj);
	}
	else
	{
		dot_mkr.setLatLng([la,lo]);
		acc_cir.setLatLng([la,lo]);
		acc_cir.setRadius(cur_acc);
	}
	let cn=el('g_cn');
	if(cn)
	{
		if(cg!==null&&cg!==undefined&&sp>=1)
		{
			cn.style.display='block';
			cn.style.transform='rotate('+cg+'deg)';
		}
		else cn.style.display='none';
	}
	if(last_la===null||Math.abs(la-last_la)>0.00001||Math.abs(lo-last_lo)>0.00001)
	{
		Trk.push([la,lo]);
		if(Trk.length>500) Trk.shift();
		trk_lin.setLatLngs(Trk);
		last_la=la;
		last_lo=lo;
	}
	if(!has_fix)
	{
		has_fix=1;
		map_obj.setView([la,lo],18,{animate:false});
	}
	else if(fol) map_obj.panTo([la,lo],{animate:true,duration:0.25,noMoveStart:true});
}
function tog_fol()
{
	fol=fol?0:1;
	if(fol&&map_obj&&cur_lat!==null&&cur_lon!==null) map_obj.panTo([cur_lat,cur_lon],{animate:true,duration:0.25,noMoveStart:true});
	upd_ctl();
}
function clr_trk()
{
	Trk.length=0;
	last_la=null;
	last_lo=null;
	if(trk_lin) trk_lin.setLatLngs(Trk);
}
function clr_pos()
{
	clr_trk();
	has_fix=0;
	cur_lat=null;
	cur_lon=null;
	if(map_obj)
	{
		if(dot_mkr)
		{
			map_obj.removeLayer(dot_mkr);
			dot_mkr=null;
		}
		if(acc_cir)
		{
			map_obj.removeLayer(acc_cir);
			acc_cir=null;
		}
		if(trk_lin)
		{
			map_obj.removeLayer(trk_lin);
			trk_lin=null;
		}
	}
}
function step_sim()
{
	sim_ang-=0.08;
	let la=+(def_la+0.0006*Math.sin(sim_ang)).toFixed(6);
	let lo=+(def_lo+0.0006*Math.cos(sim_ang)).toFixed(6);
	let dla=-Math.cos(sim_ang),dlo=Math.sin(sim_ang);
	let cg=+((Math.atan2(dlo,dla)*180/Math.PI+360)%360).toFixed(1);
	set_bd('g_st','MÔ PHỎNG','wn');
	el('g_la').textContent=la;
	el('g_lo').textContent=lo;
	el('g_ac').textContent='±8 m (demo)';
	el('g_hd').textContent=cg+'°';
	el('g_sp').textContent='5.4 km/h';
	let lk=el('g_lk');
	lk.href='https://maps.google.com/?q='+la+','+lo;
	lk.style.display='inline-block';
	put_pos(la,lo,8,cg,5.4);
}
function tog_sim()
{
	sim=1-sim;
	if(sim)
	{
		clr_pos();
		fol=1;
		upd_ctl();
		step_sim();
		tm_sim=setInterval(step_sim,500);
	}
	else
	{
		if(tm_sim)
		{
			clearInterval(tm_sim);
			tm_sim=null;
		}
		clr_pos();
		el('m_co').textContent='Chờ GPS fix...';
		upd_ctl();
	}
}
function upd_dev(A)
{
	let key=A.map(x=>x.id).join('|');
	if(key===dev_sig) return;
	let sel=el('s_dv'),cur=sel.value;
	dev_sig=key;
	sel.innerHTML='';
	for(let i=0;i<A.length;++i)
	{
		let o=document.createElement('option');
		o.value=A[i].id;
		o.textContent=A[i].lbl;
		sel.appendChild(o);
	}
	for(let i=0;i<A.length;++i)
	if(A[i].id===cur) sel.value=cur;
}
async function send_spk(act)
{
	try
	{
		await fetch('/spk',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({act:act,dev:el('s_dv').value,txt:el('s_tx').value,vol:el('s_vl').value})});
	}
	catch(e)
	{
		el('s_er').textContent='Lỗi gửi lệnh: '+e;
	}
}
async function upd()
{
	if(paused)
	{
		setTimeout(upd,500);
		return;
	}
	let ac=new AbortController(),tm=setTimeout(()=>ac.abort(),2500);
	try
	{
		let r=await fetch('/api',{signal:ac.signal});
		let D=await r.json();
		let m=D.mpu;
		set_bd('m_st',m.ok?'OK':'ERR',m.ok?'ok':'er');
		el('m_id').textContent=m.adr+' / '+m.who;
		el('m_ac').textContent=m.ax+' , '+m.ay+' , '+m.az;
		el('m_gy').textContent=m.gx+' , '+m.gy+' , '+m.gz;
		el('m_tp').textContent=m.tmp+' °C';
		el('m_in').textContent=m.int+' ('+m.cnt+' xung)';
		el('m_er').textContent=m.err;
		let u=D.ult;
		set_bd('u_st',u.ok?'OK':'ERR',u.ok?'ok':'er');
		el('u_cm').textContent=u.ok?u.cm.toFixed(1)+' cm':'-- cm';
		el('u_br').style.width=(u.ok?Math.min(100,Math.max(0,u.cm/4)):0)+'%';
		el('u_ct').textContent=u.cnt;
		el('u_er').textContent=u.err;
		let g=D.gps;
		el('g_pt').textContent=g.prt||'--';
		el('g_sa').textContent=g.sat;
		el('g_tm').textContent=fmt_utc(g.utc);
		el('g_ct').textContent=g.cnt;
		el('g_rw').textContent=g.raw||'--';
		el('g_er').textContent=g.err;
		if(!sim)
		{
			if(!g.ok) set_bd('g_st','ERR','er');
			else if(g.fix) set_bd('g_st','FIX OK','ok');
			else set_bd('g_st','NO FIX','wn');
			el('g_la').textContent=g.lat===null?'--':g.lat;
			el('g_lo').textContent=g.lon===null?'--':g.lon;
			el('g_ac').textContent=g.acc===null?'--':'±'+g.acc+' m'+(g.hdp===null?'':' ('+g.hdp+')');
			el('g_hd').textContent=g.cog===null?'--':g.cog+'°';
			el('g_al').textContent=g.alt===null?'--':g.alt+' m';
			el('g_sp').textContent=g.spd+' km/h';
			let lk=el('g_lk');
			if(g.fix&&g.lat!==null&&g.lon!==null)
			{
				lk.href='https://maps.google.com/?q='+g.lat+','+g.lon;
				lk.style.display='inline-block';
				put_pos(g.lat,g.lon,g.acc||15,g.cog,g.spd);
			}
			else
			{
				lk.style.display='none';
				if(cur_lat===null) el('m_co').textContent=g.ok?'Chờ GPS fix ('+g.sat+' vệ tinh)...':'Chưa có dữ liệu GPS';
			}
		}
		let s=D.spk,cls='in';
		if(!s.ok) cls='er';
		else if(s.st.startsWith('Đang')) cls='wn';
		else if(s.st.startsWith('Đã')) cls='ok';
		set_bd('s_st',s.st,cls);
		el('s_er').textContent=s.err;
		upd_dev(s.devs||[]);
		let f=D.fan;
		el('f_tp').textContent=f.ok?f.cpu.toFixed(1)+' °C':'-- °C';
		el('f_er').textContent=f.err;
		el('ts').textContent=new Date().toLocaleTimeString('vi-VN');
	}
	catch(e)
	{
		el('ts').textContent='Mất kết nối';
	}
	finally
	{
		clearTimeout(tm);
		setTimeout(upd,500);
	}
}
init_map();
upd_ctl();
upd();
</script>
</body>
</html>'''
def to_i16(hi,lo):
	v=(hi<<8)|lo
	if(v>=32768): v-=65536
	return v
def to_flt(s):
	try: return float(s) if s else None
	except ValueError: return None
def to_deg(raw,dn):
	if(not raw): return None
	dot=raw.find('.')
	if(dot<2): return None
	cut=dot-2
	deg=float(raw[:cut])+float(raw[cut:])/60.0
	if(dn in ('S','W')): deg=-deg
	return round(deg,6)
def chk_nm(ln):
	p=ln.find('*')
	if(p<0): return True
	cs=0
	for i in range(1,p): cs^=ord(ln[i])
	try: return cs==int(ln[p+1:p+3],16)
	except ValueError: return False
def parse_nm(ln):
	global Pts
	ln=ln.strip()
	if(not ln.startswith('$')): return
	if(not chk_nm(ln)): return
	p=ln.find('*')
	if(p>0): ln=ln[:p]
	Pts=ln.split(',')
	tag=Pts[0]
	try:
		if(tag.endswith('GGA') and len(Pts)>=10):
			utc=Pts[1]
			fx=int(Pts[6]) if Pts[6].isdigit() else 0
			sat=int(Pts[7]) if Pts[7].isdigit() else 0
			hdp=to_flt(Pts[8])
			lat=to_deg(Pts[2],Pts[3]) if fx>0 else None
			lon=to_deg(Pts[4],Pts[5]) if fx>0 else None
			alt=float(Pts[9]) if fx>0 and Pts[9] else None
			acc=round(max(2.5,hdp*2.5),1) if fx>0 and hdp is not None else None
			with Lck:
				Gps['fix']=1 if fx>0 else 0
				Gps['sat']=sat
				if(utc): Gps['utc']=utc
				Gps['lat']=lat
				Gps['lon']=lon
				Gps['alt']=alt
				Gps['hdp']=hdp if fx>0 else None
				Gps['acc']=acc
				if(fx==0): Gps['cog']=None
		elif(tag.endswith('RMC') and len(Pts)>=8):
			utc=Pts[1]
			ok=Pts[2]=='A'
			lat=to_deg(Pts[3],Pts[4]) if ok else None
			lon=to_deg(Pts[5],Pts[6]) if ok else None
			spd=round(float(Pts[7])*1.852,2) if ok and Pts[7] else 0.0
			cog=to_flt(Pts[8]) if ok and len(Pts)>=9 else None
			if(cog is not None): cog=round(cog,1)
			with Lck:
				if(utc): Gps['utc']=utc
				if(ok):
					Gps['fix']=1
					Gps['lat']=lat
					Gps['lon']=lon
					Gps['spd']=spd
					Gps['cog']=cog
				else:
					Gps['spd']=0.0
					Gps['cog']=None
	except ValueError: return
def find_prt():
	for p in Prt:
		if(os.path.exists(p)): return p
	return ''
def list_ser():
	return sorted(set(glob.glob('/dev/serial*')+glob.glob('/dev/ttyS*')+glob.glob('/dev/ttyAMA*')))
def gen_wav():
	if(os.path.exists(wav_pth)): return
	sr=44100
	Raw.clear()
	for hz in Tns:
		n=int(sr*0.24)
		for i in range(n):
			env=1.0
			if(i<800): env=i/800.0
			elif(i>n-1600): env=(n-i)/1600.0
			v=int(18000*env*math.sin(2.0*math.pi*hz*i/sr))
			Raw.extend(struct.pack('<h',v))
		Raw.extend(b'\x00\x00'*int(sr*0.05))
	with wave.open(wav_pth,'wb') as wf:
		wf.setnchannels(1)
		wf.setsampwidth(2)
		wf.setframerate(sr)
		wf.writeframes(Raw)
def scan_dev():
	try:
		out=subprocess.check_output(['aplay','-l'],stderr=subprocess.STDOUT,text=True,timeout=4)
		err=''
	except Exception as e:
		out=''
		err='aplay -l: '+str(e)
	with Lck:
		Dev.clear()
		Dev.append({'id':'default','lbl':'Mặc định (default)'})
		for ln in out.splitlines():
			mt=re.match(r'^card\s+(\d+):\s*[^[]*\[([^\]]+)\],\s*device\s+(\d+):\s*[^[]*\[([^\]]+)\]',ln)
			if(mt): Dev.append({'id':'plughw:'+mt.group(1)+','+mt.group(3),'lbl':'Card '+mt.group(1)+': '+mt.group(2).strip()+' ('+mt.group(4).strip()+')'})
		Spk['devs']=Dev
		if(err): Spk['err']=err
def stop_spk():
	global spk_prc,tts_prc,spk_seq
	spk_seq+=1
	for p in (spk_prc,tts_prc):
		if(p is not None and p.poll() is None):
			try: p.terminate()
			except Exception: pass
	spk_prc=None
	tts_prc=None
def set_vol(vol):
	v=max(0,min(100,int(vol)))
	ok=0
	err=''
	wp=shutil.which('wpctl')
	pa=shutil.which('pactl')
	am=shutil.which('amixer')
	if(wp):
		r=subprocess.run([wp,'set-volume','@DEFAULT_AUDIO_SINK@',str(v)+'%'],capture_output=True,text=True,timeout=4)
		if(r.returncode==0): ok=1
		else: err=(r.stderr or '').strip()
	if(not ok and pa):
		r=subprocess.run([pa,'set-sink-volume','@DEFAULT_AUDIO_SINK@',str(v)+'%'],capture_output=True,text=True,timeout=4)
		if(r.returncode==0): ok=1
		else: err=(r.stderr or err).strip()
	if(not ok and am):
		for c in Ctl:
			r=subprocess.run([am,'-q','sset',c,str(v)+'%'],capture_output=True,text=True,timeout=4)
			if(r.returncode==0):
				ok=1
				break
		if(not ok): err='Không chỉnh được mixer (wpctl/pactl/amixer)'
	with Lck:
		Spk['vol']=v
		if(ok):
			Spk['ok']=1
			Spk['st']='Âm lượng '+str(v)+'%'
			Spk['err']=''
		else:
			Spk['ok']=0
			Spk['st']='Lỗi âm lượng'
			Spk['err']=err or 'Chưa có công cụ chỉnh âm lượng'
def play_spk(act,dev,txt):
	global spk_prc,tts_prc,spk_seq
	stop_spk()
	time.sleep(0.05)
	seq=spk_seq
	ok=0
	with Lck:
		for d in Dev:
			if(d['id']==dev): ok=1
		if(not ok): dev='default'
		Spk['ok']=1
		Spk['dev']=dev
		Spk['st']='Đang phát...'
		Spk['err']=''
	try:
		ap=shutil.which('aplay')
		if(act=='tone'):
			if(not ap): raise FileNotFoundError('Chưa cài alsa-utils (aplay)')
			with Lck:
				Cmd.clear()
				Cmd.extend([ap,'-q'])
				if(dev!='default'): Cmd.extend(['-D',dev])
				Cmd.append(wav_pth)
				Arg=tuple(Cmd)
			p1=subprocess.Popen(Arg,stderr=subprocess.PIPE,text=True)
			spk_prc=p1
			_,er=p1.communicate(timeout=15)
			rc=p1.returncode
			if(seq!=spk_seq): return
			with Lck:
				if(rc==0):
					Spk['ok']=1
					Spk['st']='Đã phát beep'
					Spk['err']=''
				else:
					Spk['ok']=0
					Spk['st']='Lỗi phát'
					Spk['err']=(er or '').strip() or ('aplay exit '+str(rc))
		elif(act=='tts'):
			es=shutil.which('espeak-ng') or shutil.which('espeak')
			if(not es): raise FileNotFoundError('Chưa cài espeak-ng (sudo apt install -y espeak-ng alsa-utils)')
			txt=(txt or '').strip()[:200]
			if(not txt): txt='Xin chao, kiem tra loa thanh cong'
			if(ap):
				p0=subprocess.Popen([es,'-v','vi','-s','150','--stdout',txt],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
				tts_prc=p0
				with Lck:
					Cmd.clear()
					Cmd.extend([ap,'-q'])
					if(dev!='default'): Cmd.extend(['-D',dev])
					Arg=tuple(Cmd)
				p1=subprocess.Popen(Arg,stdin=p0.stdout,stderr=subprocess.PIPE,text=True)
				spk_prc=p1
				if(p0.stdout is not None): p0.stdout.close()
				_,er=p1.communicate(timeout=30)
				e0=(p0.stderr.read().decode('utf-8',errors='ignore') if p0.stderr else '').strip()
				if(p0.stderr is not None): p0.stderr.close()
				rc0=p0.wait(timeout=5)
				rc1=p1.returncode
				if(seq!=spk_seq): return
				with Lck:
					if(rc0==0 and rc1==0):
						Spk['ok']=1
						Spk['st']='Đã đọc TTS'
						Spk['err']=''
					else:
						Spk['ok']=0
						Spk['st']='Lỗi TTS'
						Spk['err']=((er or '').strip()+' '+e0).strip() or ('exit '+str(rc0)+'/'+str(rc1))
			else:
				p0=subprocess.Popen([es,'-v','vi','-s','150',txt],stderr=subprocess.PIPE,text=True)
				tts_prc=p0
				_,er=p0.communicate(timeout=30)
				rc0=p0.returncode
				if(seq!=spk_seq): return
				with Lck:
					if(rc0==0):
						Spk['ok']=1
						Spk['st']='Đã đọc TTS'
						Spk['err']=''
					else:
						Spk['ok']=0
						Spk['st']='Lỗi TTS'
						Spk['err']=(er or '').strip() or ('espeak exit '+str(rc0))
	except Exception as e:
		if(seq!=spk_seq): return
		with Lck:
			Spk['ok']=0
			Spk['st']='Lỗi loa'
			Spk['err']=str(e)
	finally:
		if(seq==spk_seq):
			spk_prc=None
			tts_prc=None
def init_mpu():
	global bus,adr
	if(bus is None): bus=SMBus(1)
	for a in (0x68,0x69):
		try:
			w=bus.read_byte_data(a,0x75)
			bus.write_byte_data(a,0x6B,0x00)
			bus.write_byte_data(a,0x19,0x63)
			bus.write_byte_data(a,0x1A,0x03)
			bus.write_byte_data(a,0x1B,0x00)
			bus.write_byte_data(a,0x1C,0x00)
			bus.write_byte_data(a,0x37,0x30)
			bus.write_byte_data(a,0x38,0x01)
			adr=a
			with Lck:
				Mpu['adr']=hex(a)
				Mpu['who']=hex(w)
			return True
		except Exception: continue
	raise OSError('No GY-521 at 0x68/0x69')
def read_mpu():
	global Buf,bus
	try:
		if(bus is None): init_mpu()
		it=GPIO.input(pin_int)
		Buf=bus.read_i2c_block_data(adr,0x3B,14)
		ax=round(to_i16(Buf[0],Buf[1])/16384.0,3)
		ay=round(to_i16(Buf[2],Buf[3])/16384.0,3)
		az=round(to_i16(Buf[4],Buf[5])/16384.0,3)
		tp=round(to_i16(Buf[6],Buf[7])/340.0+36.53,2)
		gx=round(to_i16(Buf[8],Buf[9])/131.0,2)
		gy=round(to_i16(Buf[10],Buf[11])/131.0,2)
		gz=round(to_i16(Buf[12],Buf[13])/131.0,2)
		with Lck:
			Mpu['ok']=1
			Mpu['ax']=ax
			Mpu['ay']=ay
			Mpu['az']=az
			Mpu['tmp']=tp
			Mpu['gx']=gx
			Mpu['gy']=gy
			Mpu['gz']=gz
			Mpu['int']=it
			if(it): Mpu['cnt']+=1
			Mpu['err']=''
	except Exception as e:
		with Lck:
			Mpu['ok']=0
			Mpu['err']=str(e)
		try:
			if(bus is not None): bus.close()
		except Exception: pass
		bus=None
def read_ult():
	try:
		GPIO.output(pin_trg,GPIO.LOW)
		time.sleep(0.000002)
		GPIO.output(pin_trg,GPIO.HIGH)
		time.sleep(0.00001)
		GPIO.output(pin_trg,GPIO.LOW)
		t0=time.perf_counter()
		dl=t0+0.04
		while(GPIO.input(pin_ech)==0):
			t0=time.perf_counter()
			if(t0>dl): raise TimeoutError('Echo wait timeout')
		t1=t0
		dl=t0+0.04
		while(GPIO.input(pin_ech)==1):
			t1=time.perf_counter()
			if(t1>dl): raise TimeoutError('Echo pulse timeout')
		d=round((t1-t0)*17150.0,2)
		if(d<2 or d>400): raise ValueError('Out of range: '+str(d))
		with Lck:
			Ult['ok']=1
			Ult['cm']=d
			Ult['cnt']+=1
			Ult['err']=''
	except Exception as e:
		with Lck:
			Ult['ok']=0
			Ult['err']=str(e)
def read_cpu():
	try:
		with open('/sys/class/thermal/thermal_zone0/temp') as f: tp=round(int(f.read().strip())/1000.0,1)
		with Lck:
			Fan['ok']=1
			Fan['cpu']=tp
			Fan['err']=''
	except Exception as e:
		with Lck:
			Fan['ok']=0
			Fan['err']=str(e)
def gps_run():
	global ser
	while(run):
		try:
			if(ser is None):
				pt=find_prt()
				if(not pt):
					Ava=list_ser()
					txt=', '.join(Ava) if Ava else 'không có'
					raise FileNotFoundError('Thiếu /dev/serial0 (đang có: '+txt+'). Bật Serial HW trong raspi-config và reboot.')
				with Lck: Gps['prt']=pt
				ser=serial.Serial(pt,9600,timeout=1)
			ln=ser.readline().decode('ascii',errors='ignore').strip()
			if(ln):
				with Lck:
					Gps['ok']=1
					Gps['raw']=ln
					Gps['cnt']+=1
					Gps['err']=''
				parse_nm(ln)
		except Exception as e:
			with Lck:
				Gps['ok']=0
				if(not find_prt()): Gps['prt']='--'
				Gps['err']=str(e)
			try:
				if(ser is not None): ser.close()
			except Exception: pass
			ser=None
			time.sleep(1)
def hw_run():
	while(run):
		read_mpu()
		read_ult()
		read_cpu()
		time.sleep(0.2)
@app.route('/api')
def get_api():
	with Lck: s=json.dumps(Out)
	return Response(s,mimetype='application/json')
@app.route('/spk',methods=['POST'])
def spk_api():
	Req=request.get_json(silent=True) or {}
	act=str(Req.get('act',''))
	dev=str(Req.get('dev','default'))
	txt=str(Req.get('txt',''))
	try: vol=int(Req.get('vol',80))
	except Exception: vol=80
	if(act=='scan'): threading.Thread(target=scan_dev,daemon=True).start()
	elif(act=='stop'):
		stop_spk()
		with Lck:
			Spk['ok']=1
			Spk['st']='Đã dừng'
	elif(act=='vol'): threading.Thread(target=set_vol,args=(vol,),daemon=True).start()
	elif(act in ('tone','tts')):
		t=threading.Thread(target=play_spk,args=(act,dev,txt),daemon=True)
		t.start()
	with Lck: s=json.dumps(Spk)
	return Response(s,mimetype='application/json')
@app.route('/')
def home():
	return html
def end_hw():
	global run,ser,bus
	run=False
	stop_spk()
	time.sleep(0.35)
	try:
		if(ser is not None): ser.close()
	except Exception: pass
	try:
		if(bus is not None): bus.close()
	except Exception: pass
	GPIO.cleanup()
if(__name__=='__main__'):
	gen_wav()
	GPIO.setwarnings(False)
	GPIO.setmode(GPIO.BCM)
	GPIO.setup(pin_int,GPIO.IN,pull_up_down=GPIO.PUD_DOWN)
	GPIO.setup(pin_trg,GPIO.OUT,initial=GPIO.LOW)
	GPIO.setup(pin_ech,GPIO.IN,pull_up_down=GPIO.PUD_DOWN)
	time.sleep(0.05)
	atexit.register(end_hw)
	t1=threading.Thread(target=hw_run,daemon=True)
	t2=threading.Thread(target=gps_run,daemon=True)
	t1.start()
	t2.start()
	threading.Thread(target=scan_dev,daemon=True).start()
	app.run(host='0.0.0.0',port=5000,debug=False,use_reloader=False,threaded=True)