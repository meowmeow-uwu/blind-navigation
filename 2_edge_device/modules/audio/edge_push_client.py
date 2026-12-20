import json
import ssl
import threading
import time
import urllib.request
def _norm_url(raw:str)->str:
	u=(raw or "").strip().rstrip("/")
	if(not u): return ""
	if(u.startswith("ws://")): return "http://"+u[5:]
	if(u.startswith("wss://")): return "https://"+u[6:]
	if(not u.startswith(("http://","https://"))): return "http://"+u
	return u
class EdgePushClient:
	def __init__(self,base_url:str,audio_mgr,dev_id:str="BlindNav-Pi4-01",dev_tok:str="",tel_sec:float=0.25,frm_sec:float=0.15):
		self.base_url=_norm_url(base_url)
		self.audio_mgr=audio_mgr
		self.dev_id=(dev_id or "BlindNav-Pi4-01").strip()
		self.dev_tok=(dev_tok or "").strip()
		self.tel_sec=max(0.1,float(tel_sec))
		self.frm_sec=max(0.08,float(frm_sec))
		self.run_flg=False
		self.tel_thr=None
		self.frm_thr=None
		self.ssl_ctx=ssl.create_default_context()
		self.ok_tel=False
		self.ok_frm=False
		self.las_fid=-1
	def start(self):
		if(not self.base_url or self.run_flg): return
		self.run_flg=True
		self.tel_thr=threading.Thread(target=self._loop_tel,name="EdgePushTel",daemon=True)
		self.frm_thr=threading.Thread(target=self._loop_frm,name="EdgePushFrm",daemon=True)
		self.tel_thr.start()
		self.frm_thr.start()
	def stop(self):
		self.run_flg=False
		if(self.tel_thr and self.tel_thr.is_alive()): self.tel_thr.join(timeout=1.0)
		if(self.frm_thr and self.frm_thr.is_alive()): self.frm_thr.join(timeout=1.0)
	def _mk_hdr(self,ctype:str)->dict:
		Hdr={"Content-Type":ctype,"X-Device-Id":self.dev_id}
		if(self.dev_tok): Hdr["X-Device-Token"]=self.dev_tok
		return Hdr
	def _post_raw(self,path:str,body:bytes,ctype:str,tout:float=2.0)->bool:
		url=f"{self.base_url}{path}"
		req=urllib.request.Request(url,data=body,headers=self._mk_hdr(ctype),method="POST")
		try:
			ctx=self.ssl_ctx if url.startswith("https://") else None
			with urllib.request.urlopen(req,timeout=tout,context=ctx) as res:
				return 200<=res.status<300
		except Exception:
			return False
	def _loop_tel(self):
		bck=self.tel_sec
		while(self.run_flg):
			pay=self.audio_mgr.get_telemetry()
			if(pay):
				pay["device_id"]=self.dev_id
				raw=json.dumps(pay,ensure_ascii=False).encode("utf-8")
				ok=self._post_raw("/api/edge/telemetry",raw,"application/json",tout=2.0)
				if(ok and not self.ok_tel):
					print(f"[EDGE PUSH] Telemetry connected: {self.base_url}/api/edge/telemetry")
					bck=self.tel_sec
				elif(not ok and self.ok_tel):
					print("[EDGE PUSH] Telemetry lost, retrying...")
				self.ok_tel=ok
				bck=self.tel_sec if ok else min(3.0,bck*1.5)
			time.sleep(bck)
	def _loop_frm(self):
		bck=self.frm_sec
		while(self.run_flg):
			fid,jpg=self.audio_mgr.get_jpeg_frame_with_id()
			if(jpg and fid!=self.las_fid):
				ok=self._post_raw("/api/edge/frame",jpg,"image/jpeg",tout=2.5)
				if(ok):
					if(not self.ok_frm): print(f"[EDGE PUSH] Video frame connected: {self.base_url}/api/edge/frame")
					self.las_fid=fid
					bck=self.frm_sec
				else:
					if(self.ok_frm): print("[EDGE PUSH] Video frame push lost, retrying...")
					bck=min(3.0,bck*1.5)
				self.ok_frm=ok
			time.sleep(bck)
