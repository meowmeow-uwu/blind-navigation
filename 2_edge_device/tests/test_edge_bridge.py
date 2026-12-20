import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler,HTTPServer
from pathlib import Path
Edge_dir=Path(__file__).resolve().parents[1]
if(str(Edge_dir) not in sys.path): sys.path.insert(0,str(Edge_dir))
from modules.audio.dashboard_audio_client import DashboardAudioClient
from modules.audio.edge_push_client import EdgePushClient
Got_tel=[]
Got_frm=[]
class MockAud:
	def get_telemetry(self):
		return {"emergency":False,"ultrasonic":{"distance_m":1.8}}
	def get_jpeg_frame_with_id(self):
		return 1,b"\xff\xd8\xff\xe0mock\xff\xd9"
class MockHdl(BaseHTTPRequestHandler):
	def log_message(self,_f,*_a):
		return
	def do_POST(self):
		n=int(self.headers.get("Content-Length","0"))
		raw=self.rfile.read(n)
		if(self.path=="/api/edge/telemetry"):
			Got_tel.append((self.headers.get("X-Device-Id"),self.headers.get("X-Device-Token"),json.loads(raw.decode("utf-8"))))
		elif(self.path=="/api/edge/frame"):
			Got_frm.append((self.headers.get("X-Device-Id"),self.headers.get("X-Device-Token"),raw))
		self.send_response(200)
		self.end_headers()
		self.wfile.write(b'{"ok":true}')
def test_ws_parse_tls_and_tok():
	cli=DashboardAudioClient("https://hub.example.com/app",MockAud(),device_id="Pi-09",device_token="sec123")
	host,port,path,tls=cli._parse_target()
	assert host=="hub.example.com"
	assert port==443
	assert tls is True
	assert "device_id=Pi-09" in path
	assert "token=sec123" in path
def test_edge_push_client():
	Got_tel.clear()
	Got_frm.clear()
	srv=HTTPServer(("127.0.0.1",0),MockHdl)
	port=srv.server_address[1]
	thr=threading.Thread(target=srv.serve_forever,daemon=True)
	thr.start()
	cli=EdgePushClient(f"http://127.0.0.1:{port}",MockAud(),dev_id="Pi-01",dev_tok="tok-x",tel_sec=0.1,frm_sec=0.08)
	cli.start()
	try:
		t0=time.time()
		while((not Got_tel or not Got_frm) and time.time()-t0<2.5):
			time.sleep(0.05)
	finally:
		cli.stop()
		srv.shutdown()
		srv.server_close()
	assert len(Got_tel)>=1
	assert Got_tel[0][0]=="Pi-01"
	assert Got_tel[0][1]=="tok-x"
	assert Got_tel[0][2]["device_id"]=="Pi-01"
	assert len(Got_frm)==1
	assert Got_frm[0][2][:2]==b"\xff\xd8"
