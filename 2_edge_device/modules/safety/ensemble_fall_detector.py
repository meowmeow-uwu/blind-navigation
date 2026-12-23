from collections import deque
import json
import math
from pathlib import Path
import threading
import time
import numpy as np
try:
	from scipy.signal import butter,filtfilt
	has_sp=True
except Exception:
	butter=None
	filtfilt=None
	has_sp=False
try:
	import torch
	import torch.nn as nn
	has_pt=True
except Exception:
	torch=None
	nn=None
	has_pt=False
G_MS=9.80665
D_RAD=math.pi/180.0
DEF_DIR=Path(__file__).resolve().parent/"models"
DEF_MDL=DEF_DIR/"ensemble.pt"
DEF_SCL=DEF_DIR/"scaler_global.json"
DEF_AXS=DEF_DIR/"mpu_axis.json"
def _mk_net(Cfg):
	class StkLstm(nn.Module):
		def __init__(self,in_s=6,hid_s=64,num_l=2,drp=0.1,bid=True,num_c=1):
			super().__init__()
			self.lstm=nn.LSTM(input_size=in_s,hidden_size=hid_s,num_layers=num_l,batch_first=True,dropout=drp if num_l>1 else 0,bidirectional=bid)
			nd=2 if bid else 1
			self.fc=nn.Sequential(nn.Dropout(drp),nn.Linear(hid_s*nd,64),nn.ReLU(),nn.Dropout(drp),nn.Linear(64,num_c),nn.Sigmoid())
		def forward(self,x):
			_,(hn,_)=self.lstm(x)
			o=torch.cat((hn[-2,:,:],hn[-1,:,:]),dim=1) if self.lstm.bidirectional else hn[-1,:,:]
			return self.fc(o).squeeze(-1)
	class MbLstm(nn.Module):
		def __init__(self,hid_s=64,num_l=2,drp=0.1,bid=True,num_c=1):
			super().__init__()
			nd=2 if bid else 1
			self.acc_lstm=nn.LSTM(input_size=3,hidden_size=hid_s,num_layers=num_l,batch_first=True,dropout=drp if num_l>1 else 0,bidirectional=bid)
			self.gyro_lstm=nn.LSTM(input_size=3,hidden_size=hid_s,num_layers=num_l,batch_first=True,dropout=drp if num_l>1 else 0,bidirectional=bid)
			self.fc=nn.Sequential(nn.Linear(hid_s*nd*2,64),nn.ReLU(),nn.Dropout(drp),nn.Linear(64,32),nn.ReLU(),nn.Dropout(drp),nn.Linear(32,num_c),nn.Sigmoid())
		def forward(self,x):
			ax=x[:,:,0:3]
			gx=x[:,:,3:6]
			mk=torch.ones(x.shape[0],1,device=x.device)
			_,(ha,_)=self.acc_lstm(ax)
			fa=torch.cat([ha[-2],ha[-1]],dim=1) if self.acc_lstm.bidirectional else ha[-1]
			_,(hg,_)=self.gyro_lstm(gx)
			fg=(torch.cat([hg[-2],hg[-1]],dim=1) if self.gyro_lstm.bidirectional else hg[-1])*mk
			return self.fc(torch.cat([fa,fg],dim=1)).squeeze(-1)
	class Cnn1d(nn.Module):
		def __init__(self,in_s=9,hid_s=64,drp=0.1,num_c=1):
			super().__init__()
			self.conv1=nn.Conv1d(in_s,hid_s,kernel_size=3,padding=1)
			self.relu1=nn.ReLU()
			self.pool1=nn.MaxPool1d(2)
			self.conv2=nn.Conv1d(hid_s,hid_s*2,kernel_size=3,padding=1)
			self.relu2=nn.ReLU()
			self.pool2=nn.MaxPool1d(2)
			self.fc=nn.Sequential(nn.Dropout(drp),nn.Linear(hid_s*2,64),nn.ReLU(),nn.Dropout(drp),nn.Linear(64,num_c),nn.Sigmoid())
		def forward(self,x):
			x=x.permute(0,2,1)
			x=self.pool1(self.relu1(self.conv1(x)))
			x=self.pool2(self.relu2(self.conv2(x)))
			return self.fc(torch.mean(x,dim=2)).squeeze(-1)
	class GruNet(nn.Module):
		def __init__(self,in_s=9,hid_s=64,num_l=2,drp=0.1,bid=True,num_c=1):
			super().__init__()
			self.gru=nn.GRU(input_size=in_s,hidden_size=hid_s,num_layers=num_l,batch_first=True,dropout=drp if num_l>1 else 0,bidirectional=bid)
			nd=2 if bid else 1
			self.fc=nn.Sequential(nn.Dropout(drp),nn.Linear(hid_s*nd,64),nn.ReLU(),nn.Dropout(drp),nn.Linear(64,num_c),nn.Sigmoid())
		def forward(self,x):
			_,hn=self.gru(x)
			o=torch.cat((hn[-2,:,:],hn[-1,:,:]),dim=1) if self.gru.bidirectional else hn[-1,:,:]
			return self.fc(o).squeeze(-1)
	class EnsNet(nn.Module):
		def __init__(self,num_m=9,in_s=9,hid_s=64,num_l=2,drp=0.1,bid=True,num_c=1):
			super().__init__()
			self.base_models=nn.ModuleList()
			for i in range(num_m):
				if i%3==0: self.base_models.append(Cnn1d(in_s,hid_s,drp,num_c))
				elif i%3==1: self.base_models.append(GruNet(in_s,hid_s,num_l,drp,bid,num_c))
				elif in_s>=7: self.base_models.append(MbLstm(hid_s,num_l,drp,bid,num_c))
				else: self.base_models.append(StkLstm(in_s,hid_s,num_l,drp,bid,num_c))
			mi=num_m*num_c
			mh=max(num_m*4,16)
			self.meta_classifier=nn.Sequential(nn.Linear(mi,mh),nn.BatchNorm1d(mh),nn.ReLU(),nn.Dropout(0.3),nn.Linear(mh,num_c),nn.Sigmoid())
		def forward(self,x):
			Outs=[m(x).unsqueeze(1) for m in self.base_models]
			return self.meta_classifier(torch.cat(Outs,dim=1)).squeeze(-1)
	Mc=Cfg.get("model",{})
	Ec=Mc.get("ensemble",{})
	Lc=Mc.get("lstm",{})
	return EnsNet(num_m=int(Ec.get("num_models",9)),in_s=int(Mc.get("input_size",9)),hid_s=int(Lc.get("hidden_size",64)),num_l=int(Lc.get("num_layers",2)),drp=float(Lc.get("dropout",0.1)),bid=bool(Lc.get("bidirectional",True)),num_c=int(Mc.get("num_classes",1)))
def load_rot(fp):
	p=Path(fp) if fp else DEF_AXS
	if not p.exists(): return np.eye(3,dtype=np.float32),False
	try:
		Data=json.loads(p.read_text(encoding="utf-8"))
		Arr=Data.get("rot_to_pbl5_y") or Data.get("ortho_rot")
		if Arr and len(Arr)==3:
			R=np.array(Arr,dtype=np.float32)
			if R.shape==(3,3): return R,True
	except Exception:
		pass
	return np.eye(3,dtype=np.float32),False
class EnsembleFallDetector:
	def __init__(self,mdl_p="",scl_p="",axs_p="",thr=0.50,hit_n=2,str_s=0.50,cld_s=10.0,win_n=128,fs=50.0,on_fl=None,on_dbg=None):
		self.mdl_p=Path(mdl_p) if mdl_p else DEF_MDL
		self.scl_p=Path(scl_p) if scl_p else DEF_SCL
		self.axs_p=Path(axs_p) if axs_p else DEF_AXS
		self.thr=float(thr)
		self.hit_n=max(1,int(hit_n))
		self.str_s=max(0.20,float(str_s))
		self.cld_s=max(1.0,float(cld_s))
		self.win_n=int(win_n)
		self.fs=float(fs)
		self.cut_hz=20.0
		self.ord_n=4
		self.on_fl=on_fl
		self.on_dbg=on_dbg
		self.mdl=None
		self.Mean=None
		self.Std=None
		self.Rot,self.axs_ok=load_rot(self.axs_p)
		self.b_cf=None
		self.a_cf=None
		self.ok=False
		self.scl_ok=False
		self.msg="Chưa khởi tạo"
		self.Buf=deque(maxlen=self.win_n)
		self.Ts_buf=deque(maxlen=128)
		self.Pk_hist=deque(maxlen=64)
		self.Lck=threading.RLock()
		self.run=False
		self.th=None
		self.lst_p=0.0
		self.max_p=0.0
		self.rec_p=0.0
		self.lst_g=1.0
		self.rec_g=1.0
		self.smp_hz=0.0
		self.inf_ms=0.0
		self.lst_t=0.0
		self.hits=0
		self.lst_tr=0.0
		self._ld_all()
	def _ld_all(self):
		if not has_pt:
			self.msg="Thiếu PyTorch (torch) cho ensemble.pt. Chuyển sang dự phòng FSM."
			return
		if not self.mdl_p.exists():
			self.msg=f"Không tìm thấy model: {self.mdl_p}"
			return
		if not self.scl_p.exists():
			self.msg=f"Không tìm thấy scaler: {self.scl_p}"
			return
		try:
			Sc=json.loads(self.scl_p.read_text(encoding="utf-8"))
			self.Mean=np.array(Sc["mean"],dtype=np.float32)
			self.Std=np.array(Sc["scale"],dtype=np.float32)
			if len(self.Mean)!=9 or len(self.Std)!=9: raise ValueError("Scaler length != 9")
			self.Std=np.where(self.Std<1e-8,1.0,self.Std)
			self.win_n=int(Sc.get("window_size",self.win_n))
			self.fs=float(Sc.get("sampling_rate_hz",self.fs))
			Lf=Sc.get("lowpass_filter",{})
			self.cut_hz=float(Lf.get("cutoff_hz",20.0))
			self.ord_n=int(Lf.get("order",4))
			self.Buf=deque(maxlen=self.win_n)
			self.scl_ok=True
		except Exception as e:
			self.msg=f"Lỗi đọc scaler JSON: {e}"
			return
		if has_sp:
			try:
				self.b_cf,self.a_cf=butter(self.ord_n,self.cut_hz/(0.5*self.fs),btype="low")
			except Exception:
				self.b_cf=None
				self.a_cf=None
		try:
			Ckpt=torch.load(str(self.mdl_p),map_location="cpu",weights_only=False)
			Net=_mk_net(Ckpt.get("config",{}))
			Net.load_state_dict(Ckpt["model_state_dict"])
			Net.eval()
			self.mdl=Net
			self.ok=True
			self.msg=f"Ensemble ready (win={self.win_n}, thr={self.thr:.2f}, axis_ok={self.axs_ok}, scipy={has_sp})"
		except Exception as e:
			self.msg=f"Lỗi nạp ensemble.pt: {e}"
	def start(self):
		if self.run or not self.ok: return
		self.run=True
		self.th=threading.Thread(target=self._lp,name="FallEnsemble",daemon=True)
		self.th.start()
	def stop(self):
		self.run=False
		if self.th is not None and self.th.is_alive(): self.th.join(timeout=1.5)
		self.th=None
	def reset(self):
		with self.Lck:
			self.Buf.clear()
			self.Ts_buf.clear()
			self.Pk_hist.clear()
			self.hits=0
			self.lst_p=0.0
			self.rec_p=0.0
			self.rec_g=1.0
	def push(self,ax,ay,az,gx,gy,gz,now=None):
		t=time.monotonic() if now is None else float(now)
		with self.Lck:
			self.Buf.append((float(ax),float(ay),float(az),float(gx),float(gy),float(gz)))
			self.Ts_buf.append(t)
			if len(self.Ts_buf)>=10:
				dt=self.Ts_buf[-1]-self.Ts_buf[0]
				if dt>0.05: self.smp_hz=(len(self.Ts_buf)-1)/dt
	def prep(self,Raw):
		Acc=Raw[:,:3]*G_MS
		Gyr=Raw[:,3:6]*D_RAD
		Acc_r=Acc.dot(self.Rot.T)
		Gyr_r=Gyr.dot(self.Rot.T)
		D=np.concatenate([Acc_r,Gyr_r],axis=1).astype(np.float32)
		if self.b_cf is not None and self.a_cf is not None and len(D)>3*max(len(self.b_cf),len(self.a_cf)):
			D=filtfilt(self.b_cf,self.a_cf,D,axis=0).astype(np.float32)
		Sma=np.sqrt(np.sum(D[:,:3]*D[:,:3],axis=1,keepdims=True))
		Smv=np.sqrt(np.sum(D[:,3:6]*D[:,3:6],axis=1,keepdims=True))
		Jrk=np.diff(Sma[:,0],prepend=Sma[0,0]).reshape(-1,1)
		F9=np.concatenate([D,Sma,Smv,Jrk],axis=1).astype(np.float32)
		return (F9-self.Mean)/self.Std
	def infer(self,Raw):
		if not self.ok: return 0.0,0.0
		t0=time.perf_counter()
		X=self.prep(np.asarray(Raw,dtype=np.float32))
		with torch.no_grad():
			p=float(self.mdl(torch.from_numpy(X).unsqueeze(0)).item())
		ms=(time.perf_counter()-t0)*1000.0
		return p,ms
	def step(self,now=None):
		if not self.ok: return None
		t=time.monotonic() if now is None else float(now)
		with self.Lck:
			if len(self.Buf)<self.win_n: return None
			Raw=np.array(list(self.Buf),dtype=np.float32)
		p,ms=self.infer(Raw)
		Acc_m=np.sqrt(np.sum(Raw[:,:3]*Raw[:,:3],axis=1))
		pk_g=float(np.max(Acc_m))
		spk_t=min(0.90,self.thr+0.15)
		fire=False
		dbg=False
		hz=0.0
		with self.Lck:
			self.lst_p=p
			self.max_p=max(self.max_p,p)
			self.lst_g=pk_g
			self.inf_ms=ms
			self.lst_t=time.time()
			self.Pk_hist.append((t,p,pk_g))
			while self.Pk_hist and t-self.Pk_hist[0][0]>10.0:
				self.Pk_hist.popleft()
			self.rec_p=max(x[1] for x in self.Pk_hist)
			self.rec_g=max(x[2] for x in self.Pk_hist)
			hz=self.smp_hz
			if p>=self.thr: self.hits+=1
			else: self.hits=0
			if (self.hits>=self.hit_n or p>=spk_t) and (t-self.lst_tr>=self.cld_s):
				self.lst_tr=t
				self.hits=0
				fire=True
			elif p>=max(0.35,self.thr-0.15):
				dbg=True
		if fire and self.on_fl is not None:
			try:
				self.on_fl(p,{"prob":round(p,4),"impact_g":round(pk_g,2),"infer_ms":round(ms,1),"sample_hz":round(hz,1),"source":"ml"})
			except Exception:
				pass
		elif dbg and self.on_dbg is not None:
			try:
				self.on_dbg(p,{"prob":round(p,4),"impact_g":round(pk_g,2),"infer_ms":round(ms,1),"sample_hz":round(hz,1),"hits":self.hits,"thr":round(self.thr,2)})
			except Exception:
				pass
		return p
	def _lp(self):
		while self.run:
			t0=time.perf_counter()
			try:
				self.step()
			except Exception as e:
				self.msg=f"Lỗi suy luận ensemble: {e}"
			el=time.perf_counter()-t0
			time.sleep(max(0.05,self.str_s-el))
	def get_status(self):
		with self.Lck:
			bl=len(self.Buf)
			return {"available":self.ok,"running":self.run,"scaler_loaded":self.scl_ok,"axis_loaded":self.axs_ok,"has_torch":has_pt,"has_scipy":has_sp,"buffer_len":bl,"window_size":self.win_n,"ready":self.ok and bl>=self.win_n,"last_prob":round(self.lst_p,4),"max_prob":round(self.max_p,4),"recent_max_prob":round(self.rec_p,4),"last_peak_g":round(self.lst_g,2),"recent_peak_g":round(self.rec_g,2),"sample_hz":round(self.smp_hz,1),"infer_ms":round(self.inf_ms,1),"threshold":round(self.thr,2),"spike_threshold":round(min(0.90,self.thr+0.15),2),"consec_hits":self.hit_n,"cur_hits":self.hits,"stride_s":round(self.str_s,2),"last_ts":self.lst_t,"message":self.msg}
