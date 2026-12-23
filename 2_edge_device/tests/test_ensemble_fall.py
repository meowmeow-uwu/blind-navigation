import math
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from modules.safety.ensemble_fall_detector import EnsembleFallDetector,load_rot
from modules.safety.fall_detector import FallDetector,STATE_COUNTDOWN_SOS,STATE_NORMAL,STATE_SOS_TRIGGERED
from modules.sensors.mpu6050_driver import MPU6050Driver
def _mk_raw(kind,Rot):
	T=np.linspace(0.0,2.56,128)
	Acc=np.zeros((128,3),dtype=np.float32)
	Gyr=np.zeros((128,3),dtype=np.float32)
	Acc[:,1]=1.0
	if kind=="walk":
		Acc[:,1]=1.0+(2.5/9.80665)*np.sin(2*np.pi*1.8*T)
		Acc[:,0]=(1.2/9.80665)*np.sin(2*np.pi*0.9*T)
		Gyr[:,0]=20.0*np.sin(2*np.pi*1.8*T)
	elif kind=="fall":
		Acc[55:65,1]=0.5/9.80665
		Acc[65:73,1]=32.0/9.80665
		Acc[65:73,2]=-12.0/9.80665
		Gyr[65:73,0]=257.8
		Gyr[65:73,1]=114.6
		Acc[73:,1]=0.2/9.80665
		Acc[73:,2]=1.0
	return np.concatenate([Acc.dot(Rot),Gyr.dot(Rot)],axis=1)
def test_load_and_rot():
	Det=EnsembleFallDetector(thr=0.55,hit_n=2)
	assert Det.ok is True
	assert Det.scl_ok is True
	assert Det.axs_ok is True
	assert abs(float(np.linalg.det(Det.Rot))-1.0)<1e-3
	assert np.allclose(Det.Rot.T@Det.Rot,np.eye(3),atol=1e-3)
	st=Det.get_status()
	assert st["window_size"]==128
	assert st["available"] is True
def test_exact_match():
	import torch
	Ref_p=Path(r"C:\Users\khiem_ssxdm6v\.gemini\antigravity\brain\fd74af72-c038-46d7-bbd4-9f78774d6f13\scratch\PBL5_test")
	if not Ref_p.exists(): return
	sys.path.insert(0,str(Ref_p))
	from src.architecture import build_model
	Det=EnsembleFallDetector()
	Ck=torch.load(str(Det.mdl_p),map_location="cpu",weights_only=False)
	Ref=build_model(Ck["config"])
	Ref.load_state_dict(Ck["model_state_dict"])
	Ref.eval()
	Rng=np.random.default_rng(7)
	X=torch.from_numpy(Rng.standard_normal((4,128,9)).astype(np.float32))
	with torch.no_grad():
		p1=Det.mdl(X).numpy()
		p2=Ref(X).numpy()
	assert np.max(np.abs(p1-p2))<1e-6
def test_infer_raw():
	Rot,ok=load_rot("")
	assert ok is True
	Det=EnsembleFallDetector(thr=0.55,hit_n=2)
	ps,_=Det.infer(_mk_raw("stand",Rot))
	pw,_=Det.infer(_mk_raw("walk",Rot))
	pf,_=Det.infer(_mk_raw("fall",Rot))
	assert ps<0.35,ps
	assert pw<0.45,pw
	assert pf>=0.55,pf
def test_buf_trigger():
	Rot,_=load_rot("")
	Evs=[]
	Det=EnsembleFallDetector(thr=0.60,hit_n=2,cld_s=10.0,on_fl=lambda p,i:Evs.append((p,i)))
	Raw=_mk_raw("fall",Rot)
	t=10.0
	for r in Raw:
		Det.push(*r,now=t)
		t+=0.02
	p1=Det.step(now=10.0)
	assert p1 is not None and 0.60<=p1<0.75
	assert len(Evs)==0
	p2=Det.step(now=10.5)
	assert p2 is not None and len(Evs)==1
	Det.step(now=11.0)
	assert len(Evs)==1
	St=Det.get_status()
	assert St["recent_max_prob"]>=0.60
	assert St["sample_hz"]>40.0
	assert St["spike_threshold"]==0.75
def test_spike_bypass():
	Rot,_=load_rot("")
	Evs=[]
	Det=EnsembleFallDetector(thr=0.50,hit_n=2,cld_s=10.0,on_fl=lambda p,i:Evs.append((p,i)))
	Raw=_mk_raw("fall",Rot)
	for r in Raw:
		Det.push(*r)
	p1=Det.step(now=20.0)
	assert p1 is not None and p1>=0.65
	assert len(Evs)==1
def test_missing_fb():
	Det=EnsembleFallDetector(mdl_p="missing_model.pt",scl_p="missing_scaler.json")
	assert Det.ok is False
	assert Det.step() is None
def test_ml_fsm():
	Fd=FallDetector()
	assert Fd.trigger_ml_fall(0.88,now=1.0,impact_g=3.1) is True
	assert Fd.state==STATE_COUNTDOWN_SOS
	assert Fd.last_trigger_source=="ml"
	assert Fd.update(1.0,150.0,0.0,0.0,gz_dps=150.0,now=1.1)==STATE_COUNTDOWN_SOS
	assert Fd.update(1.0,160.0,0.0,0.0,gz_dps=-160.0,now=1.3)==STATE_COUNTDOWN_SOS
	assert Fd.update(1.0,155.0,0.0,0.0,gz_dps=155.0,now=1.5)==STATE_COUNTDOWN_SOS
	assert Fd.cancel(reason="gpio_button") is True
	assert Fd.state==STATE_NORMAL
	assert Fd.last_cancel_reason=="gpio_button"
	assert Fd.trigger_ml_fall(0.90,now=5.0,impact_g=2.9) is True
	assert Fd.tick(now=15.5)==STATE_SOS_TRIGGERED
def test_mpu_rot():
	Rot,_=load_rot("")
	Drv=MPU6050Driver(allow_simulation=True,rot_matrix=Rot.tolist())
	Up=Rot.T.dot(np.array([0.0,1.0,0.0]))
	t=10.0
	for _ in range(100):
		s=Drv.inject_sample(float(Up[0]),float(Up[1]),float(Up[2]),now_mono=t)
		t+=0.02
	assert abs(s.pitch_deg)<2.0 and abs(s.roll_deg)<2.0
	th=math.radians(45.0)
	Tl=Rot.T.dot(np.array([0.0,math.cos(th),-math.sin(th)]))
	for _ in range(120):
		s2=Drv.inject_sample(float(Tl[0]),float(Tl[1]),float(Tl[2]),now_mono=t)
		t+=0.02
	assert abs(s2.pitch_deg+45.0)<3.0
	assert abs(s2.roll_deg)<2.0
	Drv2=MPU6050Driver(allow_simulation=True,rot_matrix=Rot.tolist())
	t0=20.0
	Drv2.inject_sample(float(Up[0]),float(Up[1]),float(Up[2]),now_mono=t0)
	Gy=Rot.T.dot(np.array([50.0,0.0,0.0]))
	s3=Drv2.inject_sample(float(Up[0]),float(Up[1]),float(Up[2]),gx=float(Gy[0]),gy=float(Gy[1]),gz=float(Gy[2]),now_mono=t0+0.02)
	assert s3.pitch_deg<0.0
def test_cal_axis():
	class FakeBus:
		def read_i2c_block_data(self,ad,rg,ln):
			Raw=[int(round(1.043*4096)),int(round(0.006*4096)),int(round(-0.029*4096)),0,int(round(-3.4*65.5)),int(round(1.2*65.5)),int(round(-0.4*65.5))]
			Out=[]
			for v in Raw:
				u=v&0xFFFF
				Out.append((u>>8)&0xFF)
				Out.append(u&0xFF)
			return Out
	Drv=MPU6050Driver(calibrate_seconds=0.25)
	Drv._bus=FakeBus()
	assert Drv.calibrate(0.25) is True
	assert abs(Drv._accel_bias[0]-0.043)<0.005
	assert abs(Drv._accel_bias[1]-0.006)<0.005
	assert abs(Drv._accel_bias[2]+0.029)<0.005
	assert abs(Drv._gyro_bias[0]+3.4)<0.05
def test_cal_clamp():
	class TiltBus:
		def read_i2c_block_data(self,ad,rg,ln):
			Raw=[int(round(0.60*4096)),int(round(0.0*4096)),int(round(0.80*4096)),0,0,0,0]
			Out=[]
			for v in Raw:
				u=v&0xFFFF
				Out.append((u>>8)&0xFF)
				Out.append(u&0xFF)
			return Out
	Drv=MPU6050Driver(calibrate_seconds=0.25)
	Drv._bus=TiltBus()
	assert Drv.calibrate(0.25) is True
	assert abs(Drv._accel_bias[0]-0.15)<1e-6
	assert abs(Drv._accel_bias[2]+0.15)<1e-6
