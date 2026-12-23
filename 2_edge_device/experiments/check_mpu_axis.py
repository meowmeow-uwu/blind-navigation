import argparse
import json
import math
import sys
import time
import numpy as np
try:
	from smbus2 import SMBus
except ImportError:
	print("ERR: missing smbus2. Run: pip install smbus2")
	sys.exit(1)
try:
	import RPi.GPIO as GPIO
	has_gp=True
except (ImportError,RuntimeError):
	GPIO=None
	has_gp=False
G_MS=9.80665
D_RAD=math.pi/180.0
R_PWR=0x6B
R_DIV=0x19
R_CFG=0x1A
R_GYR=0x1B
R_ACC=0x1C
R_INT=0x38
R_OUT=0x3B
R_WHO=0x75
SC_A=4096.0
SC_G=65.5
Names=["X","Y","Z"]
Addrs=[0x68,0x69]
Ids={0x68,0x70,0x71,0x72,0x73,0x98}
def to_i16(m,l):
	v=(m<<8)|l
	return v-65536 if v>=0x8000 else v
def rd_imu(bus,ad):
	Buf=bus.read_i2c_block_data(ad,R_OUT,14)
	ax=to_i16(Buf[0],Buf[1])/SC_A
	ay=to_i16(Buf[2],Buf[3])/SC_A
	az=to_i16(Buf[4],Buf[5])/SC_A
	gx=to_i16(Buf[8],Buf[9])/SC_G
	gy=to_i16(Buf[10],Buf[11])/SC_G
	gz=to_i16(Buf[12],Buf[13])/SC_G
	return ax,ay,az,gx,gy,gz
def ini_mpu(bn,ad,hz):
	bus=SMBus(bn)
	ok=False
	for c_ad in ([ad]+[x for x in Addrs if x!=ad]):
		try:
			who=bus.read_byte_data(c_ad,R_WHO)
			ad=c_ad
			ok=True
			break
		except Exception:
			pass
	if not ok:
		bus.close()
		raise RuntimeError(f"MPU-6050 not found on I2C-{bn} (tried 0x68, 0x69)")
	if who not in Ids: print(f"WARN: unexpected WHO_AM_I=0x{who:02x}")
	bus.write_byte_data(ad,R_PWR,0x00)
	time.sleep(0.05)
	bus.write_byte_data(ad,R_CFG,0x03)
	div=max(0,min(255,int(1000/hz)-1))
	bus.write_byte_data(ad,R_DIV,div)
	bus.write_byte_data(ad,R_ACC,0x10)
	bus.write_byte_data(ad,R_GYR,0x08)
	bus.write_byte_data(ad,0x37,0x30)
	bus.write_byte_data(ad,R_INT,0x01)
	rd_imu(bus,ad)
	return bus,ad,who
def get_ax(Vec):
	idx=int(np.argmax(np.abs(Vec)))
	sgn="+" if Vec[idx]>=0 else "-"
	nm=float(np.linalg.norm(Vec))
	pct=(abs(float(Vec[idx]))/nm*100.0) if nm>1e-6 else 0.0
	return f"{sgn}{Names[idx]}",idx,pct
def get_rot(Src,Tgt):
	sn=float(np.linalg.norm(Src))
	tn=float(np.linalg.norm(Tgt))
	if sn<1e-6 or tn<1e-6: return np.eye(3,dtype=float)
	A=Src/sn
	B=Tgt/tn
	c=float(np.dot(A,B))
	if c>0.9999: return np.eye(3,dtype=float)
	if c<-0.9999:
		Ref=np.array([1.0,0.0,0.0]) if abs(A[0])<0.9 else np.array([0.0,1.0,0.0])
		Ax=np.cross(A,Ref)
		Ax=Ax/np.linalg.norm(Ax)
		return 2.0*np.outer(Ax,Ax)-np.eye(3)
	V=np.cross(A,B)
	s=float(np.linalg.norm(V))
	Kmat=np.array([[0.0,-V[2],V[1]],[V[2],0.0,-V[0]],[-V[1],V[0],0.0]])
	return np.eye(3)+Kmat+Kmat.dot(Kmat)*((1.0-c)/(s*s))
def get_bas(Up,Fwd):
	un=float(np.linalg.norm(Up))
	if un<1e-6: return np.eye(3,dtype=float),False
	Uy=Up/un
	Fp=-(Fwd-float(np.dot(Fwd,Uy))*Uy)
	fn=float(np.linalg.norm(Fp))
	if fn<0.15: return get_rot(Up,np.array([0.0,1.0,0.0])),False
	Uz=Fp/fn
	Ux=np.cross(Uy,Uz)
	Ux=Ux/np.linalg.norm(Ux)
	return np.vstack([Ux,Uy,Uz]),True
def get_map(Vec):
	idx=int(np.argmax(np.abs(Vec)))
	sg=1 if Vec[idx]>=0 else -1
	if idx==0 and sg==1: return np.array([[0.0,-1.0,0.0],[1.0,0.0,0.0],[0.0,0.0,1.0]]),"(-y,+x,+z)"
	if idx==0 and sg==-1: return np.array([[0.0,1.0,0.0],[-1.0,0.0,0.0],[0.0,0.0,1.0]]),"(+y,-x,+z)"
	if idx==1 and sg==1: return np.eye(3),"(+x,+y,+z)"
	if idx==1 and sg==-1: return np.array([[-1.0,0.0,0.0],[0.0,-1.0,0.0],[0.0,0.0,1.0]]),"(-x,-y,+z)"
	if idx==2 and sg==1: return np.array([[1.0,0.0,0.0],[0.0,0.0,1.0],[0.0,-1.0,0.0]]),"(+x,+z,-y)"
	return np.array([[1.0,0.0,0.0],[0.0,0.0,-1.0],[0.0,1.0,0.0]]),"(+x,-z,+y)"
def cal_imu(bus,ad,sec,hz,pin):
	iv=1.0/hz
	t0=time.monotonic()
	Sum_a=np.zeros(3,dtype=float)
	Sum_g=np.zeros(3,dtype=float)
	cnt=0
	ih=0
	while time.monotonic()-t0<sec:
		c_t=time.perf_counter()
		if has_gp and pin>=0 and GPIO.input(pin): ih+=1
		ax,ay,az,gx,gy,gz=rd_imu(bus,ad)
		Sum_a+=np.array([ax,ay,az])
		Sum_g+=np.array([gx,gy,gz])
		cnt+=1
		time.sleep(max(0.001,iv-(time.perf_counter()-c_t)))
	return Sum_a/max(cnt,1),Sum_g/max(cnt,1),cnt,ih
def put_js(fp,Data):
	with open(fp,"w",encoding="utf-8") as f:
		json.dump(Data,f,indent=2,ensure_ascii=False)
def run_mon(bus,ad,hz,Avg_g,Rot):
	iv=1.0/hz
	lp_t=0.0
	Pk_a=np.zeros(3,dtype=float)
	Pk_g=np.zeros(3,dtype=float)
	print("LIVE: move/tilt/rotate sensor (Ctrl+C to stop)")
	print("ax(g) ay(g) az(g) | |a|(g) | up_ax | pbl5_X pbl5_Y pbl5_Z(m/s2) | gx gy gz(dps) | pk_gyr")
	try:
		while True:
			c_t=time.perf_counter()
			ax,ay,az,gx,gy,gz=rd_imu(bus,ad)
			gx-=float(Avg_g[0])
			gy-=float(Avg_g[1])
			gz-=float(Avg_g[2])
			Acc=np.array([ax,ay,az],dtype=float)
			Gyr=np.array([gx,gy,gz],dtype=float)
			for i in range(3):
				if abs(Acc[i])>Pk_a[i]: Pk_a[i]=abs(Acc[i])
			for i in range(3):
				if abs(Gyr[i])>Pk_g[i]: Pk_g[i]=abs(Gyr[i])
			nm=float(np.linalg.norm(Acc))
			if c_t-lp_t>=0.10:
				lp_t=c_t
				up_a,_,pct=get_ax(Acc)
				Map_v=Rot.dot(Acc*G_MS)
				pk_s,_,_=get_ax(Gyr)
				print(f"{ax:+6.2f} {ay:+6.2f} {az:+6.2f} | {nm:5.2f} | {up_a:>2s} {pct:3.0f}% | {Map_v[0]:+6.2f} {Map_v[1]:+6.2f} {Map_v[2]:+6.2f} | {gx:+6.1f} {gy:+6.1f} {gz:+6.1f} | {pk_s}")
			time.sleep(max(0.001,iv-(time.perf_counter()-c_t)))
	except KeyboardInterrupt:
		print(f"\nPEAK_ACC_G={[round(float(x),3) for x in Pk_a]} max_axis={Names[int(np.argmax(Pk_a))]}")
		print(f"PEAK_GYR_DPS={[round(float(x),1) for x in Pk_g]} max_axis={Names[int(np.argmax(Pk_g))]}")
def get_arg():
	Ap=argparse.ArgumentParser()
	Ap.add_argument("--bus",type=int,default=1)
	Ap.add_argument("--addr",type=lambda x:int(x,0),default=0x68)
	Ap.add_argument("--int-pin",type=int,default=4)
	Ap.add_argument("--rate",type=int,default=50)
	Ap.add_argument("--calib",type=float,default=2.0)
	Ap.add_argument("--full",action="store_true")
	Ap.add_argument("--once",action="store_true")
	Ap.add_argument("--save",type=str,default="mpu_axis.json")
	return Ap.parse_args()
def main():
	Arg=get_arg()
	hz=max(10,min(500,int(Arg.rate)))
	ad=Arg.addr
	print("PINOUT: VCC->3.3V(Pin1) GND->GND(Pin6) SDA->GPIO2(Pin3) SCL->GPIO3(Pin5) INT->GPIO4(Pin7)")
	if has_gp and Arg.int_pin>=0:
		GPIO.setwarnings(False)
		GPIO.setmode(GPIO.BCM)
		GPIO.setup(Arg.int_pin,GPIO.IN,pull_up_down=GPIO.PUD_DOWN)
	bus=None
	try:
		bus,ad,who=ini_mpu(Arg.bus,Arg.addr,hz)
		print(f"OK: I2C-{Arg.bus} addr=0x{ad:02x} WHO_AM_I=0x{who:02x} known={who in Ids} rate={hz}Hz")
		print(f"STEP1: hold upright/still for {Arg.calib:.1f}s...")
		Avg_a,Avg_g,cnt,ih=cal_imu(bus,ad,Arg.calib,hz,Arg.int_pin)
		up_a,idx,pct=get_ax(Avg_a)
		Rot=get_rot(Avg_a,np.array([0.0,1.0,0.0]))
		has_y=False
		fwd_a=""
		if Arg.full:
			input("STEP2: lean/tilt FORWARD 30-45 deg, hold still, then press Enter...")
			Fwd_a,_,_,_=cal_imu(bus,ad,Arg.calib,hz,Arg.int_pin)
			Rot,has_y=get_bas(Avg_a,Fwd_a)
			fwd_a,_,_=get_ax(-(Fwd_a-float(np.dot(Fwd_a,Avg_a/max(np.linalg.norm(Avg_a),1e-6)))*(Avg_a/max(np.linalg.norm(Avg_a),1e-6))))
			print(f"FWD_AXIS={fwd_a} full_3d_ok={has_y} (+Y=UP,+Z=FWD,+X=LEFT)")
		Map_r,m_str=get_map(Avg_a)
		pt=math.degrees(math.atan2(float(Avg_a[0]),max(1e-6,math.hypot(float(Avg_a[1]),float(Avg_a[2])))))
		rl=math.degrees(math.atan2(float(Avg_a[1]),max(1e-6,math.hypot(float(Avg_a[0]),float(Avg_a[2])))))
		print(f"SAMPLES={cnt} INT_GPIO{Arg.int_pin}_HIGH={ih}")
		print(f"AVG_ACC_G={[round(float(x),4) for x in Avg_a]} |a|={float(np.linalg.norm(Avg_a)):.4f}g")
		print(f"AVG_ACC_MS2={[round(float(x*G_MS),3) for x in Avg_a]}")
		print(f"AVG_GYR_DPS={[round(float(x),3) for x in Avg_g]}")
		print(f"DOM_UP_AXIS={up_a} ({pct:.1f}%) PITCH={pt:.1f}deg ROLL={rl:.1f}deg")
		print(f"ORTHO_MAP_TO_PBL5_Y={m_str}")
		print(f"ROT_TO_PBL5={[[round(float(v),5) for v in row] for row in Rot.tolist()]} det={float(np.linalg.det(Rot)):.4f}")
		Data={"bus":Arg.bus,"addr":f"0x{ad:02x}","who_am_i":f"0x{who:02x}","who_known":who in Ids,"int_pin":Arg.int_pin,"int_high_cnt":ih,"rate_hz":hz,"samples":cnt,"avg_acc_g":[round(float(x),5) for x in Avg_a],"avg_acc_ms2":[round(float(x*G_MS),4) for x in Avg_a],"avg_gyro_dps":[round(float(x),4) for x in Avg_g],"avg_gyro_rad":[round(float(x*D_RAD),5) for x in Avg_g],"dominant_up_axis":up_a,"alignment_pct":round(pct,2),"pitch_deg":round(pt,2),"roll_deg":round(rl,2),"full_3d_yaw":has_y,"fwd_axis":fwd_a,"ortho_map_to_pbl5_y":m_str,"rot_to_pbl5_y":[[round(float(v),6) for v in row] for row in Rot.tolist()],"ortho_rot":[[round(float(v),1) for v in row] for row in Map_r.tolist()]}
		if Arg.save:
			put_js(Arg.save,Data)
			print(f"SAVED={Arg.save}")
		if not Arg.once: run_mon(bus,ad,hz,Avg_g,Rot)
	finally:
		if bus is not None:
			try:
				bus.write_byte_data(ad,0x37,0x00)
			except Exception:
				pass
			bus.close()
		if has_gp and Arg.int_pin>=0: GPIO.cleanup([Arg.int_pin])
if __name__=="__main__":
	main()
