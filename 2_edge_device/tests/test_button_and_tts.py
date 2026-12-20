import sys
import time
from pathlib import Path
import numpy as np
Edge_dir=Path(__file__).resolve().parents[1]
if(str(Edge_dir) not in sys.path): sys.path.insert(0,str(Edge_dir))
from modules.audio.audio_manager import AudioManager,LABEL_SHORT_VI,normalize_pcm16
from modules.sensors.mode_button import ModeToggleButton
def test_mode_btn_toggle_and_debounce():
	Events=[]
	btn=ModeToggleButton(pin=12,debounce_s=0.15,initial_enabled=False,on_toggle=lambda s:Events.append(s))
	assert btn.enabled is False
	assert btn.toggle() is True
	assert btn.toggle() is True
	assert Events==[True]
	time.sleep(0.18)
	assert btn.toggle() is False
	assert Events==[True,False]
	btn.stop()
def test_audio_recognition_gate_and_emergency():
	aud=AudioManager(port=0,guidance_cooldown_s=0.0,enable_local_audio=False)
	try:
		assert aud.recognition_enabled is False
		assert aud.announce_guidance(1,"Person","center",2.0) is False
		aud.trigger_emergency(0.5)
		assert aud.is_emergency is True
		aud.clear_emergency()
		aud.set_recognition_enabled(True)
		assert aud.announce_guidance(1,"Person","center",2.0) is True
		assert aud.current_guidance_text=="Người trước mặt"
		aud.set_recognition_enabled(False)
		assert aud.announce_guidance(2,"Electrical Pole","left",2.0) is False
		assert aud.speak_priority("Đã tắt chế độ nhận diện") is True
		assert aud.current_guidance_text=="Đã tắt chế độ nhận diện"
		assert aud.speak_priority("Đã bật chế độ nhận diện") is True
		assert aud.current_guidance_text=="Đã bật chế độ nhận diện"
	finally:
		aud.stop()
def test_normalize_pcm16_uniform_rms():
	import wave
	from modules.audio.audio_manager import BEEP_WAV_PATH,_create_local_beep_wav,boost_ptt_pcm16
	t=np.linspace(0,0.5,11025,endpoint=False)
	quiet=(np.sin(2*np.pi*440*t)*0.05*32767).astype(np.int16).tobytes()
	loud=(np.sin(2*np.pi*440*t)*0.90*32767).astype(np.int16).tobytes()
	nq=np.frombuffer(normalize_pcm16(quiet,target_rms=0.34,volume_pct=100),dtype=np.int16).astype(np.float32)/32768.0
	nl=np.frombuffer(normalize_pcm16(loud,target_rms=0.34,volume_pct=100),dtype=np.int16).astype(np.float32)/32768.0
	rms_q=float(np.sqrt(np.mean(nq[np.abs(nq)>0.005]**2)))
	rms_l=float(np.sqrt(np.mean(nl[np.abs(nl)>0.005]**2)))
	assert abs(rms_q-rms_l)<0.02
	assert rms_q>=0.32
	assert float(np.max(np.abs(nl)))<=0.96
	_create_local_beep_wav()
	with wave.open(BEEP_WAV_PATH,"rb") as wf:
		bp=np.frombuffer(wf.readframes(wf.getnframes()),dtype=np.int16).astype(np.float32)/32768.0
	rms_beep=float(np.sqrt(np.mean(bp**2)))
	mic_low=(np.sin(2*np.pi*440*t)*0.04*32767).astype(np.int16).tobytes()
	g=6.0
	out_b=b""
	for _ in range(4):
		out_b,g=boost_ptt_pcm16(mic_low,prev_gain=g,target_rms=0.62)
	np_mic=np.frombuffer(out_b,dtype=np.int16).astype(np.float32)/32768.0
	rms_ptt=float(np.sqrt(np.mean(np_mic**2)))
	assert rms_ptt>rms_q>rms_beep
	assert LABEL_SHORT_VI["electrical pole"]=="Cột điện"
def test_scene_speaker_counts_lanes_and_dedup():
	from types import SimpleNamespace
	from modules.audio.audio_manager import SceneSpeaker,calc_beep_interval
	sp=SceneSpeaker(confirm_s=0.2,absent_s=3.0,drop_s=2.0,max_dist_m=5.0)
	def ob(tid,cls,lane,dist=2.0,risk=0.5):
		return SimpleNamespace(track_id=tid,class_name=cls,lane=lane,distance_m=dist,risk_score=risk)
	assert sp.update([ob(1,"chair","right",2.2,0.5),ob(2,"person","left",2.0,0.8),ob(3,"person","left",2.1,0.7)],now=10.0)==[]
	out=sp.update([ob(1,"chair","right",2.2,0.5),ob(2,"person","left",2.0,0.8),ob(3,"person","left",2.1,0.7)],now=10.25)
	assert out==["2 người bên trái","1 ghế bên phải"]
	assert sp.update([ob(1,"chair","right",1.8,0.5),ob(2,"person","left",1.9,0.8),ob(3,"person","left",2.0,0.7)],now=11.0)==[]
	assert sp.update([ob(1,"chair","center",1.8,0.5)],now=12.0)==[]
	assert sp.update([ob(9,"chair","right",1.8,0.5)],now=12.5)==[]
	assert sp.update([ob(2,"person","left",2.0,0.8),ob(3,"person","left",2.1,0.7),ob(4,"person","left",2.2,0.8)],now=12.6)==[]
	assert sp.update([ob(2,"person","left",2.0,0.8),ob(3,"person","left",2.1,0.7),ob(4,"person","left",2.2,0.8)],now=12.9)==["3 người bên trái"]
	assert sp.update([ob(-1,"vật cản","center",0.7,0.95)],now=13.0)==[]
	assert sp.update([ob(-1,"vật cản","center",0.7,0.95)],now=13.25)==["vật cản ở giữa"]
	assert sp.update([ob(-1,"vật cản","center",0.6,0.95)],now=14.0)==[]
	assert sp.update([],now=16.5)==[]
	assert sp.update([ob(-1,"vật cản","center",0.8,0.95)],now=17.5)==[]
	assert sp.update([ob(-1,"vật cản","center",0.8,0.95)],now=17.8)==["vật cản ở giữa"]
	sp.reset()
	assert sp.update([ob(10,"chair","right",3.8,0.5)],now=20.0)==[]
	assert sp.update([ob(10,"chair","right",3.8,0.5)],now=20.25)==["1 ghế bên phải"]
	assert calc_beep_interval(0.1,1.0)<calc_beep_interval(0.3,1.0)<calc_beep_interval(0.6,1.0)<calc_beep_interval(0.95,1.0)
	assert calc_beep_interval(0.05,1.0)<=0.09
	assert calc_beep_interval(0.95,1.0)>=0.70
def test_scene_allowed_during_emergency():
	aud=AudioManager(port=0,guidance_cooldown_s=0.0,enable_local_audio=False)
	try:
		aud.set_recognition_enabled(True)
		aud.trigger_emergency(0.5)
		assert aud.announce_guidance(99,"door","left",1.8) is False
		assert aud.announce_scene("1 ghế bên phải",allow_during_emergency=True) is True
		assert aud.current_guidance_text=="1 ghế bên phải"
		aud.set_recognition_enabled(False)
		assert aud.announce_scene("2 người bên trái",allow_during_emergency=True) is False
	finally:
		aud.stop()
def test_press_mode_and_distance_phrases():
	from modules.audio.audio_manager import format_obstacle_distance_phrase
	Hits=[]
	btn=ModeToggleButton(pin=12,debounce_s=0.1,on_press=lambda:Hits.append(1))
	assert btn.press() is True
	assert btn.press() is False
	time.sleep(0.12)
	assert btn.press() is True
	time.sleep(0.12)
	assert btn.press() is True
	assert len(Hits)==3
	btn.stop()
	assert format_obstacle_distance_phrase("person","left",1.5)=="người bên trái cách 1,5 mét"
	assert format_obstacle_distance_phrase("chair","right",2.0)=="ghế bên phải cách 2 mét"
	assert format_obstacle_distance_phrase("vật cản","center",0.8,True)=="vật cản ở giữa cách 0,8 mét"
	aud=AudioManager(port=0,guidance_cooldown_s=0.0,enable_local_audio=False)
	try:
		assert aud.recognition_enabled is False
		aud.trigger_emergency(0.5)
		assert aud.begin_scan("Bắt đầu nhận diện") is True
		assert aud.enqueue_scan_phrase("người bên trái cách 1,5 mét") is True
		assert aud.enqueue_scan_phrase("người bên trái cách 1,5 mét") is True
		assert aud.current_guidance_text=="người bên trái cách 1,5 mét"
		assert aud.announce_guidance(10,"chair","right",1.5) is False
	finally:
		aud.stop()
def test_no_espeak_and_edge_retries():
	aud=AudioManager(port=0,enable_local_audio=False)
	try:
		aud.apply_audio_config({"tts_engine":"espeak"})
		assert aud._active_engine!="espeak"
		aud._active_engine="edge"
		aud._run_edge_tts_to_mp3=lambda _t,_p,timeout_s=15.0:False
		assert aud._synthesize_wav("cau_test_khong_espeak_999") is None
		Calls=[]
		class FakeComm:
			def __init__(self,text,voice):
				self.text=text
				self.voice=voice
			async def save(self,path):
				Calls.append((self.text,self.voice))
				if(len(Calls)==1): raise RuntimeError("temp timeout")
				with open(path,"wb") as f:
					f.write(b"ID3fake")
		class FakeEdge:
			Communicate=FakeComm
		import tempfile,os
		aud._edge_mod=FakeEdge
		aud._run_edge_tts_to_mp3=AudioManager._run_edge_tts_to_mp3.__get__(aud,AudioManager)
		mp3=os.path.join(tempfile.gettempdir(),"pbl6_edge_retry_test.mp3")
		assert aud._run_edge_tts_to_mp3("xin chào",mp3,timeout_s=5.0) is True
		assert len(Calls)==2
		assert Calls[0][1]=="vi-VN-HoaiMyNeural"
		if(os.path.exists(mp3)): os.remove(mp3)
		import subprocess,io,wave
		from unittest.mock import patch
		Ffmpeg_cmds=[]
		def fake_edge(_t,p,timeout_s=15.0):
			with open(p,"wb") as f:
				f.write(b"ID3fake")
			return True
		def fake_run(cmd,**_kw):
			Ffmpeg_cmds.append(list(cmd))
			bio=io.BytesIO()
			with wave.open(bio,"wb") as wf:
				wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(22050)
				wf.writeframes((np.sin(np.linspace(0,20,4410))*8000).astype(np.int16).tobytes())
			with open(cmd[-1],"wb") as f:
				f.write(bio.getvalue())
			return subprocess.CompletedProcess(cmd,0,b"",b"")
		aud._run_edge_tts_to_mp3=fake_edge
		test_phrase="test_ffmpeg_wav_ext_2026"
		cache_p=aud._cache_wav_path(test_phrase)
		if(os.path.exists(cache_p)): os.remove(cache_p)
		with patch("modules.audio.audio_manager.shutil.which",return_value="/usr/bin/ffmpeg"),patch("modules.audio.audio_manager.subprocess.run",side_effect=fake_run):
			wav_out=aud._synthesize_wav(test_phrase)
		if(os.path.exists(cache_p)): os.remove(cache_p)
		assert wav_out is not None and wav_out[:4]==b"RIFF"
		assert len(Ffmpeg_cmds)==1
		assert "-f" in Ffmpeg_cmds[0] and Ffmpeg_cmds[0][Ffmpeg_cmds[0].index("-f")+1]=="wav"
		assert Ffmpeg_cmds[0][-1].endswith(".wav")
	finally:
		aud.stop()
