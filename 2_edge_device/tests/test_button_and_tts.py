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
		assert aud.speak_priority("Đã tắt nhận diện") is True
	finally:
		aud.stop()
def test_normalize_pcm16_uniform_rms():
	t=np.linspace(0,0.5,11025,endpoint=False)
	quiet=(np.sin(2*np.pi*440*t)*0.05*32767).astype(np.int16).tobytes()
	loud=(np.sin(2*np.pi*440*t)*0.90*32767).astype(np.int16).tobytes()
	nq=np.frombuffer(normalize_pcm16(quiet,target_rms=0.22,volume_pct=85),dtype=np.int16).astype(np.float32)/32768.0
	nl=np.frombuffer(normalize_pcm16(loud,target_rms=0.22,volume_pct=85),dtype=np.int16).astype(np.float32)/32768.0
	rms_q=float(np.sqrt(np.mean(nq**2)))
	rms_l=float(np.sqrt(np.mean(nl**2)))
	assert abs(rms_q-rms_l)<0.02
	assert float(np.max(np.abs(nl)))<=0.93
	assert LABEL_SHORT_VI["electrical pole"]=="Cột điện"
