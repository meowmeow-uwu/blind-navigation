import threading
import time
from typing import Callable,Optional
try:
	import RPi.GPIO as GPIO
	HAS_GPIO=True
except (ImportError,RuntimeError):
	HAS_GPIO=False
class ModeToggleButton:
	def __init__(self,pin:int=12,debounce_s:float=0.25,initial_enabled:bool=False,on_toggle:Optional[Callable[[bool],None]]=None):
		self.pin=int(pin)
		self.debounce_s=max(0.05,float(debounce_s))
		self._on_toggle=on_toggle
		self._lock=threading.Lock()
		self._enabled=bool(initial_enabled)
		self._last_ts=0.0
		self._running=False
		self._gpio_ok=False
		self._thread:Optional[threading.Thread]=None
		if(HAS_GPIO): self._setup_gpio()
	def _setup_gpio(self)->None:
		try:
			GPIO.setwarnings(False)
			GPIO.setmode(GPIO.BCM)
			GPIO.setup(self.pin,GPIO.IN,pull_up_down=GPIO.PUD_UP)
			self._gpio_ok=True
		except Exception as e:
			self._gpio_ok=False
			print(f"[BUTTON] ⚠️ Không thể khởi tạo GPIO {self.pin}: {e}")
	@property
	def enabled(self)->bool:
		with self._lock:
			return self._enabled
	@property
	def gpio_ready(self)->bool:
		return self._gpio_ok
	def set_callback(self,cb:Optional[Callable[[bool],None]])->None:
		self._on_toggle=cb
	def toggle(self,force:bool=False)->bool:
		now=time.monotonic()
		with self._lock:
			if(not force and (now-self._last_ts)<self.debounce_s): return self._enabled
			self._last_ts=now
			self._enabled=not self._enabled
			nxt=self._enabled
		if(callable(self._on_toggle)):
			try:
				self._on_toggle(nxt)
			except Exception as e:
				print(f"[BUTTON] ⚠️ Lỗi callback nút GPIO {self.pin}: {e}")
		return nxt
	def _poll_loop(self)->None:
		prev=1
		try:
			prev=GPIO.input(self.pin)
		except Exception:
			pass
		while(self._running):
			try:
				cur=GPIO.input(self.pin)
				if(prev==1 and cur==0): self.toggle()
				prev=cur
			except Exception:
				time.sleep(0.05)
				continue
			time.sleep(0.02)
	def start(self)->None:
		if(not self._gpio_ok or self._running): return
		self._running=True
		self._thread=threading.Thread(target=self._poll_loop,name=f"ModeBtn-GPIO{self.pin}",daemon=True)
		self._thread.start()
		print(f"[BUTTON] ✅ Đã kích hoạt nút bật/tắt nhận diện tại GPIO {self.pin} (mặc định: {'BẬT' if self.enabled else 'TẮT'})")
	def stop(self)->None:
		self._running=False
		if(self._thread and self._thread.is_alive()): self._thread.join(timeout=0.5)
		if(HAS_GPIO and self._gpio_ok):
			try:
				GPIO.cleanup([self.pin])
			except Exception:
				pass
