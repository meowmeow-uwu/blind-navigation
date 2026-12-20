import threading
import time
from typing import Callable,Optional
try:
	import RPi.GPIO as GPIO
	HAS_GPIO=True
except (ImportError,RuntimeError):
	HAS_GPIO=False
try:
	from gpiozero import Button as GpioZeroBtn
	HAS_GPIOZERO=True
except Exception:
	GpioZeroBtn=None
	HAS_GPIOZERO=False
class ModeToggleButton:
	def __init__(self,pin:int=12,debounce_s:float=0.08,initial_enabled:bool=False,on_toggle:Optional[Callable[[bool],None]]=None,on_press:Optional[Callable[[],None]]=None):
		self.pin=int(pin)
		self.debounce_s=max(0.05,float(debounce_s))
		self._on_toggle=on_toggle
		self._on_press=on_press
		self._lock=threading.Lock()
		self._enabled=bool(initial_enabled)
		self._last_ts=0.0
		self._running=False
		self._gpio_ok=False
		self._backend="none"
		self._idle_level=1
		self._gz_btn=None
		self._thread:Optional[threading.Thread]=None
		if(HAS_GPIO): self._setup_gpio()
		if(not self._gpio_ok and HAS_GPIOZERO): self._setup_gpiozero()
	def _setup_gpio(self)->None:
		try:
			GPIO.setwarnings(False)
			GPIO.setmode(GPIO.BCM)
			GPIO.setup(self.pin,GPIO.IN,pull_up_down=GPIO.PUD_UP)
			samples=[]
			for _ in range(5):
				samples.append(int(GPIO.input(self.pin)))
				time.sleep(0.005)
			self._idle_level=1 if sum(samples)>=3 else 0
			self._gpio_ok=True
			self._backend="RPi.GPIO"
		except Exception as e:
			self._gpio_ok=False
			print(f"[BUTTON GPIO {self.pin}] ⚠️ Không thể khởi tạo RPi.GPIO: {e}")
	def _setup_gpiozero(self)->None:
		try:
			self._gz_btn=GpioZeroBtn(self.pin,pull_up=True,bounce_time=self.debounce_s)
			self._gz_btn.when_pressed=self.press
			self._gpio_ok=True
			self._backend="gpiozero"
		except Exception as e:
			self._gz_btn=None
			self._gpio_ok=False
			print(f"[BUTTON GPIO {self.pin}] ⚠️ Không thể khởi tạo gpiozero: {e}")
	@property
	def enabled(self)->bool:
		with self._lock:
			return self._enabled
	@property
	def gpio_ready(self)->bool:
		return self._gpio_ok
	def set_callback(self,cb:Optional[Callable[[bool],None]])->None:
		self._on_toggle=cb
	def set_press_callback(self,cb:Optional[Callable[[],None]])->None:
		self._on_press=cb
	def press(self,force:bool=False)->bool:
		now=time.monotonic()
		with self._lock:
			if(not force and (now-self._last_ts)<self.debounce_s): return False
			self._last_ts=now
		print(f"[BUTTON GPIO {self.pin}] Đã nhận tín hiệu bấm nút ({self._backend})")
		if(callable(self._on_press)):
			try:
				self._on_press()
			except Exception as e:
				print(f"[BUTTON GPIO {self.pin}] ⚠️ Lỗi callback bấm nút: {e}")
			return True
		return self._toggle_unlocked(force=True) is not None
	def _toggle_unlocked(self,force:bool=False)->bool:
		with self._lock:
			self._enabled=not self._enabled
			nxt=self._enabled
		if(callable(self._on_toggle)):
			try:
				self._on_toggle(nxt)
			except Exception as e:
				print(f"[BUTTON GPIO {self.pin}] ⚠️ Lỗi callback nút: {e}")
		return nxt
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
				print(f"[BUTTON GPIO {self.pin}] ⚠️ Lỗi callback nút: {e}")
		return nxt
	def _poll_loop(self)->None:
		prev=self._idle_level
		while(self._running):
			try:
				cur=int(GPIO.input(self.pin))
				if(prev==self._idle_level and cur!=self._idle_level):
					print(f"[BUTTON GPIO {self.pin}] Phát hiện cạnh nhấn {prev}->{cur}")
					self.press()
				prev=cur
			except Exception as e:
				print(f"[BUTTON GPIO {self.pin}] ⚠️ Lỗi đọc GPIO: {e}")
				time.sleep(0.1)
				continue
			time.sleep(0.015)
	def start(self)->None:
		if(self._running): return
		if(not self._gpio_ok):
			print(f"[BUTTON GPIO {self.pin}] ❌ Chưa kích hoạt được GPIO (HAS_GPIO={HAS_GPIO}, HAS_GPIOZERO={HAS_GPIOZERO}). Kiểm tra thư viện rpi-lgpio hoặc RPi.GPIO.")
			return
		self._running=True
		if(self._backend=="gpiozero"):
			print(f"[BUTTON GPIO {self.pin}] ✅ Đã kích hoạt nút nhấn qua gpiozero (bấm là đọc nhận diện)")
			return
		self._thread=threading.Thread(target=self._poll_loop,name=f"ScanBtn-GPIO{self.pin}",daemon=True)
		self._thread.start()
		act=0 if self._idle_level==1 else 1
		print(f"[BUTTON GPIO {self.pin}] ✅ Đã kích hoạt nút nhấn qua RPi.GPIO (mức nghỉ={self._idle_level}, mức nhấn={act})")
	def stop(self)->None:
		self._running=False
		if(self._thread and self._thread.is_alive()): self._thread.join(timeout=0.5)
		if(self._gz_btn is not None):
			try:
				self._gz_btn.close()
			except Exception:
				pass
			self._gz_btn=None
		if(self._backend=="RPi.GPIO" and HAS_GPIO and self._gpio_ok):
			try:
				GPIO.cleanup([self.pin])
			except Exception:
				pass
