"""Capture a Windows monitor and send bounded mouse drags."""

import ctypes
import math
import os
import time
from ctypes import wintypes
from dataclasses import dataclass
from contextlib import contextmanager
from threading import Condition, Thread

import cv2
import numpy as np

from native_autoplay import (
    Input,
    LEFT_DOWN,
    LEFT_UP,
    MouseInput,
    VK_F8,
    VK_LEFT_BUTTON,
    Client,
    Windows,
    drag_points,
)


WM_HOTKEY, MOD_NOREPEAT, PM_REMOVE = 0x0312, 0x4000, 0x0001
# 按住左键时每 2.5 毫秒移动一小段。保留六段和末端停留，避免瞬移跳过游戏采样。
# 瞄准和动态避障也从同一组参数推算时间，避免改了鼠标速度却没改预测。
SWIPE_STEPS, SWIPE_STEP_MS = 6, 2.5
SWIPE_MIDPOINT_MS = SWIPE_STEPS * SWIPE_STEP_MS / 2
SWIPE_DURATION_MS = (SWIPE_STEPS + 1) * SWIPE_STEP_MS
MOUSE_MOVE, MOUSE_MOVE_NOCOALESCE, MOUSE_VIRTUAL_DESKTOP, MOUSE_ABSOLUTE = 0x0001, 0x2000, 0x4000, 0x8000
SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN = 76, 77, 78, 79


def normalized_axis(coordinate, origin, extent):
    offset = coordinate - origin
    if not 0 <= offset < extent:
        raise OSError('鼠标拖动目标已离开桌面。')
    # Windows 绝对鼠标事件使用 0～65535 的坐标，桌面原点在多屏情况下可以为负。
    # 先减去桌面原点，再映射到目标像素所占区间的中点，减少取整落到相邻像素的情况。
    return ((2 * offset + 1) * 65536) // (2 * extent)


def sleep_until(deadline):
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


@dataclass(frozen=True)
class DesktopClient(Client):
    title: str

    def contains(self, point):
        x, y = point
        return self.left <= x < self.left + self.width and self.top <= y < self.top + self.height

    def is_plix_game(self):
        title = self.title.casefold()
        return 'plix.gg' in title and ('水果忍者' in title or 'fruit ninja' in title)


class DesktopWindows(Windows):
    """Read the foreground window and move the Windows pointer."""

    def __init__(self):
        super().__init__()
        self.user.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        self.user.RegisterHotKey.restype = wintypes.BOOL
        self.user.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        self.user.UnregisterHotKey.restype = wintypes.BOOL
        self.user.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
        ]
        self.user.PeekMessageW.restype = wintypes.BOOL
        self.user.GetSystemMetrics.argtypes = [ctypes.c_int]
        self.user.GetSystemMetrics.restype = ctypes.c_int

    def move_pointer(self, point):
        # 输入是桌面的像素坐标。分别按虚拟桌面的宽、高换算后，通过 SendInput 发送移动事件。
        # VIRTUAL_DESKTOP 使用整张多屏桌面，NOCOALESCE 请求系统保留逐段移动消息。
        x, y = point
        metric = self.user.GetSystemMetrics
        nx = normalized_axis(x, metric(SM_XVIRTUALSCREEN), metric(SM_CXVIRTUALSCREEN))
        ny = normalized_axis(y, metric(SM_YVIRTUALSCREEN), metric(SM_CYVIRTUALSCREEN))
        flags = MOUSE_MOVE | MOUSE_MOVE_NOCOALESCE | MOUSE_VIRTUAL_DESKTOP | MOUSE_ABSOLUTE
        event = Input(0, MouseInput(nx, ny, 0, flags, 0, 0))
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError('Windows 拒绝了鼠标移动。请保持游戏和本程序的权限级别一致。')

    def register_toggle(self):
        if not self.user.RegisterHotKey(None, VK_F8, MOD_NOREPEAT, VK_F8):
            raise OSError('无法注册 F8。请先关闭其他占用该快捷键的程序。')

    def release_toggle(self):
        self.user.UnregisterHotKey(None, VK_F8)

    def toggles(self):
        message = wintypes.MSG()
        while self.user.PeekMessageW(ctypes.byref(message), None, WM_HOTKEY, WM_HOTKEY, PM_REMOVE):
            if message.wParam == VK_F8:
                yield

    def client(self):
        hwnd = self.user.GetForegroundWindow()
        if not hwnd or self.user.IsIconic(hwnd):
            return None

        rect, origin, pid = wintypes.RECT(), wintypes.POINT(), wintypes.DWORD()
        title = ctypes.create_unicode_buffer(2048)
        if not self.user.GetWindowTextW(hwnd, title, len(title)):
            return None
        if not self.user.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        if not self.user.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        if not self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
            return None
        if rect.right <= 0 or rect.bottom <= 0:
            return None
        return DesktopClient(hwnd, pid.value, origin.x, origin.y, rect.right, rect.bottom, title.value)


# 【汇报 02】从窗口截图返回木板左上角和宽高 (x, y, w, h)。找不到可信候选就返回 None。
# HSV 将色相与亮度分开。先闭运算填小缝，再开运算去掉小块噪声。最后比较面积与宽高比。
def detect_game_board(frame):
    """Locate the 16:9 Plix wooden game board inside a browser/monitor screenshot."""
    if frame is None or min(frame.shape[:2]) < 120:
        return None
    height, width = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    wood = (cv2.inRange(hsv, (6, 40, 20), (28, 255, 245)) > 0).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(wood, cv2.MORPH_CLOSE, k_close, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=1)
    # 沿深色网页分隔带切开，防止游戏画布与右侧推荐游戏缩略图粘连。
    mask[:, wood.mean(axis=0) < 0.08] = 0
    mask[wood.mean(axis=1) < 0.08, :] = 0

    best = None
    best_score = 0.0
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        aspect = bw / max(1, bh)
        if area < 0.18 * width * height or not 1.52 <= aspect <= 1.98:
            continue
        fill = float(wood[y:y + bh, x:x + bw].mean())
        if fill < 0.28:
            continue
        aspect_quality = max(0.2, 1.0 - abs(aspect - 16 / 9) * 1.5)
        score = area * aspect_quality
        if score > best_score:
            best_score = score
            bw_even = max(64, bw - (bw % 2))
            bh_even = max(64, bh - (bh % 2))
            best = (x, y, bw_even, bh_even)
    return best


@dataclass(frozen=True)
class ScreenRegion:
    client: DesktopClient
    left: int
    top: int
    width: int
    height: int
    board_locked: bool = False

    # 【汇报 02】窗口可能跨两块屏幕，先找可见面积最大的部分。
    # 检测框相对于截图，需加回可见区域左上角。未锁定木板时退回窗口可见区。
    @classmethod
    def for_client(cls, client, monitors, grabber=None):
        def overlap_rect(monitor):
            left = max(client.left, monitor['left'])
            top = max(client.top, monitor['top'])
            right = min(client.left + client.width, monitor['left'] + monitor['width'])
            bottom = min(client.top + client.height, monitor['top'] + monitor['height'])
            return left, top, max(0, right - left), max(0, bottom - top)

        monitor = max(monitors, key=lambda m: overlap_rect(m)[2] * overlap_rect(m)[3], default=None)
        if monitor is None:
            return None
        v_left, v_top, v_width, v_height = overlap_rect(monitor)
        if v_width < 120 or v_height < 120:
            return None

        if grabber is not None:
            try:
                raw = np.asarray(grabber.grab({'left': v_left, 'top': v_top, 'width': v_width, 'height': v_height}))
                board = detect_game_board(cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR))
                if board is not None:
                    bx, by, bw, bh = board
                    return cls(client, v_left + bx, v_top + by, bw, bh, True)
            except Exception:
                pass
        w_even = max(64, v_width - (v_width % 2))
        h_even = max(64, v_height - (v_height % 2))
        return cls(client, v_left, v_top, w_even, h_even, False)

    def capture_box(self):
        # MSS 使用左上角加宽高的矩形，直接从桌面读取框内像素。
        return {'left': self.left, 'top': self.top, 'width': self.width, 'height': self.height}

    # 【汇报 09】这里的点已经按原截图尺寸还原。加上选区左上角得到桌面坐标，不再缩放。
    def screen_point(self, point):
        x, y = point
        return self.left + x, self.top + y

    def owns_local_point(self, point):
        x, y = point
        return (3 <= x < self.width - 3 and 3 <= y < self.height - 3
                and self.client.contains(self.screen_point(point)))


@dataclass(frozen=True)
class FrameSample:
    pixels: np.ndarray
    captured_at: float
    capture_ms: float
    region: ScreenRegion


@contextmanager
def desktop_pixels(box):
    """Capture directly into a reusable Windows bitmap, then copy into a BGR frame."""
    from mss.windows import BITMAPINFO

    user, gdi = ctypes.WinDLL('user32'), ctypes.WinDLL('gdi32')
    handle, integer = wintypes.HANDLE, ctypes.c_int

    def bind(dll, name, result, *args):
        function = getattr(dll, name)
        function.restype, function.argtypes = result, args
        return function

    get_dc = bind(user, 'GetDC', handle, handle)
    release_dc = bind(user, 'ReleaseDC', integer, handle, handle)
    create_dc = bind(gdi, 'CreateCompatibleDC', handle, handle)
    delete_dc = bind(gdi, 'DeleteDC', wintypes.BOOL, handle)
    create_bitmap = bind(gdi, 'CreateDIBSection', handle, handle, ctypes.POINTER(BITMAPINFO),
                         wintypes.UINT, ctypes.POINTER(ctypes.c_void_p), handle, wintypes.DWORD)
    select = bind(gdi, 'SelectObject', handle, handle, handle)
    delete = bind(gdi, 'DeleteObject', wintypes.BOOL, handle)
    blit = bind(gdi, 'BitBlt', wintypes.BOOL, handle, integer, integer, integer, integer,
                handle, integer, integer, wintypes.DWORD)
    flush = bind(gdi, 'GdiFlush', wintypes.BOOL)

    width, height = box['width'], box['height']
    info = BITMAPINFO()
    header = info.bmiHeader
    header.biSize = ctypes.sizeof(header)
    header.biWidth, header.biHeight = width, -height
    header.biPlanes, header.biBitCount = 1, 32
    address = ctypes.c_void_p()
    source = get_dc(None)
    if not source:
        raise OSError('无法读取 Windows 桌面。')
    memory = bitmap = previous = None
    try:
        memory = create_dc(source)
        if not memory:
            raise OSError('无法建立桌面截图缓冲区。')
        bitmap = create_bitmap(source, ctypes.byref(info), 0, ctypes.byref(address), None, 0)
        if not bitmap or not address.value:
            raise OSError('无法创建桌面截图位图。')
        previous = select(memory, bitmap)
        if not previous:
            raise OSError('无法绑定桌面截图位图。')
        buffer = (ctypes.c_ubyte * (width * height * 4)).from_address(address.value)
        pixels = np.ctypeslib.as_array(buffer).reshape(height, width, 4)

        def grab():
            if not blit(memory, 0, 0, width, height, source, box['left'], box['top'], 0x40CC0020) or not flush():
                raise OSError('无法复制桌面截图。')
            return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)

        yield grab
    finally:
        if previous:
            select(memory, previous)
        if bitmap:
            delete(bitmap)
        if memory:
            delete_dc(memory)
        release_dc(None, source)


class LatestScreenCapture:
    """Keep the newest screen image available for inference and the pre-swipe check."""

    def __init__(self, *, with_overlay=None):
        self._with_overlay = with_overlay
        self._changed = Condition()
        self._request = None
        self._sample = None
        self._error = None
        self._closed = False
        self._worker = Thread(target=self._capture, name='Plix screen capture', daemon=True)

    def __enter__(self):
        self._worker.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        self._worker.join(timeout=1)

    def select(self, region):
        # 更新后台截图请求。切换选区时清掉上一块区域的画面，避免交给新选区的调用者。
        with self._changed:
            if self._request is not None and self._request[0] is region:
                return
            if region is None and self._request is None:
                return
            self._request = None if region is None else (region, region.capture_box())
            self._sample = None
            self._changed.notify_all()

    def latest(self, *, after=0.0, timeout=0.0):
        # 可用 after 排除已消费的画面，调用方只拿时间戳更晚的一帧。
        # 未等到画面就返回 None，后台截图错误则传回调用方。
        def available():
            return (self._error is not None or self._closed or self._request is None
                    or (self._sample is not None and self._sample.captured_at > after))

        with self._changed:
            if not self._changed.wait_for(available, timeout):
                return None
            if self._error is not None:
                raise OSError(f'后台截图失败：{self._error}') from self._error
            return self._sample

    def _capture(self):
        try:
            while True:
                with self._changed:
                    self._changed.wait_for(lambda: self._closed or self._request is not None)
                    if self._closed:
                        return
                    request = self._request
                self._capture_request(request)
        except Exception as error:
            with self._changed:
                self._error = error
                self._changed.notify_all()

    # 【汇报 03】优先尝试采集游戏窗口。切换到桌面采集前关闭叠加框，避免把自己的框当成图像内容。
    def _capture_request(self, request):
        if self._with_overlay is not None:
            try:
                self._stream_window(request)
                return
            except (ImportError, OSError, RuntimeError) as error:
                # Switch only after the overlay is closed, so screen grabs stay free of its pixels.
                self._with_overlay.close()
                self._with_overlay = None
                print(f'窗口采集不可用，已切换到桌面采集并关闭识别框：{error}', flush=True)
        try:
            with desktop_pixels(request[1]) as grab:
                self._stream(request, grab)
        except (ImportError, OSError):
            import mss

            with mss.mss() as grabber:
                def grab():
                    image = grabber.grab(request[1])
                    return cv2.cvtColor(np.asarray(image), cv2.COLOR_BGRA2BGR)

                self._stream(request, grab)

    def _stream_window(self, request):
        from windows_capture import WindowsCapture

        region, _ = request
        hwnd = region.client.handle
        bounds = wintypes.RECT()
        extended_bounds = ctypes.windll.dwmapi.DwmGetWindowAttribute
        extended_bounds.argtypes = (wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD)
        extended_bounds.restype = ctypes.c_long
        if extended_bounds(hwnd, 9, ctypes.byref(bounds), ctypes.sizeof(bounds)) != 0:
            raise OSError('无法读取浏览器窗口的位置。')
        x, y = region.left - bounds.left, region.top - bounds.top
        right, bottom = x + region.width, y + region.height
        if not (0 <= x < right <= bounds.right - bounds.left and 0 <= y < bottom <= bounds.bottom - bounds.top):
            raise OSError('锁定的游戏区域超出浏览器窗口。')

        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, draw_border=False)
        closed = invalid_crop = False

        @capture.event
        def on_frame_arrived(frame, control):
            nonlocal invalid_crop
            started = time.perf_counter()
            if right > frame.width or bottom > frame.height:
                with self._changed:
                    invalid_crop = True
                    self._changed.notify_all()
                return
            image = cv2.cvtColor(frame.frame_buffer[y:bottom, x:right], cv2.COLOR_BGRA2BGR)
            captured = frame.timespan / 10_000_000
            if not 0 <= started - captured < 1:
                captured = started
            sample = FrameSample(image, captured, (time.perf_counter() - captured) * 1000, region)
            with self._changed:
                if not self._closed and self._request is request:
                    self._sample = sample
                    self._changed.notify_all()

        @capture.event
        def on_closed():
            nonlocal closed
            with self._changed:
                closed = True
                self._changed.notify_all()

        control = capture.start_free_threaded()
        try:
            with self._changed:
                def ended():
                    return self._closed or self._request is not request or closed or invalid_crop

                if not self._changed.wait_for(lambda: ended() or self._sample is not None, timeout=.8):
                    raise OSError('浏览器窗口未返回画面。')
                self._changed.wait_for(ended)
                if not self._closed and self._request is request:
                    raise OSError('浏览器窗口画面已关闭或尺寸改变。')
        finally:
            if not control.is_finished():
                control.stop()

    def _stream(self, request, grab):
        while True:
            started = time.perf_counter()
            pixels = grab()
            captured_at = time.perf_counter()
            with self._changed:
                if self._closed or self._request is not request:
                    return
                self._sample = FrameSample(pixels, captured_at, (captured_at - started) * 1000, request[0])
                self._changed.notify_all()
                interval = max(0, 1 / 60 - (time.perf_counter() - started))
                if self._changed.wait_for(lambda: self._closed or self._request is not request, interval):
                    return


class FullscreenControl:
    """Toggle full-monitor detection and confine mouse input to the Plix game window."""

    def __init__(self):
        self.control = DesktopWindows()
        self.region = None
        self.armed = False
        self.last_midpoint = None

    def __enter__(self):
        self.control.register_toggle()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.pause()
        self.control.release_toggle()

    def pause(self, reason=None):
        if self.armed and reason:
            print(reason, flush=True)
        self.armed = False
        self.region = None

    # 【汇报 02】F8 只切换启用状态。首次启用时检查前台标题并选区，第二次按下暂停。
    def poll(self):
        client = self.control.client()
        if self.armed and client != self.region.client:
            self.pause('游戏窗口已切换或移动。回到游戏后按 F8 继续。')
        for _ in self.control.toggles():
            if self.armed:
                self.pause('已暂停。')
                continue
            if client is None or not client.is_plix_game():
                print('请先切到 Plix 水果忍者页面，再按 F8。', flush=True)
                continue
            import mss

            with mss.mss() as grabber:
                self.region = ScreenRegion.for_client(client, grabber.monitors[1:], grabber=grabber)
            if self.region is not None:
                self.armed = True
                kind = '已自动锁定游戏木板区域' if self.region.board_locked else '已启用窗口识别'
                print(f'{kind} {self.region.width} × {self.region.height}。按 F8 暂停。', flush=True)
            else:
                print('找不到游戏所在的显示器。将窗口移回屏幕后按 F8。', flush=True)

    def _allows_target(self, point, client):
        if self.control.target_at(point, client):
            return True
        handle = self.control.user.WindowFromPoint(wintypes.POINT(*point))
        if not handle:
            return False
        pid = wintypes.DWORD()
        self.control.user.GetWindowThreadProcessId(handle, ctypes.byref(pid))
        return pid.value == os.getpid()

    def _check_motion(self, region, point):
        self.poll()
        return (self.armed and self.region is region
                and self._allows_target(point, region.client))

    def local_cursor(self):
        region = self.region
        pointer = self.control.cursor()
        if region is None or pointer is None:
            return None
        return pointer[0] - region.left, pointer[1] - region.top

    # 【汇报 09】输入两个选区内的点。先松键到起点，再按下左键分段移动，结束时松开。
    # 中途若用户切窗、暂停或指针偏移过大就停止。finally 确保按下后即使提前返回也会松键。
    def swipe(self, start, end, *, expected_cursor=None, expected_region=None,
              steps=SWIPE_STEPS, step_ms=SWIPE_STEP_MS):
        """Drag in region-local coordinates. Never send a drag while disarmed."""
        self.last_midpoint = None
        region = self.region
        if not self.armed or region is None or (expected_region is not None and region is not expected_region):
            return False
        start, end = (tuple(round(value) for value in point) for point in (start, end))
        if start == end or not all(region.owns_local_point(point) for point in (start, end)):
            return False
        points = drag_points(region.screen_point(start), region.screen_point(end), steps=steps)
        if self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, points[0]):
            return False
        if not all(self._allows_target(point, region.client) for point in points):
            return False
        if expected_cursor is not None:
            cur0 = self.control.cursor()
            if cur0 is None or math.dist(cur0, region.screen_point(expected_cursor)) > 42:
                return False
        # 两次远距离切换之间先松键空移。仅在当前选区内插值，短距离直接到起点。
        origin = self.local_cursor()
        if (origin is not None and region.owns_local_point(origin) and math.dist(origin, start) > 100):
            approach = drag_points(region.screen_point(origin), points[0], steps=3)
            began = time.perf_counter()
            for index, point in enumerate(approach[1:-1], 1):
                if self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, point):
                    return False
                self.control.move_pointer(point)
                sleep_until(began + index * .001)
            if self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, points[0]):
                return False
        self.control.move_pointer(points[0])
        cur_start = self.control.cursor()
        if (self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, points[0])
                or cur_start is None or math.dist(cur_start, points[0]) > 24):
            return False
        self.control.button(LEFT_DOWN)
        try:
            launched = time.perf_counter()
            # 允许微小指针取整/桌面轻微抖动；仅中止单次划切而不永久停摆（窗口切换仍由 poll() 自动暂停）。
            for step, (previous, point) in enumerate(zip(points, points[1:]), start=1):
                sleep_until(launched + step * step_ms / 1000)
                cur = self.control.cursor()
                if not self._check_motion(region, point) or cur is None or math.dist(cur, previous) > 28:
                    return False
                self.control.move_pointer(point)
                if step == (steps + 1) // 2:
                    self.last_midpoint = time.perf_counter()
            sleep_until(max(launched + max(SWIPE_DURATION_MS, (steps + 1) * step_ms) / 1000,
                            time.perf_counter() + step_ms / 1000))
            cur_end = self.control.cursor()
            if not self._check_motion(region, points[-1]) or cur_end is None or math.dist(cur_end, points[-1]) > 28:
                return False
            return True
        finally:
            self.control.button(LEFT_UP)

    # 【汇报 09】石榴连切复用已复查的多个端点。途中持续核对当前窗口和指针状态。
    def swipe_chain(self, waypoints, *, expected_region=None, steps_per_seg=2, step_ms=5):
        """Hold left button once and rapidly scrub across multiple waypoints (for giant pomegranate bursts)."""
        region = self.region
        if (not self.armed or region is None or len(waypoints) < 2
                or (expected_region is not None and region is not expected_region)):
            return False
        pts_local = [tuple(round(v) for v in pt) for pt in waypoints]
        if not all(region.owns_local_point(pt) for pt in pts_local):
            return False
        points = [region.screen_point(pts_local[0])]
        for seg_a, seg_b in zip(pts_local, pts_local[1:]):
            seg_pts = drag_points(region.screen_point(seg_a), region.screen_point(seg_b), steps=steps_per_seg)
            points.extend(seg_pts[1:])
        if self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, points[0]):
            return False
        if not all(self._allows_target(point, region.client) for point in points):
            return False
        self.control.move_pointer(points[0])
        cur_start = self.control.cursor()
        if (self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, points[0])
                or cur_start is None or math.dist(cur_start, points[0]) > 24):
            return False
        self.control.button(LEFT_DOWN)
        try:
            launched = time.perf_counter()
            for step, (previous, point) in enumerate(zip(points, points[1:]), start=1):
                sleep_until(launched + step * step_ms / 1000)
                cur = self.control.cursor()
                if not self._check_motion(region, point) or cur is None or math.dist(cur, previous) > 32:
                    return False
                self.control.move_pointer(point)
            sleep_until(time.perf_counter() + step_ms / 1000)
            return True
        finally:
            self.control.button(LEFT_UP)

    def click(self, point, *, expected_region=None):
        """Send a bounded left click in region-local coordinates (for CONTINUE button)."""
        region = self.region
        if not self.armed or region is None or (expected_region is not None and region is not expected_region):
            return False
        local = tuple(round(value) for value in point)
        if not region.owns_local_point(local):
            return False
        target = region.screen_point(local)
        if self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, target):
            return False
        self.control.move_pointer(target)
        if (self.control.key_down(VK_LEFT_BUTTON) or not self._check_motion(region, target)
                or self.control.cursor() != target):
            return False
        self.control.button(LEFT_DOWN)
        try:
            sleep_until(time.perf_counter() + 0.018)
            return True
        finally:
            self.control.button(LEFT_UP)
