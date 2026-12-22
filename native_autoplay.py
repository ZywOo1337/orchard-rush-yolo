"""Play the local Orchard Rush game with Windows desktop capture and real mouse input."""

import argparse
import ctypes
import math
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path


TITLE = 'Orchard Rush'
PLAY_WIDTH, PLAY_HEIGHT = 848, 540
VK_LEFT_BUTTON, VK_F8, VK_F12 = 0x01, 0x77, 0x7B
LEFT_DOWN, LEFT_UP = 0x0002, 0x0004


@dataclass(frozen=True)
class Client:
    handle: int
    process: int
    left: int
    top: int
    width: int
    height: int

    def region(self):
        return {'left': self.left, 'top': self.top, 'width': self.width, 'height': self.height}

    def screen_point(self, point):
        x, y = point
        return (
            self.left + int((x + 0.5) * self.width / PLAY_WIDTH),
            self.top + int((y + 0.5) * self.height / PLAY_HEIGHT),
        )

    def fits(self, monitor):
        return (monitor['left'] <= self.left
                and self.left + self.width <= monitor['left'] + monitor['width']
                and monitor['top'] <= self.top
                and self.top + self.height <= monitor['top'] + monitor['height'])


class MouseInput(ctypes.Structure):
    _fields_ = [
        ('dx', wintypes.LONG), ('dy', wintypes.LONG),
        ('mouseData', wintypes.DWORD), ('dwFlags', wintypes.DWORD),
        ('time', wintypes.DWORD), ('dwExtraInfo', wintypes.WPARAM),
    ]


class Input(ctypes.Structure):
    # MOUSEINPUT is the largest member of the SendInput union.
    _fields_ = [('type', wintypes.DWORD), ('mouse', MouseInput)]


class Windows:
    def __init__(self):
        self.stopping = False
        self.user = ctypes.WinDLL('user32', use_last_error=True)
        self.user.GetForegroundWindow.restype = wintypes.HWND
        self.user.GetAsyncKeyState.argtypes = [ctypes.c_int]
        self.user.GetAsyncKeyState.restype = wintypes.SHORT
        self.user.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        self.user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
        self.user.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
        self.user.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
        self.user.IsIconic.argtypes = [wintypes.HWND]
        self.user.WindowFromPoint.argtypes = [wintypes.POINT]
        self.user.WindowFromPoint.restype = wintypes.HWND
        self.user.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self.user.GetAncestor.restype = wintypes.HWND
        self.user.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
        self.user.GetCursorPos.argtypes = [ctypes.POINTER(wintypes.POINT)]
        self.user.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
        self.user.SendInput.restype = wintypes.UINT
        self.user.SetThreadDpiAwarenessContext.argtypes = [ctypes.c_void_p]
        self.user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
        self.user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))

    def key_down(self, key):
        return bool(self.user.GetAsyncKeyState(key) & 0x8000)

    def stop_requested(self):
        self.stopping = self.stopping or self.key_down(VK_F12)
        return self.stopping

    def client(self):
        hwnd = self.user.GetForegroundWindow()
        if not hwnd or self.user.IsIconic(hwnd):
            return None
        title = ctypes.create_unicode_buffer(len(TITLE) + 2)
        self.user.GetWindowTextW(hwnd, title, len(title))
        if title.value != TITLE:
            return None
        rect, origin, pid = wintypes.RECT(), wintypes.POINT(), wintypes.DWORD()
        if not self.user.GetClientRect(hwnd, ctypes.byref(rect)):
            return None
        if not self.user.ClientToScreen(hwnd, ctypes.byref(origin)):
            return None
        if not self.user.GetWindowThreadProcessId(hwnd, ctypes.byref(pid)):
            return None
        if rect.right < PLAY_WIDTH // 2 or rect.bottom < PLAY_HEIGHT // 2:
            return None
        return Client(hwnd, pid.value, origin.x, origin.y, rect.right, rect.bottom)

    def target_at(self, point, client):
        # 找该桌面像素最上方的窗口，将其顶层窗口句柄与选区所属窗口比较。
        handle = self.user.WindowFromPoint(wintypes.POINT(*point))
        return bool(handle and self.user.GetAncestor(handle, 2) == client.handle)

    def cursor(self):
        point = wintypes.POINT()
        if not self.user.GetCursorPos(ctypes.byref(point)):
            return None
        return point.x, point.y

    def move(self, point):
        if not self.user.SetCursorPos(*point):
            raise OSError('Windows refused the pointer move')

    def button(self, flag):
        # 通过 SendInput 向系统发送一次按键事件，flag 区分左键按下和抬起。
        event = Input(0, MouseInput(0, 0, 0, flag, 0, 0))
        if self.user.SendInput(1, ctypes.byref(event), ctypes.sizeof(event)) != 1:
            raise OSError('Windows refused mouse input. Keep both programs at the same privilege level.')


def drag_points(start, end, steps=4):
    # 沿直线均匀插值，返回包含首尾的 steps + 1 个整数像素点。
    x, y = start
    dx, dy = end[0] - x, end[1] - y
    return [(round(x + dx * i / steps), round(y + dy * i / steps)) for i in range(steps + 1)]


def swipe(control, client, path):
    if not all(0 <= x < PLAY_WIDTH and 58 <= y < PLAY_HEIGHT for x, y in path):
        return False
    pixels = drag_points(*(client.screen_point(point) for point in path))
    if (control.key_down(VK_LEFT_BUTTON) or control.stop_requested()
            or control.client() != client
            or not all(control.target_at(point, client) for point in pixels)):
        return False
    control.move(pixels[0])
    if (control.key_down(VK_LEFT_BUTTON) or control.stop_requested()
            or control.client() != client or not control.target_at(pixels[0], client)):
        return False

    try:
        control.button(LEFT_DOWN)
        for old, point in zip(pixels, pixels[1:]):
            time.sleep(0.010)
            if (control.stop_requested() or control.client() != client
                    or not control.target_at(point, client) or control.cursor() != old):
                return False
            control.move(point)
        # The last SDL mouse-motion event gets one more frame before the release.
        time.sleep(0.012)
        return True
    finally:
        control.button(LEFT_UP)


def run(args):
    import cv2
    import mss
    import numpy as np

    from autoplay import Detector, SwipePlanner

    control = Windows()
    detector = Detector(args.weights.resolve(), args.device, args.imgsz)
    detector.detect(np.zeros((PLAY_HEIGHT, PLAY_WIDTH, 3), dtype=np.uint8))
    player = None
    planner = SwipePlanner()
    f8_was_down = False
    elapsed = 0.0
    swipes = 0
    print('Focus the standalone Orchard Rush window. F8 toggles AI, F12 exits.', flush=True)
    print('In the game, press Space to start a round.', flush=True)
    with mss.mss() as capture:
        monitors = capture.monitors[1:]
        while not control.stop_requested():
            cycle = time.perf_counter()
            current = control.client()
            f8 = control.key_down(VK_F8)
            if player is not None and current != player:
                player = None
                print('AI paused. Refocus the game and press F8 to resume.', flush=True)
            if f8 and not f8_was_down and current is not None:
                if player is not None:
                    player = None
                    print('AI paused.', flush=True)
                elif any(current.fits(monitor) for monitor in monitors):
                    player = current
                    planner = SwipePlanner()
                    print('AI active.', flush=True)
                else:
                    print('Move the entire game window onto a monitor and press F8 again.', flush=True)
            f8_was_down = f8
            if player is None:
                time.sleep(0.025)
                continue
            snapshot = np.asarray(capture.grab(player.region()))[:, :, :3]
            frame = cv2.resize(snapshot, (PLAY_WIDTH, PLAY_HEIGHT)) if snapshot.shape[:2] != (
                PLAY_HEIGHT, PLAY_WIDTH) else np.ascontiguousarray(snapshot)
            boxes = detector.detect(frame)
            path = planner.plan(boxes, round(cycle * 60), frame.shape)
            if path is not None:
                if swipe(control, player, path):
                    swipes += 1
                else:
                    player = None
                    print('AI paused after an interrupted mouse action. Press F8 to resume.', flush=True)
            time.sleep(max(0, (1 / 30) - (time.perf_counter() - cycle)))
            elapsed += time.perf_counter() - cycle
            if elapsed >= args.seconds:
                break
    print(f'Native AI stopped after {elapsed:.1f} active seconds, {swipes} completed mouse swipes.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, default=Path(__file__).resolve().parent / 'weights' / 'best.pt')
    parser.add_argument('--device', help='CUDA index or cpu; defaults to GPU when available')
    parser.add_argument('--imgsz', type=int, default=512)
    parser.add_argument('--seconds', type=float, default=75, help='Maximum total armed time')
    args = parser.parse_args()
    if sys.platform != 'win32':
        parser.error('Native desktop playback requires Windows. Use autoplay.py on other systems.')
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.imgsz <= 0:
        parser.error('--seconds and --imgsz must be positive')
    try:
        run(args)
    except KeyboardInterrupt:
        print('Native AI stopped.')


if __name__ == '__main__':
    main()
