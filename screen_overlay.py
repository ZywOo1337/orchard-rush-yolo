"""Click-through detection boxes drawn over the Windows game board."""

import ctypes
import time
from threading import Event, Thread

from screen_policy import (BOMB_CONFIDENCE, FRUIT_CONFIDENCE, ROTATING_FRUITS,
                           WEAK_FRUIT_CONFIDENCE, distinct_fruits)


LABELS = {
    'banana': '香蕉', 'bomb': '炸弹', 'coconut': '椰子', 'greenapple': '青苹果', 'kiwi': '猕猴桃',
    'lemon': '柠檬', 'mango': '芒果', 'orange': '橙子', 'peach': '桃子', 'pineapple': '菠萝',
    'pomegranate': '石榴', 'watermelon': '西瓜',
}
MAX_DISPLAY_AGE = .20
BOX_HOLD_SECONDS = .20
LABEL_HOLD_SECONDS = 1.25
MAX_PROJECT_SECONDS = .085
TRANSPARENT = 0x030201


class DetectionOverlay:
    def __init__(self, enabled=True):
        self._region = None
        self._frame = None
        self._stop = Event()
        self._thread = Thread(target=self._run, name='Plix detection overlay', daemon=True) if enabled else None

    def __enter__(self):
        if self._thread is not None:
            self._thread.start()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()

    def close(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()

    def hide(self):
        self._region = None
        self._frame = None

    def activate(self, region):
        if region is not self._region:
            self._frame = None
            self._region = region

    def show(self, region, shape, boxes, captured_at):
        if self._thread is not None and not self._stop.is_set():
            self.activate(region)
            self._frame = (region, shape, boxes, captured_at)

    def _run(self):
        try:
            import pywintypes
            import win32con as con
            import win32gui as gui
        except ImportError as error:
            print(f'识别框叠层不可用：{error}', flush=True)
            return

        hwnd = font = clear = None
        atom = None
        active_region = None
        boxes = ()
        caption = 'YOLO · 等待水果'

        def paint(hwnd, message, wparam, lparam):
            if message != con.WM_PAINT:
                return gui.DefWindowProc(hwnd, message, wparam, lparam)
            dc, state = gui.BeginPaint(hwnd)
            try:
                gui.FillRect(dc, state[2], clear)
                old_font = gui.SelectObject(dc, font)
                old_brush = gui.SelectObject(dc, gui.GetStockObject(con.NULL_BRUSH))
                try:
                    for rect, title, color in boxes:
                        _draw_box(gui, con, dc, rect, title, color)
                    _, _, width, height = gui.GetClientRect(hwnd)
                    banner_top = 10 if active_region is None or active_region.board_locked else round(height * .22)
                    _draw_badge(gui, con, dc, caption, width // 2, banner_top, 0xffffff, centered=True)
                finally:
                    gui.SelectObject(dc, old_font)
                    gui.SelectObject(dc, old_brush)
            finally:
                gui.EndPaint(hwnd, state)
            return 0

        try:
            set_dpi = ctypes.windll.user32.SetThreadDpiAwarenessContext
            set_dpi.argtypes, set_dpi.restype = (ctypes.c_void_p,), ctypes.c_void_p
            set_dpi(ctypes.c_void_p(-4))
            instance = gui.GetModuleHandle(None)
            window_class = gui.WNDCLASS()
            window_class.hInstance = instance
            window_class.lpszClassName = f'PlixDetectionOverlay_{id(self)}'
            window_class.lpfnWndProc = paint
            atom = gui.RegisterClass(window_class)
            style = (con.WS_EX_LAYERED | con.WS_EX_TRANSPARENT | con.WS_EX_TOOLWINDOW
                     | con.WS_EX_NOACTIVATE | con.WS_EX_TOPMOST)
            hwnd = gui.CreateWindowEx(style, atom, 'Plix 识别框', con.WS_POPUP, 0, 0, 1, 1, 0, 0, instance, None)
            gui.SetLayeredWindowAttributes(hwnd, TRANSPARENT, 255, con.LWA_COLORKEY)
            clear = gui.CreateSolidBrush(TRANSPARENT)
            typeface = gui.LOGFONT()
            typeface.lfFaceName, typeface.lfHeight, typeface.lfWeight = 'Microsoft YaHei UI', -21, 700
            font = gui.CreateFontIndirect(typeface)
            previous = None
            last_boxes = ()
            velocities = ()
            last_seen = float('-inf')
            next_layer_check = 0.0
            while not self._stop.is_set():
                now = time.perf_counter()
                region = self._region
                frame = self._frame
                if region is not active_region:
                    active_region = region
                    previous = None
                    last_boxes = ()
                    velocities = ()
                    last_seen = float('-inf')
                    if region is None:
                        gui.ShowWindow(hwnd, con.SW_HIDE)
                    else:
                        gui.SetWindowPos(hwnd, con.HWND_TOPMOST, region.left, region.top, region.width, region.height,
                                         con.SWP_NOACTIVATE | con.SWP_SHOWWINDOW | con.SWP_NOOWNERZORDER)
                        gui.InvalidateRect(hwnd, None, False)
                if region is not None and now >= next_layer_check:
                    next_layer_check = now + .20
                    if not gui.GetWindowLong(hwnd, con.GWL_EXSTYLE) & con.WS_EX_TOPMOST:
                        # Windows can lower a background popup when the browser receives input.
                        gui.SetWindowPos(hwnd, con.HWND_TOPMOST, 0, 0, 0, 0,
                                         con.SWP_NOACTIVATE | con.SWP_NOMOVE | con.SWP_NOSIZE | con.SWP_NOOWNERZORDER)
                if frame is not previous:
                    previous = frame
                    if frame is not None and frame[0] is region and now - frame[3] <= MAX_DISPLAY_AGE:
                        found = tuple(_visible_boxes(region, frame[1], frame[2]))
                        if found:
                            velocities = _box_velocities(last_boxes, found, frame[3] - last_seen)
                            last_boxes, last_seen = found, frame[3]
                age = now - last_seen
                visible = _project_boxes(last_boxes, velocities, age) if age <= BOX_HOLD_SECONDS else ()
                names = ()
                if age <= LABEL_HOLD_SECONDS:
                    names = tuple(dict.fromkeys(title.rsplit(' ', 1)[0] for _, title, _ in last_boxes))
                title = ('YOLO · ' + '   '.join(names[:4])) if names else 'YOLO · 等待水果'
                if region is not None and (visible != boxes or title != caption):
                    boxes, caption = visible, title
                    gui.InvalidateRect(hwnd, None, False)
                gui.PumpWaitingMessages()
                self._stop.wait(.016)
        except (OSError, pywintypes.error) as error:
            print(f'识别框叠层不可用：{error}', flush=True)
        finally:
            if hwnd:
                gui.DestroyWindow(hwnd)
            if font:
                gui.DeleteObject(font)
            if clear:
                gui.DeleteObject(clear)
            if atom:
                gui.UnregisterClass(window_class.lpszClassName, instance)


def _visible_boxes(region, shape, detections):
    sx, sy = region.width / shape[1], region.height / shape[0]
    # 和轨迹规划采用相同的去重方式。一颗水果只显示一个名称，炸弹单独保留并最后绘制。
    fruits, bombs = [], []
    for item in detections:
        floor = WEAK_FRUIT_CONFIDENCE if item.label in ROTATING_FRUITS else BOMB_CONFIDENCE
        if item.confidence >= floor:
            group = bombs if item.label == 'bomb' else fruits
            group.append((item.label, item.rect, item.confidence))
    for label, (x1, y1, x2, y2), confidence in distinct_fruits(fruits) + bombs:
        x1, x2 = (max(1, min(region.width - 2, round(x * sx))) for x in (x1, x2))
        y1, y2 = (max(1, min(region.height - 2, round(y * sy))) for y in (y1, y2))
        if x1 >= x2 or y1 >= y2:
            continue
        color = 0x5951ff if label == 'bomb' else 0x57d8ff if confidence < FRUIT_CONFIDENCE else 0xa4f562
        yield (x1, y1, x2, y2), f'{LABELS.get(label, label)} {confidence:.0%}', color


def _box_velocities(previous, current, elapsed):
    if not .012 <= elapsed <= .15:
        return ((0, 0),) * len(current)
    matches = []
    for i, (rect, title, _) in enumerate(current):
        x1, y1, x2, y2 = rect
        for j, (old, old_title, _) in enumerate(previous):
            if title.rsplit(' ', 1)[0] != old_title.rsplit(' ', 1)[0]:
                continue
            dx = (x1 + x2 - old[0] - old[2]) * .5
            dy = (y1 + y2 - old[1] - old[3]) * .5
            distance = abs(dx) + abs(dy)
            if distance <= max(x2 - x1, y2 - y1):
                matches.append((distance, i, j, dx / elapsed, dy / elapsed))
    velocities = [(0, 0)] * len(current)
    used_current, used_previous = set(), set()
    for _, i, j, vx, vy in sorted(matches):
        if i not in used_current and j not in used_previous:
            velocities[i] = (vx, vy)
            used_current.add(i)
            used_previous.add(j)
    return velocities


def _project_boxes(boxes, velocities, age):
    elapsed = min(MAX_PROJECT_SECONDS, max(0, age))
    shifted = []
    for (rect, title, color), (vx, vy) in zip(boxes, velocities):
        x1, y1, x2, y2 = rect
        limit = .75 * max(x2 - x1, y2 - y1)
        dx = round(max(-limit, min(limit, vx * elapsed)))
        dy = round(max(-limit, min(limit, vy * elapsed)))
        shifted.append(((x1 + dx, y1 + dy, x2 + dx, y2 + dy), title, color))
    return tuple(shifted)


def _draw_box(gui, con, dc, rect, title, color):
    pen = gui.CreatePen(con.PS_SOLID, 3, color)
    old_pen = gui.SelectObject(dc, pen)
    try:
        gui.Rectangle(dc, *rect)
    finally:
        gui.SelectObject(dc, old_pen)
        gui.DeleteObject(pen)

    x, top = rect[:2]
    _, height = gui.GetTextExtentPoint32(dc, title)
    _draw_badge(gui, con, dc, title, x, max(0, top - height - 8), color)


def _draw_badge(gui, con, dc, title, x, y, color, *, centered=False):
    width, height = gui.GetTextExtentPoint32(dc, title)
    if centered:
        x -= (width + 16) // 2
    background = gui.CreateSolidBrush(0x2a2317)
    try:
        gui.FillRect(dc, (x, y, x + width + 16, y + height + 8), background)
    finally:
        gui.DeleteObject(background)
    gui.SetTextColor(dc, color)
    gui.SetBkMode(dc, con.TRANSPARENT)
    gui.DrawText(dc, title, -1, (x + 8, y + 4, x + width + 8, y + height + 4),
                 con.DT_LEFT | con.DT_SINGLELINE | con.DT_NOPREFIX)
