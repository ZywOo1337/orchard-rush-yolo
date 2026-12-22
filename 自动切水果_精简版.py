"""自动切水果汇报版。保留在项目根目录运行，复用原项目的识别、跟踪和避弹函数。
游戏前台按 F8 开始或暂停。默认会控制鼠标，启动时加 --dry-run 可只看识别和规划。
"""
import sys
import time
import cv2
import screen_autoplay as game
from autoplay import Detector


def main(dry_run=False):
    # 01 加载模型。YOLO 找水果和炸弹，局部模型复核碎片，另一个网络检查刀路。
    cv2.setNumThreads(2)
    model = Detector(game.LEARNED_WEIGHTS, None, 576, confidence=game.WEAK_FRUIT_CONFIDENCE)
    model.warm_screen()
    if game.load_reviewer() is None:
        raise FileNotFoundError("缺少水果复核模型 weights/fruit_check.onnx")
    profile = game.GuardProfile.load(game.DEFAULT_GUARD_PROFILE, game.VERIFIER_WEIGHTS)
    guard = game.BombPatchVerifier(game.VERIFIER_WEIGHTS, model.device, guard_profile=profile)

    # 02 后台截图和推理。model.detect 每次输出类别、置信度和矩形框。
    with (game.FullscreenControl() as screen, game.DetectionOverlay() as overlay,
          game.LatestScreenCapture(with_overlay=overlay) as camera,
          game._LatestInference(camera, model.detect) as ai):
        print("只检测，不移动鼠标。" if dry_run else "实机模式，会控制鼠标。")
        print("切到 Plix 游戏，按 F8 开始或暂停，Ctrl+C 退出。")
        previous_region = None
        while True:
            # 03 按 F8 后，poll 检查前台窗口，按木板颜色和宽高比自动选区。
            screen.poll()
            region = screen.region if screen.armed else None
            if region is not previous_region:
                camera.select(region)
                ai.select(region)
                overlay.activate(region)
                planner = game.ScreenSwipePlanner(bomb_verifier=guard)  # 换区后清空旧轨迹
                stats = game._RunStats()
                last_time, guard_time = 0.0, 0.007
                previous_region = region
            if region is None:
                time.sleep(0.02)
                continue

            # 04 只取更新的画面。补检桃子，去掉可疑碎片，保留炸弹用于避障。
            sample = ai.latest(after=last_time, timeout=0.025)
            if sample is None:
                continue
            frame, original = sample.pixels, sample.source_shape
            last_time = sample.captured_at
            boxes = game._game_detections(sample.detections, game.FRUIT_LABELS, game.BOMB_LABELS, frame)
            overlay.show(region, frame.shape, boxes, last_time)

            # 05 从截图到划过水果有延迟。把这段时间换成每秒 60 个刻度，提前瞄准。
            age = time.perf_counter() - last_time
            if age > game.MAX_TARGET_AGE:
                continue
            tick = round(last_time * 60)
            lead = (age + guard_time + stats.midpoint_seconds) * 60
            lead = min(game.MAX_TARGET_AGE * 60, max(1, lead))
            cursor = game.scale_cursor(screen.local_cursor(), original, frame.shape)

            # 06 检查两个端点是否在选区内，整条线是否避开游戏暂停按钮。
            def safe(start, end):
                points = game.screen_path((start, end), frame.shape, original)
                return (all(region.owns_local_point(p) for p in points)
                        and game.avoids_controls(start, end, frame.shape))

            # 07 plan 合并重复框，结合帧差和中心位移排除静止果汁，再预测果弹位置。
            # 找不到安全路线就等待下一帧。因此有识别框也可能不出刀。
            path = planner.plan(boxes, tick, frame.shape, frame=frame, lead_ticks=lead,
                                cursor=cursor, accept_path=safe)
            if path is None or cursor is None or dry_run:
                continue

            # 08 出刀前再次检查。新截图用于修正位置，复查失败就取消本刀。
            approved, guard_time = game._check_swipe(
                camera, planner, path, cursor, last_time, guard_time, stats, safe, guard,
                fallback_frame=frame)
            if approved is None:
                continue
            checked, started = approved
            planner.apply_refreshed_path(path, checked)

            # 09 把工作图坐标还原到原选区。普通水果按住左键分段拖动，石榴可连切。
            burst = planner.approved_burst
            points = game.screen_path(burst or checked, frame.shape, original)
            if burst:
                done = screen.swipe_chain(points, expected_region=region)
            else:
                done = screen.swipe(*points, expected_region=region)

            # 10 鼠标真正完成拖动后才登记，避免把取消的刀路当成已经切过。
            if done:
                strokes = len(points) - 1
                impact = stats.record_midpoint(screen, started, strokes)
                planner.confirm_swipe(checked, tick, strokes=strokes, impact_tick=impact)


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)
