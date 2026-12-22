"""Separate game process with a pixel capture and virtual mouse interface."""

import multiprocessing as mp
import time
import traceback
from collections import deque

import numpy as np
import pygame as pg

from game import DIFFICULTIES, FIELD, FPS, HEIGHT, THEMES, WIDTH, Orchard


class GameWindowClosed(RuntimeError):
    """The game window was closed or Escape was pressed."""


def _enqueue_swipe(queue, start, end):
    queue.append([pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=start)])
    previous = start
    for step in range(1, 4):
        point = tuple(round(a + (b - a) * step / 3) for a, b in zip(start, end))
        movement = pg.event.Event(pg.MOUSEMOTION, pos=point, buttons=(1, 0, 0),
                                  rel=(point[0] - previous[0], point[1] - previous[1]))
        queue.append([movement])
        previous = point
    queue[-1].append(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=end))


def _step(game, queue):
    if queue and not game.finished:
        for event in queue.popleft():
            game.mouse(event)
    game.step()


def _run_game(connection, shared, difficulty, theme, seed, seconds, visible, realtime):
    pg.font.init()
    if visible:
        pg.display.init()
        screen = pg.display.set_mode((WIDTH, HEIGHT))
        pg.display.set_caption('Orchard Rush - AI')
    else:
        screen = pg.Surface((WIDTH, HEIGHT), depth=32)
    game = Orchard(difficulty, theme, seed, seconds)
    frames = np.frombuffer(shared, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
    events = deque()
    step_seconds = 1 / FPS
    last_drawn = -1
    connection.send(('ready', None))
    next_tick = time.perf_counter() + step_seconds
    while True:
        if visible and any(event.type == pg.QUIT or
                           (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE)
                           for event in pg.event.get()):
            connection.send(('closed', None))
            return

        if realtime and not game.finished:
            now = time.perf_counter()
            while next_tick <= now and not game.finished:
                _step(game, events)
                next_tick += step_seconds

        if visible and last_drawn != game.tick:
            game.draw(screen)
            pg.display.flip()
            last_drawn = game.tick

        timeout = max(0, next_tick - time.perf_counter()) if realtime and not game.finished else step_seconds
        if not connection.poll(timeout):
            continue

        operation, data = connection.recv()
        if operation == 'close':
            return
        if operation == 'frame':
            if not realtime:
                for _ in range(data):
                    if game.finished:
                        break
                    _step(game, events)
            if last_drawn != game.tick:
                game.draw(screen)
                if visible:
                    pg.display.flip()
                last_drawn = game.tick
            # Pygame exposes a width-first RGB buffer. The detector gets BGR.
            pixels = pg.surfarray.pixels3d(screen)
            frames[:] = pixels.transpose(1, 0, 2)[:, :, ::-1]
            del pixels
            connection.send(('result', (game.tick, game.finished)))
        elif operation == 'swipe':
            accepted = not (events or game.finished)
            if accepted:
                _enqueue_swipe(events, *data)
            connection.send(('result', accepted))
        elif operation == 'metrics':
            connection.send(('result', game.stats() if game.finished else None))


def _game_worker(connection, shared, *settings):
    try:
        _run_game(connection, shared, *settings)
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        try:
            connection.send(('error', traceback.format_exc()))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        connection.close()
        pg.quit()


class GameSession:
    """Capture displayed pixels and drag the virtual mouse in an isolated game."""

    def __init__(self, difficulty, theme, seed, seconds, *, visible=False, realtime=False):
        if difficulty not in DIFFICULTIES or theme not in THEMES or seconds <= 0:
            raise ValueError('Choose a valid difficulty, theme, and positive duration.')
        self.tick = 0
        self._settings = (difficulty, theme, seed, seconds, visible, realtime)
        self._connection = None
        self._process = None
        self._buffer = None

    def __enter__(self):
        if self._process is not None:
            raise RuntimeError('Game session has already started.')
        context = mp.get_context('spawn')
        shared = context.RawArray('B', WIDTH * HEIGHT * 3)
        connection, worker_connection = context.Pipe()
        process = context.Process(target=_game_worker, args=(worker_connection, shared, *self._settings),
                                  name='Orchard Rush game', daemon=True)
        try:
            process.start()
        except BaseException:
            connection.close()
            raise
        finally:
            worker_connection.close()
        self._connection = connection
        self._process = process
        self._buffer = np.frombuffer(shared, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
        self.tick = 0
        try:
            self._receive('ready')
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _receive(self, expected):
        if not self._connection.poll(15):
            raise TimeoutError('The game process did not respond within 15 seconds.')
        try:
            status, data = self._connection.recv()
        except (BrokenPipeError, EOFError) as error:
            raise GameWindowClosed('Game process closed.') from error
        if status == 'closed':
            raise GameWindowClosed('Game window closed.')
        if status == 'error':
            raise RuntimeError(f'Game process failed:\n{data}')
        if status != expected:
            raise RuntimeError(f'Expected game response {expected!r}, received {status!r}.')
        return data

    def _request(self, operation, data=None):
        if self._connection is None:
            raise RuntimeError('Use GameSession inside its context manager.')
        try:
            self._connection.send((operation, data))
        except (BrokenPipeError, EOFError) as error:
            # The child may already have delivered a close or failure message.
            if self._connection.poll(0):
                return self._receive('result')
            raise GameWindowClosed('Game process closed.') from error
        return self._receive('result')

    def frame(self, advance=2):
        """Return the current BGR image and whether the round has finished."""
        if not isinstance(advance, int) or advance < 0:
            raise ValueError('The number of simulated ticks must be a nonnegative integer.')
        self.tick, finished = self._request('frame', advance)
        return self._buffer.copy(), finished

    def swipe(self, start, end):
        """Queue one four-tick left-button drag. Return False if one is pending."""
        start, end = tuple(round(v) for v in start), tuple(round(v) for v in end)
        if not (FIELD.collidepoint(start) and FIELD.collidepoint(end)) or start == end:
            return False
        return self._request('swipe', (start, end))

    def metrics(self):
        """Return aggregate results once the game clock expires."""
        result = self._request('metrics')
        if result is None:
            raise RuntimeError('Metrics are only available after the round.')
        return result

    def close(self):
        if self._process is None:
            return
        try:
            if self._process.is_alive():
                self._connection.send(('close', None))
        except (BrokenPipeError, EOFError):
            pass
        finally:
            self._connection.close()
            self._process.join(timeout=2)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=2)
            if not self._process.is_alive():
                self._process.close()
            self._connection = self._process = self._buffer = None
