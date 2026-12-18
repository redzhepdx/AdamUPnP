"""Dataset reviewer: playback state (`Reviewer`) and its pygame window (`ReviewWindow`).

`Reviewer` holds what the keys change (filter, episode, frame, speed, pause, flags) and draws
nothing, so key handling works without a display. `ReviewWindow` draws one state: header, the
cameras, a bar coloured by who acted, the action plot and the hand height plot.
"""

from bisect import bisect_left
from pathlib import Path

import numpy as np
import pygame

from adamu_pnp.data.dataset_review import (
    CAMERAS,
    FPS,
    Episode,
    ReviewDataset,
    filter_indices,
    read_flags,
    write_flags,
)

SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0)
FILTER_KEYS = {
    pygame.K_0: "all",
    pygame.K_1: "manual",
    pygame.K_2: "corrections",
    pygame.K_3: "flagged",
}
HELP = (
    "Right/N next   Left/P prev   Space pause   ,/. step   Up/Down speed   F flag/unflag   G go to #   Esc quit",
    "Show: 0 all   1 manual demos   2 policy corrections   3 flagged",
)
CAM_SIZE = 384  # each camera on screen [px]
MARGIN = 16
HEADER_H = 90
WIDTH = len(CAMERAS) * (CAM_SIZE + MARGIN) + MARGIN
BAR_Y = HEADER_H + CAM_SIZE + 12
PLOT_Y = BAR_Y + 60
PLOT_H = 150
HEIGHT = PLOT_Y + PLOT_H + 80
AGENTS = {
    0: ("policy acts", (80, 220, 110)),
    1: ("recovery agent acts", (255, 160, 50)),
    2: ("scripted retreat", (130, 130, 130)),
    3: ("human drives", (90, 170, 255)),
}
ACTION_COLORS = ((235, 90, 90), (90, 210, 120), (100, 150, 255), (240, 220, 90))
WHITE, GREY, YELLOW, RED = (255, 255, 255), (180, 180, 180), (255, 255, 0), (255, 90, 90)


class Reviewer:
    """Review state: which episode, which frame, which flags, and the keys that change them."""

    def __init__(self, dataset: ReviewDataset, flags_path: Path) -> None:
        """Open the first episode.

        Args:
            dataset: Source of records and decoded episodes.
            flags_path: JSON file of flagged episode indices, rewritten on every change.
        """
        self.dataset, self.flags_path = dataset, flags_path
        self.flagged = read_flags(flags_path)
        self.mode_filter = "all"
        self.order = filter_indices(dataset.records, "all", self.flagged)
        self.cursor, self.speed_index, self.paused, self.pos = 0, SPEEDS.index(1.0), False, 0.0
        self.goto: str | None = None  # digits typed after G, None when not typing
        self.quit = False
        self.episode = self.load()

    @property
    def index(self) -> int:
        """Episode index shown now."""
        return self.order[self.cursor]

    @property
    def frame(self) -> int:
        """Frame shown now."""
        return min(int(self.pos), len(self.episode.action) - 1)

    def load(self) -> Episode:
        """Decode the current episode and start decoding its neighbours."""
        episode = self.dataset.get(self.index)

        for neighbour in (self.cursor + 1, self.cursor - 1):
            self.dataset.prefetch(self.order[neighbour % len(self.order)])

        return episode

    def show(self, cursor: int) -> None:
        """Switch to a position of the filtered list and restart playback.

        Args:
            cursor: Position in `order`; wraps around at both ends.
        """
        self.cursor = cursor % len(self.order)
        self.pos = 0.0
        self.episode = self.load()

    def set_filter(self, mode: str) -> None:
        """Change the filter and stay at (or just after) the current episode.

        Args:
            mode: A key of FILTERS.
        """
        order = filter_indices(self.dataset.records, mode, self.flagged)

        if not order:
            return

        cursor = min(bisect_left(order, self.index), len(order) - 1)
        self.mode_filter, self.order = mode, order
        self.show(cursor)

    def toggle_flag(self) -> None:
        """Flag or unflag the shown episode and save the flags."""
        self.flagged ^= {self.index}
        write_flags(self.flags_path, self.flagged)

    def key_down(self, key: int) -> None:
        """Apply one key press.

        Args:
            key: pygame key code.
        """

        if self.goto is not None:
            self.goto_key(key)
        elif key in (pygame.K_RIGHT, pygame.K_n):
            self.show(self.cursor + 1)
        elif key in (pygame.K_LEFT, pygame.K_p):
            self.show(self.cursor - 1)
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key in (pygame.K_COMMA, pygame.K_PERIOD):
            self.paused = True
            step = 1 if key == pygame.K_PERIOD else -1
            self.pos = float(np.clip(self.frame + step, 0, len(self.episode.action) - 1))
        elif key in (pygame.K_UP, pygame.K_DOWN):
            step = 1 if key == pygame.K_UP else -1
            self.speed_index = int(np.clip(self.speed_index + step, 0, len(SPEEDS) - 1))
        elif key in FILTER_KEYS:
            self.set_filter(FILTER_KEYS[key])
        elif key == pygame.K_f:
            self.toggle_flag()
        elif key == pygame.K_g:
            self.goto = ""
        elif key == pygame.K_ESCAPE:
            self.quit = True

    def goto_key(self, key: int) -> None:
        """Key press while the go-to digits are being typed.

        Args:
            key: pygame key code.
        """

        if pygame.K_0 <= key <= pygame.K_9:
            self.goto += str(key - pygame.K_0)
        elif key == pygame.K_BACKSPACE:
            self.goto = self.goto[:-1]
        elif key == pygame.K_ESCAPE:
            self.goto = None
        elif key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            typed, self.goto = self.goto, None

            if typed and int(typed) in self.dataset.records:
                self.mode_filter = "all"
                self.order = filter_indices(self.dataset.records, "all", self.flagged)
                self.show(self.order.index(int(typed)))

    def update(self, dt: float) -> None:
        """Advance playback; the episode loops at its end.

        Args:
            dt: Seconds since the last call.
        """

        if self.paused:
            return

        self.pos += dt * FPS * SPEEDS[self.speed_index]

        if self.pos >= len(self.episode.action):
            self.pos = 0.0


class ReviewWindow:
    """The pygame window: draws a `Reviewer`'s state and forwards key events to it."""

    def __init__(self, reviewer: Reviewer, title: str) -> None:
        """Open the window.

        Args:
            reviewer: State to draw and to send key events to.
            title: Window title.
        """
        self.reviewer = reviewer
        pygame.init()
        pygame.display.set_caption(title)
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.fonts = {size: pygame.font.Font(None, size) for size in (22, 28, 40)}

    def pump(self) -> bool:
        """Send the window's key events to the reviewer.

        Returns:
            False once the user quit (Esc or the close button).
        """

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.reviewer.quit = True
            elif event.type == pygame.KEYDOWN:
                self.reviewer.key_down(event.key)

        return not self.reviewer.quit

    def text(
        self, text: str, position: tuple[int, int], size: int, color: tuple[int, int, int]
    ) -> None:
        """Draw one line of text.

        Args:
            text: The text.
            position: Top-left pixel (x, y).
            size: Font size key of `self.fonts`.
            color: RGB.
        """
        self.screen.blit(self.fonts[size].render(text, True, color), position)

    def plot(
        self,
        series: np.ndarray,
        box: tuple[int, int, int, int],
        limits: tuple[float, float],
        title: str,
    ) -> None:
        """Draw (T, C) series as lines in a box, with a cursor at the current frame.

        Args:
            series: (T, C) values, C at most 4.
            box: (x, y, width, height) [px].
            limits: (low, high) value range of the box.
            title: Text above the box.
        """
        x, y, width, height = box
        pygame.draw.rect(self.screen, (32, 32, 38), (x, y + 22, width, height - 22))
        self.text(title, (x, y), 22, GREY)
        steps = len(series)
        xs = x + (np.arange(steps) + 0.5) * width / steps

        for column, color in zip(range(series.shape[1]), ACTION_COLORS):
            scaled = (series[:, column] - limits[0]) / (limits[1] - limits[0])
            ys = np.clip(y + height - scaled * (height - 22), y + 22, y + height)

            if steps > 1:
                pygame.draw.lines(self.screen, color, False, list(zip(xs.tolist(), ys.tolist())), 2)

        cursor = xs[self.reviewer.frame]
        pygame.draw.line(self.screen, WHITE, (cursor, y + 22), (cursor, y + height), 2)

    def draw_header(self) -> None:
        """Draw the episode's description and flag state."""
        reviewer = self.reviewer
        record = reviewer.dataset.records[reviewer.index]
        params = record["params"]
        flag = "   FLAGGED" if reviewer.index in reviewer.flagged else ""
        self.text(
            f"episode {reviewer.index}   ({reviewer.cursor + 1}/{len(reviewer.order)} in "
            f"'{reviewer.mode_filter}')   {len(reviewer.flagged)} flagged{flag}",
            (MARGIN, 12),
            40,
            RED if flag else WHITE,
        )
        self.text(
            f"{params.get('source')}   {params.get('batch')}   {params.get('scene')}   seed "
            f"{record['seed']}   {record['length'] / FPS:.1f} s   "
            f"{reviewer.dataset.split_of.get(reviewer.index, 'in no split')}",
            (MARGIN, 52),
            28,
            GREY,
        )

    def draw(self) -> None:
        """Draw the whole window and present it."""
        reviewer = self.reviewer
        episode, frame = reviewer.episode, reviewer.frame
        steps, width = len(episode.action), WIDTH - 2 * MARGIN
        self.screen.fill((18, 18, 22))
        self.draw_header()

        for column, camera in enumerate(CAMERAS):
            image = episode.frames[camera][frame]
            surface = pygame.image.frombuffer(image.tobytes(), image.shape[1::-1], "RGB")
            x = MARGIN + column * (CAM_SIZE + MARGIN)
            self.screen.blit(pygame.transform.scale(surface, (CAM_SIZE, CAM_SIZE)), (x, HEADER_H))
            self.text(camera, (x + 8, HEADER_H + 6), 28, YELLOW)

        for step, agent in enumerate(episode.agent_id):
            x0, x1 = width * step // steps, width * (step + 1) // steps
            color = AGENTS[int(agent)][1]
            pygame.draw.rect(self.screen, color, (MARGIN + x0, BAR_Y, max(x1 - x0, 1), 20))

        cursor = MARGIN + width * (frame + 0.5) / steps
        pygame.draw.line(self.screen, WHITE, (cursor, BAR_Y - 4), (cursor, BAR_Y + 24), 2)

        for slot, agent in enumerate(sorted({int(a) for a in episode.agent_id})):
            name, color = AGENTS[agent]
            self.text(name, (MARGIN + slot * 230, BAR_Y + 28), 22, color)

        half = (width - MARGIN) // 2
        self.plot(episode.action, (MARGIN, PLOT_Y, half, PLOT_H), (-1.0, 1.0), "dx, dy, dz, jaw")
        height = episode.state[:, 9:10]
        low, high = float(height.min()), float(height.max())
        pad = max(high - low, 0.01) * 0.1
        self.plot(
            height,
            (2 * MARGIN + half, PLOT_Y, half, PLOT_H),
            (low - pad, high + pad),
            f"hand height z [m]  ({low:.3f} .. {high:.3f})",
        )
        speed = f"{SPEEDS[reviewer.speed_index]:g}x{'  PAUSED' if reviewer.paused else ''}"
        self.text(f"step {frame}/{steps - 1}   {speed}", (MARGIN, PLOT_Y + PLOT_H + 6), 28, WHITE)

        if reviewer.goto is not None:
            self.text(f"Go to episode: {reviewer.goto}_", (MARGIN, HEADER_H + 40), 40, YELLOW)

        for row, line in enumerate(HELP):
            self.text(line, (MARGIN, HEIGHT - 44 + row * 20), 22, GREY)

        pygame.display.flip()

    def close(self) -> None:
        """Close the window."""
        pygame.quit()
