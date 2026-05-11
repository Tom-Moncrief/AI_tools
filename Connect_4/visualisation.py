from __future__ import annotations

from typing import Iterable, List, Sequence

import numpy as np
import pygame

from config import COLS, ROWS
from game import Connect4Board, EMPTY, PLAYER_ONE, PLAYER_TWO


BACKGROUND = (13, 18, 28)
PANEL_BG = (20, 28, 42)
BOARD_BG = (34, 53, 77)
BOARD_HOLE = (14, 22, 34)
GRID_LINE = (65, 89, 125)
TEXT = (236, 242, 247)
MUTED = (166, 181, 200)
BLUE = (64, 150, 255)
RED = (255, 93, 93)
GOLD = (250, 208, 78)
GREEN = (94, 215, 148)


def piece_color(player: int) -> tuple[int, int, int]:
    if player == PLAYER_ONE:
        return RED
    if player == PLAYER_TWO:
        return BLUE
    return BOARD_HOLE


def confidence_tint(color: tuple[int, int, int], confidence: float) -> tuple[int, int, int]:
    confidence = max(0.0, min(1.0, confidence))
    return tuple(int(channel * (0.55 + 0.45 * confidence) + 255 * 0.15 * confidence) for channel in color)


def draw_text(surface, text, font, color, x, y):
    img = font.render(str(text), True, color)
    surface.blit(img, (x, y))


def draw_board(surface: pygame.Surface, board: Connect4Board, origin: tuple[int, int], cell_size: int) -> None:
    ox, oy = origin
    board_rect = pygame.Rect(ox, oy, COLS * cell_size, ROWS * cell_size)
    pygame.draw.rect(surface, BOARD_BG, board_rect, border_radius=20)
    for row in range(ROWS):
        for col in range(COLS):
            center = (ox + col * cell_size + cell_size // 2, oy + row * cell_size + cell_size // 2)
            pygame.draw.circle(surface, GRID_LINE, center, int(cell_size * 0.42))
            value = int(board.grid[row, col])
            if value != EMPTY:
                pygame.draw.circle(surface, piece_color(value), center, int(cell_size * 0.34))


def draw_ghost_sequence(
    surface: pygame.Surface,
    future_boards: Sequence[np.ndarray],
    origin: tuple[int, int],
    cell_size: int,
    confidence: float,
    label_font: pygame.font.Font,
) -> None:
    if not future_boards:
        return
    overlay = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
    alpha = int(50 + 160 * max(0.0, min(1.0, confidence)))
    ox, oy = origin
    for step_idx, board_arr in enumerate(future_boards[:3]):
        label = label_font.render(f"t+{step_idx + 1}", True, (255, 255, 255))
        overlay.blit(label, (ox + 10 + step_idx * 80, oy - 32))
        for row in range(ROWS):
            for col in range(COLS):
                value = int(board_arr[row, col])
                if value == EMPTY:
                    continue
                center = (ox + col * cell_size + cell_size // 2, oy + row * cell_size + cell_size // 2)
                color = piece_color(value) + (alpha,)
                pygame.draw.circle(overlay, color, center, int(cell_size * 0.28))
    surface.blit(overlay, (0, 0))


def draw_policy_bars(surface, probs: Sequence[float], rect: pygame.Rect, font) -> None:
    pygame.draw.rect(surface, PANEL_BG, rect, border_radius=18)
    draw_text(surface, "Policy", font, TEXT, rect.x + 18, rect.y + 14)
    bar_area = pygame.Rect(rect.x + 18, rect.y + 50, rect.w - 36, 120)
    max_prob = max(max(probs), 1e-6)
    for idx, prob in enumerate(probs):
        x = bar_area.x + idx * (bar_area.w / COLS)
        w = bar_area.w / COLS - 8
        h = int((prob / max_prob) * (bar_area.h - 24))
        pygame.draw.rect(surface, (48, 64, 89), pygame.Rect(x, bar_area.y + bar_area.h - h, w, h), border_radius=8)
        draw_text(surface, f"{prob:.2f}", font, MUTED, x, bar_area.y + bar_area.h + 4)
        draw_text(surface, str(idx), font, TEXT, x + w / 2 - 4, bar_area.y + bar_area.h + 22)


def draw_candidate_card(
    surface,
    rect: pygame.Rect,
    candidate,
    font,
    small_font,
    show_ghosts: bool = True,
) -> None:
    pygame.draw.rect(surface, (27, 39, 57), rect, border_radius=18)
    pygame.draw.rect(surface, (66, 93, 133), rect, 1, border_radius=18)
    if hasattr(candidate, "__dict__"):
        move = getattr(candidate, "move")
        value = float(getattr(candidate, "value"))
        prob = float(getattr(candidate, "policy_prob"))
        confidence = float(getattr(candidate, "confidence"))
        future_boards = list(getattr(candidate, "future_boards"))
    else:
        move = candidate["move"]
        value = float(candidate["value"])
        prob = float(candidate["policy_prob"])
        confidence = float(candidate["confidence"])
        future_boards = list(candidate.get("future_boards", []))
    draw_text(surface, f"Move {move}", font, TEXT, rect.x + 14, rect.y + 10)
    draw_text(surface, f"value {value:+.2f}", small_font, GOLD, rect.x + 14, rect.y + 44)
    draw_text(surface, f"policy {prob:.2f}", small_font, GREEN, rect.x + 14, rect.y + 66)
    draw_text(surface, f"conf {confidence:.2f}", small_font, MUTED, rect.x + 14, rect.y + 88)
    mini_size = 24
    for step_idx, board_arr in enumerate(future_boards[:3]):
        base_x = rect.x + 14 + step_idx * 92
        base_y = rect.y + 124
        draw_text(surface, f"t+{step_idx + 1}", small_font, TEXT, base_x, base_y - 18)
        for row in range(ROWS):
            for col in range(COLS):
                val = int(board_arr[row, col])
                if val == EMPTY:
                    continue
                center = (base_x + col * mini_size + mini_size // 2, base_y + row * mini_size + mini_size // 2)
                pygame.draw.circle(surface, confidence_tint(piece_color(val), confidence), center, 7)


def draw_future_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    analysis,
    font,
    small_font,
    title: str = "Future Prediction",
) -> None:
    pygame.draw.rect(surface, PANEL_BG, rect, border_radius=18)
    draw_text(surface, title, font, TEXT, rect.x + 18, rect.y + 14)
    entropy = analysis.get("entropy", None)
    if entropy is not None:
        entropy_value = float(entropy.item() if hasattr(entropy, "item") else entropy)
        draw_text(surface, f"entropy {entropy_value:.3f}", small_font, MUTED, rect.x + 18, rect.y + 42)
    candidates = analysis.get("candidates", [])
    if not candidates:
        draw_text(surface, "No candidate forecasts yet", small_font, MUTED, rect.x + 18, rect.y + 76)
    for idx, candidate in enumerate(candidates[:3]):
        card_rect = pygame.Rect(rect.x + 14, rect.y + 64 + idx * 208, rect.w - 28, 196)
        draw_candidate_card(surface, card_rect, candidate, font, small_font)


def draw_sidebar_summary(surface, rect, status_lines, font, small_font) -> None:
    pygame.draw.rect(surface, PANEL_BG, rect, border_radius=18)
    draw_text(surface, "Status", font, TEXT, rect.x + 18, rect.y + 14)
    y = rect.y + 50
    for line in status_lines:
        draw_text(surface, line, small_font, MUTED, rect.x + 18, y)
        y += 24
