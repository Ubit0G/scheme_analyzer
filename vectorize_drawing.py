#!/usr/bin/env python3
"""
Финальный скрипт векторизации чертежей.

Метод:
1. Локальный (Canny + Hough) - работает оффлайн

Текущий режим работы зашит в коде (запуск без параметров):

    python vectorize_drawing.py

Параметры по умолчанию можно изменить в блоке констант ниже.
"""

import os
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional

import cv2
import numpy as np
import ezdxf
from ezdxf import units

from text_extractor import extract_text


# ============================================================
# КОНСТАНТЫ ПО УМОЛЧАНИЮ 
# ============================================================

INPUT_IMAGE: str = "data/1.png"       
OUTPUT_DXF: str = "data/plan11000.dxf"
OUTPUT_OCR: str = "data/text_clean.png"    
METHOD: str = "local"                
SCALE: float = 10.0                   
MIN_LINE_LENGTH: float = 2.0   
VISUALIZE: bool = True             


# ============================================================
# МОДЕЛЬ ЛИНИИ
# ============================================================

@dataclass
class Line:
    """Линия на изображении (в пикселях)."""
    x1: float
    y1: float
    x2: float
    y2: float
    layer: str = "Контур"

    @property
    def length(self) -> float:
        return math.sqrt((self.x2 - self.x1) ** 2 + (self.y2 - self.y1) ** 2)

    @property
    def is_horizontal(self) -> bool:
        angle = math.degrees(math.atan2(self.y2 - self.y1, self.x2 - self.x1)) % 180
        return angle < 10 or angle > 170

    @property
    def is_vertical(self) -> bool:
        angle = math.degrees(math.atan2(self.y2 - self.y1, self.x2 - self.x1)) % 180
        return 80 < angle < 100


# ============================================================
# МЕТОД 1: Локальный (Canny + Hough)
# ============================================================

def extract_lines_local(
    image_path: str,
    min_length: float = 1.0,
    orthogonal_only: bool = True,
    debug_steps: bool = False
) -> Tuple[List[Line], float, float]:
    """
    Извлечение линий классическим методом.
    Возвращает: (линии, ширина, высота)

    debug_steps:
        Если True, сохраняет промежуточные изображения:
        - *_gray.png
        - *_binary.png
        - *_cleaned.png
        - *_edges.png
        - *_thin.png
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot load image: {image_path}")

    # Базовое имя файла для сохранения промежуточных картинок
    base_path, _ = os.path.splitext(image_path)

    # 1. Перевод в градации серого
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    if debug_steps:
        gray_path = f"{base_path}_gray.png"
        cv2.imwrite(gray_path, gray)
        print(f"[DEBUG] Saved grayscale image: {gray_path}")

    # 2. Бинаризация
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21,
        12,
    )

    if debug_steps:
        binary_path = f"{base_path}_binary.png"
        cv2.imwrite(binary_path, binary)
        print(f"[DEBUG] Saved binary image: {binary_path}")

    # 3. Удаление мелких компонент (текст, шум)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary,
        connectivity=8
    )
    cleaned = np.zeros_like(binary)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 1:  # Оставляем только крупные компоненты
            cleaned[labels == i] = 255

    if debug_steps:
        cleaned_path = f"{base_path}_cleaned.png"
        cv2.imwrite(cleaned_path, cleaned)
        print(f"[DEBUG] Saved cleaned image: {cleaned_path}")

    # 4. Canny (границы)
    edges = cv2.Canny(cleaned, 10, 150)

    if debug_steps:
        edges_path = f"{base_path}_edges.png"
        cv2.imwrite(edges_path, edges)
        print(f"[DEBUG] Saved edges image: {edges_path}")

    # 5. Скелетизация (Zhang-Suen)
    thinned = skeletonize_zhang_suen(cleaned)
    if debug_steps:
        thin_path = f"{base_path}_thin.png"
        cv2.imwrite(thin_path, thinned)
        print(f"[DEBUG] Saved thin image: {thin_path}")

    # 6. Хаф (поиск отрезков) по скелету
    hough_lines = cv2.HoughLinesP(
        thinned,
        rho=0.1,
        theta=np.pi / 360,
        threshold=5,
        minLineLength=1,
        maxLineGap=10,
    )

    lines: List[Line] = []
    if hough_lines is not None:
        for hl in hough_lines:
            x1, y1, x2, y2 = hl[0]
            line = Line(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))

            # Фильтруем по ориентации
            if orthogonal_only and not (line.is_horizontal or line.is_vertical):
                continue

            if line.length >= min_length:
                lines.append(line)

    # 7. Слияние близких параллельных линий
    lines = merge_parallel_lines(
        lines,
        distance_threshold=4,
        gap_threshold=10,
    )

    # 8. Подтягивание концов линий
    lines = snap_line_endpoints(lines, snap_threshold=3.0)

    return lines, float(w), float(h)


def skeletonize_zhang_suen(binary: np.ndarray) -> np.ndarray:
    """
    Скелетизация бинарного изображения методом Zhang–Suen.

    Ожидается:
        binary: uint8, 0 фон, 255 линия.
    Возвращает:
        uint8, 0 фон, 255 скелет (толстые линии сведены к 1 пикселю).
    """
    # Приводим к 0/1
    img = (binary > 0).astype(np.uint8)
    prev = np.zeros_like(img)
    diff = True

    # 8-соседство: p2..p9 (по классической нумерации):
    #   p9 p2 p3
    #   p8 p1 p4
    #   p7 p6 p5

    while diff:
        # --- Первая подитерация ---
        changing1 = []
        rows, cols = img.shape
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                p1 = img[i, j]
                if p1 != 1:
                    continue

                p2 = img[i - 1, j]
                p3 = img[i - 1, j + 1]
                p4 = img[i, j + 1]
                p5 = img[i + 1, j + 1]
                p6 = img[i + 1, j]
                p7 = img[i + 1, j - 1]
                p8 = img[i, j - 1]
                p9 = img[i - 1, j - 1]

                # B(p1) — число ненулевых соседей
                bp1 = (p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9)

                # A(p1) — число переходов 0->1 в последовательности p2..p9,p2
                neighbors = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
                ap1 = 0
                for k in range(0, 8):
                    if neighbors[k] == 0 and neighbors[k + 1] == 1:
                        ap1 += 1

                if not (2 <= bp1 <= 6):
                    continue
                if ap1 != 1:
                    continue
                if p2 * p4 * p6 != 0:
                    continue
                if p4 * p6 * p8 != 0:
                    continue

                changing1.append((i, j))

        for i, j in changing1:
            img[i, j] = 0

        # --- Вторая подитерация ---
        changing2 = []
        for i in range(1, rows - 1):
            for j in range(1, cols - 1):
                p1 = img[i, j]
                if p1 != 1:
                    continue

                p2 = img[i - 1, j]
                p3 = img[i - 1, j + 1]
                p4 = img[i, j + 1]
                p5 = img[i + 1, j + 1]
                p6 = img[i + 1, j]
                p7 = img[i + 1, j - 1]
                p8 = img[i, j - 1]
                p9 = img[i - 1, j - 1]

                bp1 = (p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9)
                neighbors = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
                ap1 = 0
                for k in range(0, 8):
                    if neighbors[k] == 0 and neighbors[k + 1] == 1:
                        ap1 += 1

                if not (2 <= bp1 <= 6):
                    continue
                if ap1 != 1:
                    continue
                if p2 * p4 * p8 != 0:
                    continue
                if p2 * p6 * p8 != 0:
                    continue

                changing2.append((i, j))

        for i, j in changing2:
            img[i, j] = 0

        # Проверяем, изменилось ли изображение
        diff = not np.array_equal(img, prev)
        prev = img.copy()

    # Назад в 0/255
    return (img * 255).astype(np.uint8)


# ============================================================
# СЛИЯНИЕ И "СНАП" ЛИНИЙ
# ============================================================

def merge_parallel_lines(
    lines: List[Line],
    distance_threshold: float = 4.0,
    gap_threshold: float = 10.0
) -> List[Line]:
    """
    Слияние близких параллельных линий.

    distance_threshold — «толщина стены», расстояние по перпендикуляру,
                         в пределах которого линии считаются одной.
    gap_threshold      — допустимый разрыв по длине между кусками одной линии.
    """
    if not lines:
        return []

    horizontal = [l for l in lines if l.is_horizontal]
    vertical = [l for l in lines if l.is_vertical]
    other = [l for l in lines if not l.is_horizontal and not l.is_vertical]

    merged: List[Line] = []
    merged.extend(
        _merge_lines_group(
            horizontal,
            is_horizontal=True,
            distance_threshold=distance_threshold,
            gap_threshold=gap_threshold,
        )
    )
    merged.extend(
        _merge_lines_group(
            vertical,
            is_horizontal=False,
            distance_threshold=distance_threshold,
            gap_threshold=gap_threshold,
        )
    )
    merged.extend(other)

    return merged


def _merge_lines_group(
    lines: List[Line],
    is_horizontal: bool,
    distance_threshold: float,
    gap_threshold: float
) -> List[Line]:
    """
    Слияние группы линий одной ориентации.

    distance_threshold — допуск по перпендикулярной координате (Y для горизонталей, X для вертикалей)
    gap_threshold      — максимальный разрыв по основной оси (X или Y),
                         при котором куски считаем одной линией.
    """
    if not lines:
        return []

    segments = []
    for l in lines:
        if is_horizontal:
            y_c = 0.5 * (l.y1 + l.y2)
            x1 = min(l.x1, l.x2)
            x2 = max(l.x1, l.x2)
            segments.append({"perp": y_c, "start": x1, "end": x2})
        else:
            x_c = 0.5 * (l.x1 + l.x2)
            y1 = min(l.y1, l.y2)
            y2 = max(l.y1, l.y2)
            segments.append({"perp": x_c, "start": y1, "end": y2})

    # Сортируем по перпендикулярной координате, потом по началу
    segments.sort(key=lambda s: (s["perp"], s["start"]))

    merged_segments: List[Line] = []
    used = [False] * len(segments)

    for i in range(len(segments)):
        if used[i]:
            continue

        base = segments[i]
        cur_perp = base["perp"]
        cur_start = base["start"]
        cur_end = base["end"]

        for j in range(i + 1, len(segments)):
            if used[j]:
                continue

            s = segments[j]

            # Близко ли по перпендикулярной координате?
            if abs(s["perp"] - cur_perp) > distance_threshold:
                continue

            # Есть ли перекрытие/маленький разрыв по основной оси?
            overlap = min(cur_end, s["end"]) - max(cur_start, s["start"])
            if overlap < -gap_threshold:
                # Слишком далеко — не один и тот же отрезок
                continue

            # Склеиваем этот сегмент
            used[j] = True

            len1 = max(cur_end - cur_start, 1e-6)
            len2 = max(s["end"] - s["start"], 1e-6)
            # Обновляем перпендикулярную координату как взвешенное по длине среднее
            cur_perp = (cur_perp * len1 + s["perp"] * len2) / (len1 + len2)

            # Расширяем диапазон по основной оси
            cur_start = min(cur_start, s["start"])
            cur_end = max(cur_end, s["end"])

        # Добавляем итоговую слитую линию
        if is_horizontal:
            merged_segments.append(
                Line(
                    x1=float(cur_start),
                    y1=float(cur_perp),
                    x2=float(cur_end),
                    y2=float(cur_perp),
                )
            )
        else:
            merged_segments.append(
                Line(
                    x1=float(cur_perp),
                    y1=float(cur_start),
                    x2=float(cur_perp),
                    y2=float(cur_end),
                )
            )

    return merged_segments


def snap_line_endpoints(lines: List[Line], snap_threshold: float = 3.0) -> List[Line]:
    """
    Подтягивает концы горизонтальных и вертикальных линий друг к другу,
    чтобы при примыкании образовывался общий узел, но линии оставались раздельными.

    snap_threshold — максимальное расстояние (в пикселях) от конца линии
                     до другой линии, при котором считаем, что их нужно "склеить".
    """
    horizontals: List[Line] = [l for l in lines if l.is_horizontal]
    verticals: List[Line] = [l for l in lines if l.is_vertical]
    others: List[Line] = [
        l for l in lines if not l.is_horizontal and not l.is_vertical
    ]

    def _vert_x(line: Line) -> float:
        # X у вертикальной линии практически одинаков у обоих концов,
        # берём среднее на всякий случай
        return 0.5 * (line.x1 + line.x2)

    def _horiz_y(line: Line) -> float:
        return 0.5 * (line.y1 + line.y2)

    # --- Снап концов горизонталей к вертикалям ---
    for h in horizontals:
        # концы горизонтальной
        endpoints = [(0, h.x1, h.y1), (1, h.x2, h.y2)]

        for idx, x_end, y_end in endpoints:
            best_v = None
            best_dx = None

            for v in verticals:
                x_v = _vert_x(v)
                # диапазон по Y у вертикали
                y1_v = min(v.y1, v.y2)
                y2_v = max(v.y1, v.y2)

                # y конца должен попадать в "столбик" вертикали с запасом
                if y_end < y1_v - snap_threshold or y_end > y2_v + snap_threshold:
                    continue

                dx = abs(x_end - x_v)
                if dx <= snap_threshold and (best_dx is None or dx < best_dx):
                    best_dx = dx
                    best_v = x_v

            if best_v is not None:
                # подтягиваем конец горизонтальной к вертикали по X
                if idx == 0:
                    h.x1 = best_v
                    h.y1 = y_end
                else:
                    h.x2 = best_v
                    h.y2 = y_end

    # --- Снап концов вертикалей к горизонталям ---
    for v in verticals:
        endpoints = [(0, v.x1, v.y1), (1, v.x2, v.y2)]

        for idx, x_end, y_end in endpoints:
            best_h = None
            best_dy = None

            for h in horizontals:
                y_h = _horiz_y(h)
                x1_h = min(h.x1, h.x2)
                x2_h = max(h.x1, h.x2)

                # x конца вертикали должен попадать в диапазон по X горизонтали
                if x_end < x1_h - snap_threshold or x_end > x2_h + snap_threshold:
                    continue

                dy = abs(y_end - y_h)
                if dy <= snap_threshold and (best_dy is None or dy < best_dy):
                    best_dy = dy
                    best_h = y_h

            if best_h is not None:
                # подтягиваем конец вертикальной к горизонтали по Y
                if idx == 0:
                    v.x1 = x_end
                    v.y1 = best_h
                else:
                    v.x2 = x_end
                    v.y2 = best_h

    return horizontals + verticals + others


# ============================================================
# ЭКСПОРТ В DXF
# ============================================================

def export_to_dxf(
    lines: List[Line],
    output_path: str,
    image_width: float,
    image_height: float,
    scale: float = 10.0,
    text_blocks: Optional[List[dict]] = None,
) -> str:
    """
    Экспорт линий в DXF.

    Args:
        lines: Список линий в пикселях
        output_path: Путь для сохранения
        image_width: Ширина изображения
        image_height: Высота изображения
        scale: Масштаб (10 = 1px -> 0.1mm)
    """
    # Создаём документ
    doc = ezdxf.new("R2010")
    doc.units = units.MM

    # Слои
    layers = {
        "Контур": 7,
        "Contour": 7,
        "Окна": 3,
        "Windows": 3,
        "Размеры": 5,
        "Оси": 1,
        "Текст": 7,
        "Text": 7,
        "0": 7,
    }

    for name, color in layers.items():
        if name not in doc.layers:
            doc.layers.add(name, color=color)

    msp = doc.modelspace()

    # Преобразование координат
    def transform(x: float, y: float) -> Tuple[float, float]:
        return (x / scale, (image_height - y) / scale)

    # Добавляем линии
    for line in lines:
        start = transform(line.x1, line.y1)
        end = transform(line.x2, line.y2)
        layer = line.layer if line.layer in doc.layers else "0"
        msp.add_line(start, end, dxfattribs={"layer": layer})

    # Добавляем текст (если есть)
    if text_blocks:
        text_layer = "Текст" if "Текст" in doc.layers else "Text"
        for block in text_blocks:
            box = block['box']  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
            text = block['text'].strip()

            if not text:
                continue

            # Берём центр bounding box как точку вставки
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            x_center = sum(xs) / len(xs)
            y_center = sum(ys) / len(ys)

            insert_point = transform(x_center, y_center)

            # Высота текста: подбираем эмпирически (например, 5 мм в DXF = 5 * scale пикселей)
            # Пример: если на изображении текст ~20px высотой → в DXF: 20 / scale
            # Но проще задать фиксированную высоту или оценить по размеру box
            # Оценим высоту как расстояние между верхом и низом:
            y_min = min(ys)
            y_max = max(ys)
            pixel_height = (y_max - y_min)*0.7
            text_height = max(1.0, pixel_height / scale)  # минимум 1 мм

            from ezdxf.enums import TextEntityAlignment

            msp.add_text(
                text,
                dxfattribs={
                    "layer": text_layer,
                    "height": text_height,
                }
            ).set_placement((insert_point[0], insert_point[1]), align=TextEntityAlignment.MIDDLE_CENTER)

    doc.saveas(output_path)
    return output_path


# ============================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================

def visualize(image_path: str, lines: List[Line], output_path: str, text_blocks: Optional[List[dict]] = None) -> str:
    """Визуализация линий поверх исходного изображения."""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot load image for visualization: {image_path}")

    for line in lines:
        color = (0, 0, 255) if line.is_horizontal else (0, 255, 0)
        cv2.line(
            image,
            (int(line.x1), int(line.y1)),
            (int(line.x2), int(line.y2)),
            color,
            2,
        )
    
    if text_blocks:
        for block in text_blocks:
            box = block['box'] 
            pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(image, [pts], isClosed=True, color=(255, 0, 0), thickness=2)

    cv2.imwrite(output_path, image)
    return output_path


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    # Используем зашитые параметры
    input_path = INPUT_IMAGE
    output_path = OUTPUT_DXF
    output_ocr_path = OUTPUT_OCR
    method = METHOD
    scale = SCALE
    min_length = MIN_LINE_LENGTH
    visualize_flag = VISUALIZE

    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print(f"Method: {method}")
    print("-" * 40)

    # Контейнер текста при обработке ОКР
    text_blocks = []

    # Извлекаем линии
    if method == "local":

        text_blocks = extract_text(input_path, output_ocr_path, lang='ru')

        lines, w, h = extract_lines_local(
            output_ocr_path,
            min_length=min_length,
            orthogonal_only=True,
            debug_steps=visualize_flag,  # включаем вывод промежуточных картинок, если VISUALIZE = True
        )
    else:
        raise NotImplementedError(
            f"Метод '{method}' пока не реализован в этом скрипте."
        )

    print(f"Found {len(lines)} lines")
    print(f"  Horizontal: {sum(1 for l in lines if l.is_horizontal)}")
    print(f"  Vertical:   {sum(1 for l in lines if l.is_vertical)}")

    # Экспортируем в DXF
    export_to_dxf(lines, output_path, w, h, scale=scale, text_blocks=text_blocks)
    print(f"\nSaved: {output_path}")

    # Визуализация итоговых линий поверх исходника
    if visualize_flag:
        vis_path = output_path.rsplit(".", 1)[0] + "_preview.png"
        visualize(input_path, lines, vis_path, text_blocks)
        print(f"Preview: {vis_path}")

    # Проверка DXF
    doc = ezdxf.readfile(output_path)
    print("\nDXF info:")
    print(f"  Version:  {doc.dxfversion}")
    print(f"  Entities: {len(list(doc.modelspace()))}")


if __name__ == "__main__":
    main()
