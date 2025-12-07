#!/usr/bin/env python3
"""
Финальный скрипт векторизации чертежей.

Методы:
1. Локальный (Canny + Hough) - работает оффлайн
2. LETR через HuggingFace Spaces API - лучшее качество

Использование:
    python vectorize_drawing.py input.png output.dxf [--method local|letr]
"""

import cv2
import numpy as np
import ezdxf
from ezdxf import units
from typing import List, Tuple, Optional
from dataclasses import dataclass
import argparse
import math
import json
import os  # для генерации путей промежуточных картинок


@dataclass
class Line:
    """Линия"""
    x1: float
    y1: float
    x2: float
    y2: float
    layer: str = "Контур"
    
    @property
    def length(self) -> float:
        return math.sqrt((self.x2-self.x1)**2 + (self.y2-self.y1)**2)
    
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
    min_length: float = 1,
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
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        21, 12
    )

    if debug_steps:
        binary_path = f"{base_path}_binary.png"
        cv2.imwrite(binary_path, binary)
        print(f"[DEBUG] Saved binary image: {binary_path}")
    
    # 3. Удаление мелких компонент (текст, шум)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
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
    
    thinned = skeletonize_zhang_suen(cleaned)
    if debug_steps:
        cv2.imwrite(f"{base_path}_thin.png", thinned)

    # 4. Хаф по скелету
    hough_min_length = max(3, int(min_length / 2))

    # 5. Хаф (поиск отрезков)
    hough_lines = cv2.HoughLinesP(
        thinned,
        rho=0.1,
        theta=np.pi/360,
        threshold=5,
        minLineLength=1,
        maxLineGap=10
    )
    
    lines = []
    if hough_lines is not None:
        for hl in hough_lines:
            x1, y1, x2, y2 = hl[0]
            
            line = Line(x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2))
            
            # Фильтруем по ориентации
            if orthogonal_only and not (line.is_horizontal or line.is_vertical):
                continue
            
            if line.length >= min_length:
                lines.append(line)
    
    # 6. Слияние близких параллельных линий
    lines = merge_parallel_lines(lines, distance_threshold=4, gap_threshold=10)
    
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
                p4 = img[i,     j + 1]
                p5 = img[i + 1, j + 1]
                p6 = img[i + 1, j]
                p7 = img[i + 1, j - 1]
                p8 = img[i,     j - 1]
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
                p4 = img[i,     j + 1]
                p5 = img[i + 1, j + 1]
                p6 = img[i + 1, j]
                p7 = img[i + 1, j - 1]
                p8 = img[i,     j - 1]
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



def merge_parallel_lines(
    lines: List[Line],
    distance_threshold: float = 4,
    gap_threshold: float = 10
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
    merged.extend(_merge_lines_group(horizontal, is_horizontal=True,
                                     distance_threshold=distance_threshold,
                                     gap_threshold=gap_threshold))
    merged.extend(_merge_lines_group(vertical, is_horizontal=False,
                                     distance_threshold=distance_threshold,
                                     gap_threshold=gap_threshold))
    merged.extend(other)
    
    return merged


def _merge_lines_group(
    lines: List[Line],
    is_horizontal: bool,
    distance_threshold: float,
    gap_threshold: float
) -> List[Line]:
    """Слияние группы линий одной ориентации."""
    if not lines:
        return []
    
    from collections import defaultdict
    groups = defaultdict(list)
    
    # Группировка по перпендикулярной координате
    for line in lines:
        if is_horizontal:
            center = (line.y1 + line.y2) / 2.0
        else:
            center = (line.x1 + line.x2) / 2.0
        key = round(center / distance_threshold) * distance_threshold
        groups[key].append(line)
    
    merged: List[Line] = []
    
    for key, group in groups.items():
        if len(group) == 1:
            merged.append(group[0])
            continue
        
        if is_horizontal:
            # Средняя Y-позиция
            pos = float(np.mean([(l.y1 + l.y2) / 2.0 for l in group]))
            # сортировка слева направо
            sorted_group = sorted(group, key=lambda l: min(l.x1, l.x2))
            
            current_start = min(sorted_group[0].x1, sorted_group[0].x2)
            current_end = max(sorted_group[0].x1, sorted_group[0].x2)
            
            for line in sorted_group[1:]:
                line_start = min(line.x1, line.x2)
                line_end = max(line.x1, line.x2)
                
                # Если новая линия начинается недалеко от текущей — склеиваем
                if line_start <= current_end + gap_threshold:
                    current_end = max(current_end, line_end)
                else:
                    merged.append(Line(x1=current_start, y1=pos,
                                       x2=current_end, y2=pos))
                    current_start = line_start
                    current_end = line_end
            
            merged.append(Line(x1=current_start, y1=pos,
                               x2=current_end, y2=pos))
        else:
            # Вертикальные: средняя X-позиция
            pos = float(np.mean([(l.x1 + l.x2) / 2.0 for l in group]))
            # сортировка сверху вниз
            sorted_group = sorted(group, key=lambda l: min(l.y1, l.y2))
            
            current_start = min(sorted_group[0].y1, sorted_group[0].y2)
            current_end = max(sorted_group[0].y1, sorted_group[0].y2)
            
            for line in sorted_group[1:]:
                line_start = min(line.y1, line.y2)
                line_end = max(line.y1, line.y2)
                
                if line_start <= current_end + gap_threshold:
                    current_end = max(current_end, line_end)
                else:
                    merged.append(Line(x1=pos, y1=current_start,
                                       x2=pos, y2=current_end))
                    current_start = line_start
                    current_end = line_end
            
            merged.append(Line(x1=pos, y1=current_start,
                               x2=pos, y2=current_end))
    
    return merged


def export_to_dxf(lines: List[Line], 
                  output_path: str,
                  image_width: float,
                  image_height: float,
                  scale: float = 10.0) -> str:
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
    doc = ezdxf.new('R2010')
    doc.units = units.MM
    
    # Слои
    layers = {
        "Контур": 7,
        "Contour": 7,
        "Окна": 3,
        "Windows": 3,
        "Размеры": 5,
        "Оси": 1,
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
        msp.add_line(start, end, dxfattribs={'layer': layer})
    
    doc.saveas(output_path)
    return output_path


# ============================================================
# ВИЗУАЛИЗАЦИЯ
# ============================================================

def visualize(image_path: str, lines: List[Line], output_path: str):
    """Визуализация линий поверх изображения"""
    image = cv2.imread(image_path)
    
    for line in lines:
        color = (0, 0, 255) if line.is_horizontal else (0, 255, 0)
        cv2.line(image, 
                (int(line.x1), int(line.y1)), 
                (int(line.x2), int(line.y2)),
                color, 2)
    
    cv2.imwrite(output_path, image)
    return output_path


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='Vectorize technical drawings to DXF')
    parser.add_argument('input', help='Input image (PNG, JPG)')
    parser.add_argument('output', nargs='?', help='Output DXF file')
    parser.add_argument('--method', choices=['local', 'letr'], default='local',
                        help='Method: local (Canny+Hough) or letr (HuggingFace)')
    parser.add_argument('--scale', type=float, default=10.0,
                        help='Scale: pixels per mm (default: 10)')
    parser.add_argument('--min-length', type=float, default=35,
                        help='Minimum line length in pixels')
    parser.add_argument('--visualize', action='store_true',
                        help='Save visualization and intermediate steps')
    
    args = parser.parse_args()
    
    # Определяем выходной путь
    if args.output is None:
        args.output = args.input.rsplit('.', 1)[0] + '.dxf'
    
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    print(f"Method: {args.method}")
    print("-" * 40)
    
    # Извлекаем линии
    if args.method == 'letr':
        lines, w, h = extract_lines_letr(args.input)
    else:
        lines, w, h = extract_lines_local(
            args.input,
            min_length=args.min_length,
            orthogonal_only=True,
            debug_steps=args.visualize  # включаем вывод промежуточных картинок, если задан --visualize
        )
    
    print(f"Found {len(lines)} lines")
    print(f"  Horizontal: {sum(1 for l in lines if l.is_horizontal)}")
    print(f"  Vertical: {sum(1 for l in lines if l.is_vertical)}")
    
    # Экспортируем в DXF
    export_to_dxf(lines, args.output, w, h, scale=args.scale)
    print(f"\nSaved: {args.output}")
    
    # Визуализация итоговых линий поверх исходника
    if args.visualize:
        vis_path = args.output.rsplit('.', 1)[0] + '_preview.png'
        visualize(args.input, lines, vis_path)
        print(f"Preview: {vis_path}")
    
    # Проверка DXF
    doc = ezdxf.readfile(args.output)
    print(f"\nDXF info:")
    print(f"  Version: {doc.dxfversion}")
    print(f"  Entities: {len(list(doc.modelspace()))}")


if __name__ == "__main__":
    main()
