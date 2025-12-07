import cv2
import numpy as np

# 1. Читаем картинку и переводим в серый
img = cv2.imread("data/1.png", cv2.IMREAD_COLOR)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 2. Подавляем текстуру бумаги (шум) нелокальным сглаживанием
#    h можно варьировать 8–15: чем больше, тем сильнее сглаживание
denoised = cv2.fastNlMeansDenoising(
    gray,
    None,
    h=10,
    templateWindowSize=7,
    searchWindowSize=21
)

# 3. Строим "карту фона" сильным размитием и выравниваем его
bg = cv2.GaussianBlur(denoised, (51, 51), 0)
bg[bg == 0] = 1  # защита от деления на ноль
normalized = cv2.divide(denoised, bg, scale=255)

# 4. Усиливаем локальный контраст, чтобы слабые линии стали виднее
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
contrast = clahe.apply(normalized)

# 5. Глобальная бинаризация по методу Отсу
#    Линии темнее фона, поэтому после порога они должны стать 0 (чёрными)
_, bw = cv2.threshold(
    contrast,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# 6. Если вдруг фон стал чёрным, а линии белыми — инвертируем
border_mean = np.mean(bw[0:50, 0:50])
if border_mean < 128:
    bw = 255 - bw

# 7. Лёгкая морфологическая очистка (убираем одиночные точки)
kernel = np.ones((3, 3), np.uint8)
bw_clean = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)

# 8. Фильтрация по площади:
#    убираем все маленькие "островки" (шум), оставляем только достаточные по размеру объекты
#    Сначала инвертируем, чтобы линии и шум были белыми (255)
inv = 255 - bw_clean

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
    inv, connectivity=8
)

min_area = 40  # Порог площади, можно варьировать (20–80)
mask = np.zeros_like(inv)

for i in range(1, num_labels):  # 0 — фон, его пропускаем
    area = stats[i, cv2.CC_STAT_AREA]
    if area >= min_area:
        mask[labels == i] = 255

# 9. Возвращаемся к "чёрный по белому"
result = 255 - mask

cv2.imwrite("data/plan_binary_clean.png", result)
print("Сохранён файл plan_binary_clean.png")
