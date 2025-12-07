import cv2
import numpy as np
from paddleocr import PaddleOCR


def extract_text(image_path: str, output_clean_path: str, lang: str = 'ru') -> list:
    """
    Извлекает текст с изображения с помощью PaddleOCR, замазывает его белым
    и сохраняет очищенное изображение.

    Параметры:
        image_path (str): Путь к исходному изображению.
        output_clean_path (str): Путь для сохранения изображения без текста.
        lang (str): Язык OCR.

    Возвращает:
        list[dict]: Список блоков текста вида:
            {
                'text': str,
                'box': [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
                'confidence': float
            }
    """
    ocr = PaddleOCR(
        lang=lang,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
    )

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")
    img_clean = img.copy()

    # Получаем результат — это список словарей
    result_list = ocr.ocr(image_path)

    text_blocks = []

    # Обычно result_list — список длины 1
    for result in result_list:
        if not isinstance(result, dict):
            continue

        boxes = result.get('dt_polys') or result.get('rec_polys')
        texts = result.get('rec_texts', [])
        scores = result.get('rec_scores', [1.0] * len(texts))

        if boxes is None or len(boxes) != len(texts):
            continue

        for box, text, score in zip(boxes, texts, scores):
            try:
                # box — это np.array shape=(4,2), dtype=int16
                # Преобразуем в обычный список, если нужно
                pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))

                # Сохраняем исходные координаты как список списков
                box_list = box.tolist()  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]

                if score > 0.7:
                    text_blocks.append({
                        'text': str(text),
                        'box': box_list,
                        'confidence': float(score)
                    })

                # Замазываем текст белым
                cv2.fillPoly(img_clean, [pts], color=(255, 255, 255))

            except Exception as e:
                # Пропускаем проблемные блоки
                continue

    cv2.imwrite(output_clean_path, img_clean)

    return text_blocks