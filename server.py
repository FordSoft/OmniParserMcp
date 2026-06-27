import io
import os
import traceback
from typing import List
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse
from PIL import Image
import uvicorn

# Импортируем настроенные глобальные модели прямо из вашей кодовой базы
from util.utils import (
    check_ocr_box,
    get_yolo_model,
    get_caption_model_processor,
    get_som_labeled_img,
    describe_images_batch,
)

app = FastAPI(title="OmniParser V2 API Service")

# Инициализируем модели один раз при старте сервера на вашей RTX 5090
YOLO_MODEL = get_yolo_model(model_path='weights/icon_detect/model.pt')
CAPTION_PROCESSOR = get_caption_model_processor(
    model_name="florence2",
    model_name_or_path="weights/icon_caption_florence",
    device="cuda"
)
# Базовая модель Florence-2 для эндпоинта /about (полноразмерные описания изображений).
# Загружается отдельно от тонко-настроенной icon_caption_florence, потому что та обучена
# на коротких описаниях иконок и плохо справляется с задачами <DETAILED_CAPTION>/<MORE_DETAILED_CAPTION>.
# Используем fine-tune MiaoshouAI/Florence-2-base-PromptGen-v2.0 — он заточен под
# развёрнутые подсказки и лучше работает с <MORE_DETAILED_CAPTION> на полноразмерных UI-скриншотах.
# Чекпоинт уже скачан локально в weights/Florence-2-base-PromptGen-v2.0 — грузим оттуда,
# чтобы не зависеть от сети при старте сервера.
ABOUT_CAPTION_PROCESSOR = get_caption_model_processor(
    model_name="florence2",
    model_name_or_path="weights/Florence-2-base-PromptGen-v2.0",
    device="cuda",
    precision="bf16",
    attention="sdpa",
    convert_to_safetensors=False,
)

@app.post("/parse")
async def parse_screenshot(file: UploadFile = File(...)):
    try:
        # 1. Читаем входящий файл скриншота из HTTP-запроса Postman
        request_object_content = await file.read()
        image_input = Image.open(io.BytesIO(request_object_content)).convert("RGB")
        
        # 2. Рассчитываем коэффициенты отрисовки, как в оригинальном gradio_demo
        box_overlay_ratio = image_input.size[0] / 3200
        draw_bbox_config = {
            'text_scale': 0.8 * box_overlay_ratio,
            'text_thickness': max(int(2 * box_overlay_ratio), 1),
            'text_padding': max(int(3 * box_overlay_ratio), 1),
            'thickness': max(int(3 * box_overlay_ratio), 1),
        }

        # 3. Извлекаем OCR-данные (Используем быстрый локальный EasyOCR, use_paddleocr=False)
        ocr_bbox_rslt, is_goal_filtered = check_ocr_box(
            image_input, 
            display_img=False, 
            output_bb_format='xyxy', 
            goal_filtering=None, 
            easyocr_args={'paragraph': False, 'text_threshold': 0.9}, 
            use_paddleocr=False
        )
        
        # Точная распаковка согласно вашему gradio_demo.py
        text, ocr_bbox = ocr_bbox_rslt
        
        # 4. Прогоняем через основную модель разметки OmniParser V2
        dino_labled_img, label_coordinates, parsed_content_list = get_som_labeled_img(
            image_input, 
            YOLO_MODEL, 
            BOX_TRESHOLD=0.05, 
            output_coord_in_ratio=True, 
            ocr_bbox=ocr_bbox,
            draw_bbox_config=draw_bbox_config, 
            caption_model_processor=CAPTION_PROCESSOR, 
            ocr_text=text,
            iou_threshold=0.1, 
            imgsz=640
        )  
        
        print("[SUCCESS] Скриншот успешно обработан!")
        
        # 5. Возвращаем чистый структурированный массив распознанных элементов агенту
        return JSONResponse(content={"status": "success", "elements": parsed_content_list})
        
    except Exception as e:
        print("\n" + "="*50 + " КРИТИЧЕСКАЯ ОШИБКА НА СЕРВЕРЕ " + "="*50)
        traceback.print_exc()
        print("="*131 + "\n")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

@app.post("/about")
async def about_images(
    files: List[UploadFile] = File(..., description="Batch of image files to describe"),
    prompt: str = Form(
        default="<MORE_DETAILED_CAPTION>",
        description=(
            "Florence-2 task prompt. One of: <CAPTION>, <DETAILED_CAPTION>, "
            "<MORE_DETAILED_CAPTION>, <OD>, <CAPTION_TO_PHRASE_GROUNDING>, etc."
        ),
    ),
    batch_size: int = Form(default=32, ge=1, le=128),
):
    """
    Принимает пачку файлов изображений (multipart/form-data, поле `files`),
    прогоняет каждое через microsoft/Florence-2-base и возвращает массив описаний.

    Пример запроса из Postman / curl:
        POST /about
        files: [img1.png, img2.jpg, img3.webp]
        prompt: <MORE_DETAILED_CAPTION>
        batch_size: 32

    Ответ:
        {
          "status": "success",
          "count": 3,
          "prompt": "<MORE_DETAILED_CAPTION>",
          "descriptions": [
            {"filename": "img1.png", "description": "..."},
            {"filename": "img2.jpg", "description": "..."},
            {"filename": "img3.webp", "description": "..."}
          ]
        }
    """
    try:
        if not files:
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "No files provided"},
            )

        images: List[Image.Image] = []
        filenames: List[str] = []
        for f in files:
            content = await f.read()
            if not content:
                return JSONResponse(
                    status_code=400,
                    content={"status": "error", "message": f"Empty file: {f.filename}"},
                )
            images.append(Image.open(io.BytesIO(content)).convert("RGB"))
            filenames.append(f.filename)

        print(f"[ABOUT] Обрабатываю {len(images)} изображений, prompt={prompt!r}, batch_size={batch_size}")

        descriptions = describe_images_batch(
            images,
            ABOUT_CAPTION_PROCESSOR,
            prompt=prompt,
            batch_size=batch_size,
            task="more_detailed_caption",
            text_input="",
            fill_mask=True,
            keep_model_loaded=False,
            output_mask_select="",
            max_new_tokens=1024,
            num_beams=3,
            do_sample=True,
        )

        result = [
            {"filename": name, "description": desc}
            for name, desc in zip(filenames, descriptions)
        ]
        print(f"[SUCCESS] /about обработал {len(result)} изображений")
        return JSONResponse(
            content={
                "status": "success",
                "count": len(result),
                "prompt": prompt,
                "descriptions": result,
            }
        )

    except Exception as e:
        print("\n" + "=" * 50 + " КРИТИЧЕСКАЯ ОШИБКА НА СЕРВЕРЕ " + "=" * 50)
        traceback.print_exc()
        print("=" * 131 + "\n")
        return JSONResponse(status_code=500, content={"status": "error", "message": str(e)})

if __name__ == "__main__":
    # Слушаем внешние запросы (например, из Postman) на порту 5112
    uvicorn.run(app, host="0.0.0.0", port=5112)
