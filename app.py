import json
import os
import re
from pathlib import Path

import easyocr
import numpy as np
from deep_translator import GoogleTranslator
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request, send_file
from langdetect import LangDetectException, detect
from openai import OpenAI
from PIL import Image, ImageFilter, ImageOps

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_FOLDER = BASE_DIR / "uploads"
UPLOAD_FOLDER.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OCR_LANGUAGES = [
    lang.strip() for lang in os.getenv("OCR_LANGUAGES", "kn,en").split(",") if lang.strip()
]
SUPPORTED_LANGUAGES = {
    "en": "English",
    "hi": "Hindi",
    "kn": "Kannada",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "it": "Italian",
    "pt": "Portuguese",
    "ar": "Arabic",
    "ja": "Japanese",
    "ko": "Korean",
    "zh-CN": "Chinese (Simplified)",
}

ocr_reader = None


def get_ocr_reader():
    global ocr_reader
    if ocr_reader is None:
        # Kannada menus often include mixed Kannada + English text.
        ocr_reader = easyocr.Reader(OCR_LANGUAGES, gpu=False)
    return ocr_reader


def _build_ocr_variants(file_path: Path) -> list[np.ndarray]:
    image = Image.open(file_path).convert("RGB")
    gray = ImageOps.grayscale(image)
    auto = ImageOps.autocontrast(gray)
    denoised = auto.filter(ImageFilter.MedianFilter(size=3))
    sharpened = denoised.filter(ImageFilter.SHARPEN)
    upscaled = sharpened.resize(
        (sharpened.width * 2, sharpened.height * 2),
        Image.Resampling.LANCZOS,
    )
    thresholded = sharpened.point(lambda p: 255 if p > 145 else 0)

    return [
        np.array(image),
        np.array(gray),
        np.array(sharpened),
        np.array(upscaled),
        np.array(thresholded),
    ]


def _kannada_ratio(text: str) -> float:
    if not text:
        return 0.0
    total = len(text)
    kn = sum(1 for ch in text if "\u0C80" <= ch <= "\u0CFF")
    return kn / max(total, 1)


def _score_detections(detections: list[tuple]) -> float:
    if not detections:
        return -1.0

    cleaned = [(t.strip(), float(c)) for (_, t, c) in detections if t.strip()]
    if not cleaned:
        return -1.0

    avg_conf = sum(conf for _, conf in cleaned) / len(cleaned)
    text_blob = " ".join(txt for txt, _ in cleaned)
    ratio = _kannada_ratio(text_blob)
    line_bonus = min(len(cleaned), 40) / 200.0
    return avg_conf + (0.4 * ratio) + line_bonus


def _get_best_ocr_detections(file_path: Path) -> list[tuple]:
    try:
        reader = get_ocr_reader()
        best: list[tuple] = []
        best_score = -1.0
        for variant in _build_ocr_variants(file_path):
            detections = reader.readtext(
                variant,
                detail=1,
                paragraph=False,
                contrast_ths=0.05,
                adjust_contrast=0.7,
                width_ths=0.7,
                decoder="beamsearch",
                beamWidth=10,
                mag_ratio=1.4,
            )
            score = _score_detections(detections)
            if score > best_score:
                best_score = score
                best = detections

        return best
    except Exception as exc:
        raise RuntimeError(f"EasyOCR failed: {exc}") from exc


def _detections_to_lines(detections: list[tuple]) -> list[str]:
    entries = []
    for bbox, text, _ in detections:
        value = text.strip()
        if not value:
            continue
        x_coords = [pt[0] for pt in bbox]
        y_coords = [pt[1] for pt in bbox]
        top = float(min(y_coords))
        left = float(min(x_coords))
        height = float(max(y_coords) - min(y_coords))
        entries.append({"text": value, "x": left, "y": top, "h": max(height, 1.0)})

    entries.sort(key=lambda e: (e["y"], e["x"]))
    lines: list[dict] = []
    for entry in entries:
        matched = None
        for line in lines:
            tolerance = max(12.0, line["avg_h"] * 0.65)
            if abs(entry["y"] - line["y_anchor"]) <= tolerance:
                matched = line
                break
        if matched is None:
            lines.append(
                {
                    "y_anchor": entry["y"],
                    "avg_h": entry["h"],
                    "items": [entry],
                }
            )
        else:
            matched["items"].append(entry)
            count = len(matched["items"])
            matched["avg_h"] = ((matched["avg_h"] * (count - 1)) + entry["h"]) / count

    merged = []
    for line in lines:
        line_items = sorted(line["items"], key=lambda i: i["x"])
        merged.append(" ".join(item["text"] for item in line_items))
    return merged


def extract_text_from_image(file_path: Path) -> str:
    detections = _get_best_ocr_detections(file_path)
    lines = _detections_to_lines(detections)
    return "\n".join(lines).strip()


def extract_text_with_boxes(file_path: Path) -> list[dict]:
    detections = _get_best_ocr_detections(file_path)
    boxes = []
    for (bbox, text, confidence) in detections:
        value = text.strip()
        if not value:
            continue
        x_coords = [pt[0] for pt in bbox]
        y_coords = [pt[1] for pt in bbox]
        boxes.append(
            {
                "text": value,
                "x": int(min(x_coords)),
                "y": int(min(y_coords)),
                "width": int(max(x_coords) - min(x_coords)),
                "height": int(max(y_coords) - min(y_coords)),
                "confidence": float(confidence),
            }
        )
    return boxes


def clean_lines(text: str) -> list[str]:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return [line for line in lines if line]


def normalize_source_language(language_code: str) -> str:
    code = (language_code or "").strip()
    if not code or code == "unknown":
        return "auto"
    base = code.split("-")[0]
    return base if re.fullmatch(r"[a-z]{2}", base) else "auto"


def translate_lines(
    lines: list[str],
    target_language: str = "en",
    source_language: str = "auto",
) -> list[str]:
    if not lines:
        return []

    translator = GoogleTranslator(source=source_language, target=target_language)

    # Context-first translation improves menu phrasing over strict literal line-by-line.
    block = "\n".join(lines)
    if block.strip():
        try:
            translated_block = translator.translate(block)
            split_lines = [line.strip() for line in translated_block.split("\n")]
            if len(split_lines) == len(lines):
                return split_lines
        except Exception:
            pass

    translated = []
    for line in lines:
        try:
            translated.append(translator.translate(line))
        except Exception:
            translated.append(line)
    return translated


def preload_translations(lines: list[str], source_language: str) -> dict[str, dict]:
    translations_by_language: dict[str, dict] = {}
    for code in SUPPORTED_LANGUAGES:
        translated_lines = translate_lines(
            lines,
            target_language=code,
            source_language=source_language,
        )
        translations_by_language[code] = {
            "translated_text": "\n".join(translated_lines),
            "translated_lines": translated_lines,
        }
    return translations_by_language


def heuristic_item_enrichment(name: str) -> dict:
    lower = re.sub(r"\s+", " ", name.lower()).strip()

    veg_keywords = [
        "veg",
        "vegetable",
        "paneer",
        "dal",
        "tofu",
        "salad",
        "mushroom",
        "aloo",
        "gobi",
        "chole",
        "rajma",
        "palak",
        "sabzi",
        "bhindi",
        "idli",
        "dosa",
        "uttapam",
        "sambar",
        "upma",
        "poha",
        "falafel",
    ]
    non_veg_keywords = [
        "non veg",
        "non-veg",
        "chicken",
        "chkn",
        "chikn",
        "mutton",
        "lamb",
        "beef",
        "fish",
        "prawn",
        "shrimp",
        "crab",
        "squid",
        "egg",
        "anda",
        "pork",
        "ham",
        "bacon",
        "keema",
        "murgh",
        "murg",
        "tuna",
        "salmon",
    ]

    if re.search(r"\b(nv|n/v)\b", lower):
        veg = "Non-Veg"
    elif re.search(r"\b(vg|v/v|pure veg|jain)\b", lower):
        veg = "Veg"
    elif any(k in lower for k in non_veg_keywords):
        veg = "Non-Veg"
    elif any(k in lower for k in veg_keywords):
        veg = "Veg"
    else:
        veg = "Unknown"

    spicy_keywords = [
        "chili",
        "chilli",
        "spicy",
        "hot",
        "masala",
        "vindaloo",
        "pepper",
        "schezwan",
        "kolhapuri",
        "madras",
        "chettinad",
        "jalapeno",
    ]
    mild_keywords = [
        "cream",
        "creamy",
        "butter",
        "sweet",
        "mild",
        "malai",
        "korma",
        "coconut",
    ]
    spice = (
        "Spicy"
        if any(k in lower for k in spicy_keywords)
        else ("Mild" if any(k in lower for k in mild_keywords) else "Medium")
    )

    popular_keywords = [
        "biryani",
        "pizza",
        "pasta",
        "burger",
        "taco",
        "curry",
        "noodles",
        "butter chicken",
        "fried rice",
        "ramen",
        "sushi",
        "shawarma",
        "kebab",
    ]
    popular = any(k in lower for k in popular_keywords)

    return {
        "description": f"{name} is a menu item often enjoyed as part of local cuisine.",
        "veg": veg,
        "spice": spice,
        "popular": popular,
    }


def enrich_items_with_openai(items: list[dict]) -> list[dict]:
    if not items or not OPENAI_API_KEY:
        return [
            {
                **item,
                **heuristic_item_enrichment(
                    f"{item.get('original', '')} {item.get('translated', '')}"
                ),
            }
            for item in items
        ]

    try:
        client = OpenAI(api_key=OPENAI_API_KEY)
        prompt = {
            "task": "For each translated menu item, return a short 1-2 line simple description and best-guess tags.",
            "rules": ["Output strict JSON only."],
            "items": [item["translated"] for item in items],
        }
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=[
                {
                    "role": "system",
                    "content": "You are a food assistant that outputs strict JSON.",
                },
                {"role": "user", "content": json.dumps(prompt)},
            ],
            temperature=0.2,
        )
        data = json.loads(response.output_text)
        ai_results = data.get("results", [])

        enriched = []
        for idx, item in enumerate(items):
            fallback = heuristic_item_enrichment(item["translated"])
            ai = ai_results[idx] if idx < len(ai_results) else {}
            enriched.append(
                {
                    **item,
                    "description": ai.get("description", fallback["description"]),
                    "veg": ai.get("veg", "Unknown"),
                    "spice": ai.get("spice", "Medium"),
                    "popular": bool(ai.get("popular", False)),
                }
            )
        return enriched
    except Exception:
        return [
            {
                **item,
                **heuristic_item_enrichment(
                    f"{item.get('original', '')} {item.get('translated', '')}"
                ),
            }
            for item in items
        ]


@app.route("/uploads/<filename>", methods=["GET"])
def serve_upload(filename: str):
    file_path = UPLOAD_FOLDER / filename
    if file_path.exists():
        return send_file(file_path, mimetype="image/png")
    return jsonify({"error": "File not found"}), 404


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/api/process", methods=["POST"])
def process_menu():
    if "menu_image" not in request.files:
        return jsonify({"error": "No image file uploaded."}), 400

    file = request.files["menu_image"]
    if not file or not file.filename:
        return jsonify({"error": "Invalid file."}), 400

    filename = re.sub(r"[^a-zA-Z0-9_.-]", "_", file.filename)
    file_path = UPLOAD_FOLDER / filename
    file.save(file_path)

    try:
        original_text = extract_text_from_image(file_path)
    except Exception as exc:
        return jsonify({"error": f"OCR failed: {exc}"}), 500

    lines = clean_lines(original_text)
    if not lines:
        return jsonify({"error": "No readable text found in the image."}), 400

    try:
        detected_language = detect("\n".join(lines[:20]))
    except LangDetectException:
        detected_language = "unknown"

    # If langdetect is uncertain but script is Kannada-heavy, force Kannada source.
    if detected_language == "unknown" and _kannada_ratio("\n".join(lines)) > 0.20:
        detected_language = "kn"

    source_language = normalize_source_language(detected_language)
    target_language = (request.form.get("target_language") or "en").strip()
    if target_language not in SUPPORTED_LANGUAGES:
        return jsonify({"error": "Invalid target language code."}), 400

    translations_cache = preload_translations(lines, source_language=source_language)

    english_lines = translations_cache["en"]["translated_lines"]
    english_items = [
        {"original": src, "translated": dst}
        for src, dst in zip(lines, english_lines)
    ]
    enriched_english_items = enrich_items_with_openai(english_items)

    items_by_language: dict[str, list[dict]] = {}
    for code, payload in translations_cache.items():
        localized_items = []
        for idx, (src, localized) in enumerate(zip(lines, payload["translated_lines"])):
            ref = enriched_english_items[idx] if idx < len(enriched_english_items) else {}
            localized_items.append(
                {
                    "original": src,
                    "translated": localized,
                    "description": ref.get("description", "No description."),
                    "veg": ref.get("veg", "Unknown"),
                    "spice": ref.get("spice", "Medium"),
                    "popular": bool(ref.get("popular", False)),
                }
            )
        items_by_language[code] = localized_items

    boxes = extract_text_with_boxes(file_path)
    box_translator = GoogleTranslator(source=source_language, target=target_language)
    enriched_boxes = []
    for box in boxes:
        original_box_text = box["text"]
        try:
            translated_box_text = box_translator.translate(original_box_text)
        except Exception:
            translated_box_text = original_box_text
        enriched_boxes.append(
            {
                "text": original_box_text,
                "translated": translated_box_text,
                "x": box["x"],
                "y": box["y"],
                "width": box["width"],
                "height": box["height"],
                "confidence": box["confidence"],
            }
        )

    return jsonify(
        {
            "language": detected_language,
            "target_language": target_language,
            "supported_languages": SUPPORTED_LANGUAGES,
            "original_text": "\n".join(lines),
            "translated_text": translations_cache[target_language]["translated_text"],
            "translations_by_language": {
                code: payload["translated_text"] for code, payload in translations_cache.items()
            },
            "items": items_by_language[target_language],
            "items_by_language": items_by_language,
            "bounding_boxes": enriched_boxes,
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
