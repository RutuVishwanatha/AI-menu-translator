# Menu Translator for Travelers

Minimal Flask web app for travelers to understand restaurant menus from images.

## What It Does
- Upload a menu image
- OCR text extraction using Tesseract (with OCR.space fallback)
- Auto language detection
- Translation to English
- Dish-level simple descriptions (1-2 lines)
- Bonus tags: Veg/Non-Veg guess, spice level, popular dish hint

## Tech Stack
- Backend: Flask (Python)
- Frontend: HTML/CSS/JavaScript
- OCR: Tesseract + pytesseract
- Translation: deep-translator (Google Translate)
- AI descriptions: OpenAI API (with fallback heuristics)

## 1. Prerequisites
- Python 3.10+
- Optional: Tesseract OCR installed (recommended for offline/local OCR)

### Install Tesseract
- Windows: install from Tesseract installer and ensure `tesseract` is in PATH.
- If not in PATH, set `TESSERACT_CMD` in `.env`.
- If Tesseract is missing, the app falls back to OCR.space API.

## 2. Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Create env file:
```bash
copy .env.example .env
```

Then add your OpenAI key in `.env`.
You can also set `OCR_SPACE_API_KEY` (default demo value is `helloworld`).

## 3. Run
```bash
python app.py
```

Open `http://127.0.0.1:5000`.

## API
### `POST /api/process`
Form-data field:
- `menu_image` (image file)

Response:
- `language`
- `original_text`
- `translated_text`
- `items[]` with `original`, `translated`, `description`, `veg`, `spice`, `popular`

## Notes
- If OpenAI key is missing or API fails, fallback descriptions and tags are generated using simple heuristics so the flow still works.
- If Tesseract is unavailable, OCR automatically falls back to OCR.space.
- This is hackathon-ready and intentionally minimal.
