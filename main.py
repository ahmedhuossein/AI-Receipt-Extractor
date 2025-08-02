from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from google import genai
from google.genai import types
import base64
import os

app = FastAPI(title='CSC 221 - FastAPI on Google App Engine',
              description='The boilerplate for a FastAPI app on Google App Engine',
              redoc_url=None,
              )

router = APIRouter()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "vertexai_key.json"
PROJECT_ID = "csc-221-genai"
LOCATION = "us-central1"
MODEL = "gemini-2.0-flash-preview-image-generation"
client = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)


def get_amount_before_tax(photo: UploadFile, photo_bytes):
    prompt="Return the original subtotal before tax. Just the number. No text. Don't use dollar sign "
    contents = [
            types.Content(
                role="user",
                parts=[types.Part(inline_data=types.Blob(data=photo_bytes, mime_type=photo.content_type)),
                    types.Part(text=prompt)
                ]
            )
        ]

    config = types.GenerateContentConfig(
            temperature=0.8,
            top_p=0.9,
            max_output_tokens=2048,
            response_modalities=["TEXT"]
        )

    response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config
        )
    return response.candidates[0].content.parts[0].text.strip()

@router.get("/")
async def home():
    return FileResponse('templates/index.html')


@router.post("/annotate_receipt")
async def annotate_receipt(photo: UploadFile, tax_rate: float = Form(...)):
        photo_bytes = await photo.read()
        subtotal = float(get_amount_before_tax(photo, photo_bytes))
        total = round(subtotal * (1 + tax_rate / 100), 2)

        prompt = (
    f"Extract the subtotal from the receipt image. "
    f"Add a yellow box at the bottom with this text: "
    f"'If tax were {tax_rate:.1f}%, the total amount would be ${total}.' "
    f"Only overlay the box—do not modify any other part of the receipt."
)

        contents = [
            types.Content(
                role="user",
                parts=[
                    types.Part(inline_data=types.Blob(data=photo_bytes, mime_type=photo.content_type)),
                    types.Part(text=prompt)
                ]
            )
        ]

        config = types.GenerateContentConfig(
            temperature=0.8,
            top_p=0.9,
            max_output_tokens=2048,
            response_modalities=["TEXT", "IMAGE"]
        )

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=config
        )

        image_data = None
        for p in response.candidates[0].content.parts:
            if getattr(p, "inline_data", None) and "image" in p.inline_data.mime_type:
                image_data = p.inline_data

        return JSONResponse(content={
            "amount_before_tax": subtotal,
            "receipt": {
                "data": base64.b64encode(image_data.data).decode("utf-8"),
                "mimeType": image_data.mime_type
            }
        })


app.include_router(router)