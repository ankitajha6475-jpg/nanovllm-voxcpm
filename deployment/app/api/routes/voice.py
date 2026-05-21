from __future__ import annotations

import hashlib
import inspect
import json
import os
import time
from typing import Any, AsyncIterator

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from numpy.typing import NDArray

from app.api.deps import get_server
from app.schemas.http import (
    ErrorResponse,
    SpeechRequest,
    VoiceDeleteRequest,
    VoiceDeleteResponse,
    VoiceItem,
    VoiceListResponse,
    VoiceUploadResponse,
)
from app.services.mp3 import stream_mp3

router = APIRouter(tags=["voice"])

PRESET_VOICES: dict[str, str] = {
    "alex": "(A man with a warm, confident voice) ",
    "anna": "(A woman with a clear, articulate voice) ",
    "brian": "(A man with a deep, resonant voice) ",
    "claire": "(A woman, gentle and sweet voice) ",
    "david": "(A man with a calm, authoritative voice) ",
    "emma": "(A young woman with a bright, energetic voice) ",
    "george": "(A man with a mature, distinguished voice) ",
    "jenny": "(A woman with a friendly, natural voice) ",
}

METADATA_FILENAME = "custom_voices.json"
WAV_FILENAME = "voice.wav"
LATENTS_FILENAME = "latents.bin"


def _metadata_path(custom_voices_dir: str) -> str:
    return os.path.join(custom_voices_dir, METADATA_FILENAME)


def _load_metadata(custom_voices_dir: str) -> dict[str, dict[str, Any]]:
    path = _metadata_path(custom_voices_dir)
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_metadata(custom_voices_dir: str, metadata: dict[str, dict[str, Any]]) -> None:
    os.makedirs(custom_voices_dir, exist_ok=True)
    path = _metadata_path(custom_voices_dir)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)


def _voice_hash(custom_name: str, text: str | None, wav_bytes: bytes) -> str:
    h = hashlib.sha256()
    h.update(custom_name.encode("utf-8"))
    h.update((text or "").encode("utf-8"))
    h.update(wav_bytes)
    return h.hexdigest()[:16]


def _voice_dir(custom_voices_dir: str, voice_hash: str) -> str:
    return os.path.join(custom_voices_dir, voice_hash)


@router.get(
    "/audio/voice/list",
    response_model=VoiceListResponse,
    summary="List voices (SiliconFlow-compatible)",
    responses={503: {"description": "Model server not ready", "model": ErrorResponse}},
)
@router.get(
    "/v1/audio/voice/list",
    response_model=VoiceListResponse,
    summary="List voices (v1 prefix)",
    include_in_schema=False,
)
async def list_voices(request: Request) -> VoiceListResponse:
    cfg = getattr(request.app.state, "cfg", None)
    voices_dir = cfg.voice_storage.custom_voices_dir

    items: list[VoiceItem] = []
    for name in sorted(PRESET_VOICES):
        items.append(
            VoiceItem(
                uri=name,
                customName=name.capitalize(),
                text="",
                createTime=0,
            )
        )

    metadata = _load_metadata(voices_dir)
    for vhash, info in metadata.items():
        items.append(
            VoiceItem(
                uri=f"custom:voxcpm-{vhash}",
                customName=info.get("customName", ""),
                text=info.get("text", ""),
                createTime=int(info.get("createTime", 0)),
            )
        )

    return VoiceListResponse(result=items, data=items)


@router.post(
    "/uploads/audio/voice",
    response_model=VoiceUploadResponse,
    summary="Upload a custom voice (SiliconFlow-compatible)",
    responses={
        400: {"description": "Invalid input", "model": ErrorResponse},
        503: {"description": "Model server not ready", "model": ErrorResponse},
    },
)
@router.post(
    "/v1/uploads/audio/voice",
    response_model=VoiceUploadResponse,
    summary="Upload a custom voice (v1 prefix)",
    include_in_schema=False,
)
async def upload_voice(
    request: Request,
    server: Any = Depends(get_server),
    file: UploadFile = File(..., description="WAV audio file"),
    customName: str = Form(..., description="Human-readable voice name"),
    text: str | None = Form(default=None, description="Reference transcript text"),
) -> VoiceUploadResponse:
    cfg = getattr(request.app.state, "cfg", None)
    voices_dir = cfg.voice_storage.custom_voices_dir

    wav_bytes = await file.read()
    if len(wav_bytes) == 0:
        raise HTTPException(status_code=400, detail="Empty audio file")

    try:
        latents = await server.encode_latents(wav_bytes, file.filename or "wav")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to encode audio: {e}") from e

    vhash = _voice_hash(customName, text, wav_bytes)
    uri = f"custom:voxcpm-{vhash}"
    vdir = _voice_dir(voices_dir, vhash)
    os.makedirs(vdir, exist_ok=True)

    with open(os.path.join(vdir, WAV_FILENAME), "wb") as f:
        f.write(wav_bytes)
    with open(os.path.join(vdir, LATENTS_FILENAME), "wb") as f:
        f.write(latents)

    metadata = _load_metadata(voices_dir)
    metadata[vhash] = {
        "customName": customName,
        "text": text or "",
        "createTime": int(time.time()),
    }
    _save_metadata(voices_dir, metadata)

    return VoiceUploadResponse(uri=uri)


@router.post(
    "/audio/voice/deletions",
    response_model=VoiceDeleteResponse,
    summary="Delete a custom voice (SiliconFlow-compatible)",
    responses={
        400: {"description": "Invalid input", "model": ErrorResponse},
        404: {"description": "Voice not found", "model": ErrorResponse},
    },
)
@router.post(
    "/v1/audio/voice/deletions",
    response_model=VoiceDeleteResponse,
    summary="Delete a custom voice (v1 prefix)",
    include_in_schema=False,
)
async def delete_voice(
    req: VoiceDeleteRequest,
    request: Request,
) -> VoiceDeleteResponse:
    uri = req.uri
    if not uri.startswith("custom:voxcpm-"):
        raise HTTPException(status_code=400, detail=f"Cannot delete preset voice: {uri}")

    vhash = uri.removeprefix("custom:voxcpm-")
    cfg = getattr(request.app.state, "cfg", None)
    voices_dir = cfg.voice_storage.custom_voices_dir

    metadata = _load_metadata(voices_dir)
    if vhash not in metadata:
        raise HTTPException(status_code=404, detail=f"Voice not found: {uri}")

    vdir = _voice_dir(voices_dir, vhash)
    for fname in (WAV_FILENAME, LATENTS_FILENAME):
        fpath = os.path.join(vdir, fname)
        if os.path.isfile(fpath):
            os.remove(fpath)
    if os.path.isdir(vdir):
        os.rmdir(vdir)

    del metadata[vhash]
    _save_metadata(voices_dir, metadata)

    return VoiceDeleteResponse(uri=uri)


@router.post(
    "/audio/speech",
    response_class=StreamingResponse,
    summary="Generate speech (OpenAI/SiliconFlow-compatible)",
    responses={
        200: {
            "description": "MP3 byte stream",
            "content": {"audio/mpeg": {"schema": {"type": "string", "format": "binary"}}},
        },
        400: {"description": "Invalid input", "model": ErrorResponse},
        503: {"description": "Model server not ready", "model": ErrorResponse},
    },
)
@router.post(
    "/v1/audio/speech",
    response_class=StreamingResponse,
    summary="Generate speech (v1 prefix)",
    include_in_schema=False,
)
async def speech(
    req: SpeechRequest,
    request: Request,
    server: Any = Depends(get_server),
) -> StreamingResponse:
    cfg = getattr(request.app.state, "cfg", None)
    if cfg is None:
        raise HTTPException(status_code=500, detail="server misconfigured: missing app.state.cfg")

    model_info = await server.get_model_info()
    sample_rate = int(model_info["sample_rate"])
    channels = int(model_info["channels"])
    feat_dim = int(model_info["feat_dim"])
    if channels != 1:
        raise HTTPException(status_code=500, detail=f"Only mono is supported (channels={channels})")

    voice = req.voice
    target_text = req.input
    prompt_latents: bytes | None = None
    prompt_text = ""
    ref_audio_latents: bytes | None = None

    if voice in PRESET_VOICES:
        target_text = PRESET_VOICES[voice] + target_text
    elif voice.startswith("custom:voxcpm-"):
        vhash = voice.removeprefix("custom:voxcpm-")
        voices_dir = cfg.voice_storage.custom_voices_dir
        metadata = _load_metadata(voices_dir)
        if vhash not in metadata:
            raise HTTPException(status_code=404, detail=f"Custom voice not found: {voice}")

        vdir = _voice_dir(voices_dir, vhash)
        latents_path = os.path.join(vdir, LATENTS_FILENAME)
        if not os.path.isfile(latents_path):
            raise HTTPException(status_code=404, detail=f"Voice latents file missing: {voice}")

        with open(latents_path, "rb") as f:
            loaded_latents = f.read()

        voice_info = metadata[vhash]
        prompt_text = voice_info.get("text", "")
        if prompt_text:
            # Hi-Fi Cloning (Ultimate): use both prompt/ref latents & transcript
            prompt_latents = loaded_latents
            ref_audio_latents = loaded_latents
        else:
            # Controllable Voice Cloning: only reference audio latents, omit prompt text/latents
            prompt_latents = None
            prompt_text = ""
            ref_audio_latents = loaded_latents
    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown voice: {voice}. Use a preset name ({', '.join(sorted(PRESET_VOICES))}) or a custom:voxcpm-* URI.",
        )

    generate_kwargs: dict[str, Any] = {
        "target_text": target_text,
        "prompt_latents": prompt_latents,
        "prompt_text": prompt_text,
        "max_generate_length": 2000,
        "temperature": 1.0,
        "cfg_value": 2.0,
    }
    if ref_audio_latents is not None:
        generate_params = inspect.signature(server.generate).parameters
        if "ref_audio_latents" in generate_params:
            generate_kwargs["ref_audio_latents"] = ref_audio_latents

    stream = server.generate(**generate_kwargs)

    first_chunk: NDArray[np.float32] | None = None
    stream_exhausted = False
    try:
        first_chunk = await anext(stream)
    except StopAsyncIteration:
        stream_exhausted = True
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    async def wav_chunks() -> AsyncIterator[NDArray[np.float32]]:
        if first_chunk is not None:
            yield first_chunk
        if stream_exhausted:
            return
        try:
            async for chunk in stream:
                yield chunk
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

    async def body() -> AsyncIterator[bytes]:
        async for b in stream_mp3(
            request=request,
            wav_chunks=wav_chunks(),
            sample_rate=sample_rate,
            mp3=cfg.mp3,
        ):
            yield b

    return StreamingResponse(
        body(),
        media_type="audio/mpeg",
        headers={
            "X-Audio-Sample-Rate": str(sample_rate),
            "X-Audio-Channels": str(channels),
        },
    )
