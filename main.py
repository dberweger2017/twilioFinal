import os, json, base64, asyncio, websockets
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import PlainTextResponse
from xml.sax.saxutils import escape

OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_REALTIME_URL = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-10-01"
OPENAI_HEADERS = {
    "Authorization": f"Bearer {OPENAI_API_KEY}",
    "OpenAI-Beta": "realtime=v1"
}

app = FastAPI()

@app.post("/voice")
async def voice(request: Request):
    # Twilio will call this on inbound calls to your number
    wss_url = os.environ["PUBLIC_WSS_URL"].rstrip("/") + "/twilio"
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
  <Say voice="Polly.Matthew">Connecting you to our assistant.</Say>
  <Connect>
    <Stream url="{escape(wss_url)}" track="both_tracks"/>
  </Connect>
</Response>"""
    return PlainTextResponse(twiml, media_type="application/xml")

@app.websocket("/twilio")
async def twilio_ws(ws: WebSocket):
    await ws.accept(subprotocol="audio.sdp")  # subprotocol not strictly required, safe to keep
    stream_sid = None

    # OpenAI Realtime WS
    oa = await websockets.connect(OPENAI_REALTIME_URL, extra_headers=OPENAI_HEADERS)

    # Configure session for PSTN-friendly μ-law @ 8k
    await oa.send(json.dumps({
        "type": "session.update",
        "session": {
            "modalities": ["audio", "text"],
            "voice": "verse",
            "turn_detection": {"type": "server_vad"},
            "input_audio_format": "g711_ulaw",
            "output_audio_format": "g711_ulaw",
            "instructions": "You are a concise Swiss-accented assistant. Be helpful and brief."
        }
    }))

    # Helper: forward OpenAI audio deltas back to Twilio
    async def pump_openai_to_twilio():
        try:
            async for message in oa:
                evt = json.loads(message)
                # Model returns streaming audio as "output_audio.delta"
                if evt.get("type") == "output_audio.delta" and stream_sid:
                    # evt["delta"] is base64 g711_ulaw bytes. Send to Twilio as media.
                    await ws.send_text(json.dumps({
                        "event": "media",
                        "streamSid": stream_sid,
                        "media": {"payload": evt["delta"]}
                    }))
                # When a response is done, tell Twilio we’re finished with a short mark (optional)
                elif evt.get("type") == "response.completed" and stream_sid:
                    await ws.send_text(json.dumps({
                        "event": "mark",
                        "streamSid": stream_sid,
                        "mark": {"name": "openai_response_done"}
                    }))
        except Exception:
            pass

    # Start background task for downlink
    downlink = asyncio.create_task(pump_openai_to_twilio())

    try:
        while True:
            msg = await ws.receive_text()
            data = json.loads(msg)
            event = data.get("event")

            if event == "start":
                stream_sid = data["start"]["streamSid"]

            elif event == "media":
                # Twilio sends μ-law 8k base64 in data["media"]["payload"]
                # Forward it to OpenAI as input_audio_buffer.append
                await oa.send(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": data["media"]["payload"]  # still base64, no decode/re-encode
                }))

            elif event == "stop":
                # Commit final buffer and ask model to respond, then break
                await oa.send(json.dumps({"type": "input_audio_buffer.commit"}))
                await oa.send(json.dumps({
                    "type": "response.create",
                    "response": {"modalities": ["audio", "text"], "instructions": "Answer the caller."}
                }))
                break

            # OPTIONAL: interrupt on DTMF or barge-in
            elif event == "dtmf":
                await oa.send(json.dumps({"type":"response.cancel"}))

    except WebSocketDisconnect:
        pass
    finally:
        # Clean up both sockets
        try:
            await oa.close()
        except Exception:
            pass
        downlink.cancel()
        await ws.close()
