// server.js — Full-duplex Twilio <-> OpenAI Realtime bridge
import http from "http";
import WebSocket, { WebSocketServer } from "ws";

// ===== Config =====
const PORT = process.env.PORT || 8080;
const OPENAI_API_KEY = process.env.OPENAI_API_KEY; // set in Render/Fly
const OPENAI_REALTIME_MODEL = process.env.OPENAI_REALTIME_MODEL || "gpt-4.1-mini";

// ===== μ-law conversions & resampling (as earlier) =====
const MULAW_EXP_TABLE = new Int16Array(256);
(function initMuLawTable() {
  for (let i = 0; i < 256; i++) {
    let mu = ~i;
    let sign = (mu & 0x80) ? -1 : 1;
    let exponent = (mu >> 4) & 0x07;
    let mantissa = mu & 0x0F;
    let magnitude = ((mantissa << 4) + 8) << exponent;
    MULAW_EXP_TABLE[i] = sign * magnitude;
  }
})();
function muLawToPCM16(buf) {
  const out = new Int16Array(buf.length);
  for (let i = 0; i < buf.length; i++) out[i] = MULAW_EXP_TABLE[i ^ 0]; // table already maps 0..255
  return Buffer.from(out.buffer);
}
function clip16(n) { return Math.max(-32768, Math.min(32767, n | 0)); }
function pcm16ToMuLaw(pcmBuf) {
  const pcm = new Int16Array(pcmBuf.buffer, pcmBuf.byteOffset, pcmBuf.byteLength / 2);
  const out = Buffer.alloc(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    let s = pcm[i];
    const sign = (s >> 8) & 0x80;
    if (sign !== 0) s = -s;
    if (s > 32635) s = 32635;
    s = s + 132;
    const exponent =
      s >= 4096 ? 7 :
      s >= 2048 ? 6 :
      s >= 1024 ? 5 :
      s >= 512  ? 4 :
      s >= 256  ? 3 :
      s >= 128  ? 2 :
      s >= 64   ? 1 : 0;
    const mantissa = (s >> (exponent + 3)) & 0x0F;
    out[i] = (~(sign | (exponent << 4) | mantissa)) & 0xFF;
  }
  return out;
}
function upsample8kTo16k(pcm16_8k) {
  const src = new Int16Array(pcm16_8k.buffer, pcm16_8k.byteOffset, pcm16_8k.byteLength / 2);
  const dst = new Int16Array(src.length * 2);
  for (let i = 0; i < src.length; i++) { const s = src[i]; const j = i * 2; dst[j] = s; dst[j + 1] = s; }
  return Buffer.from(dst.buffer);
}
function downsample16kTo8k(pcm16_16k) {
  const src = new Int16Array(pcm16_16k.buffer, pcm16_16k.byteOffset, pcm16_16k.byteLength / 2);
  const dst = new Int16Array(Math.floor(src.length / 2));
  for (let i = 0, j = 0; j < dst.length; j++, i += 2) {
    const avg = (src[i] + src[i + 1]) / 2;
    dst[j] = clip16(avg);
  }
  return Buffer.from(dst.buffer);
}

// ===== Server & WSS =====
const server = http.createServer((req, res) => {
  res.writeHead(200).end("bai-voice-bridge OK");
});
const wss = new WebSocketServer({ server, path: "/twilio" });

wss.on("connection", (twilioWS, req) => {
  console.log("Twilio WS connected");
  let streamSid = null;
  let openaiWS = null;
  let openaiReady = false;
  let audioBytesQueued = 0, lastCommitTs = 0;

  // connect to OpenAI Realtime
  openaiWS = new WebSocket(
    `wss://api.openai.com/v1/realtime?model=${encodeURIComponent(OPENAI_REALTIME_MODEL)}`,
    {
      headers: {
        Authorization: `Bearer ${OPENAI_API_KEY}`,
        "OpenAI-Beta": "realtime=v1",
      },
    }
  );

  openaiWS.on("open", () => {
    openaiReady = true;
    console.log("OpenAI connected");

    openaiWS.send(JSON.stringify({
      type: "session.update",
      session: {
        instructions:
          "Fala português de Portugal. És uma assistente do Banco BAI: educada, calma, simples e conversacional. Mantém respostas curtas e úteis.",
        modalities: ["audio", "text"]
      },
    }));

    // optional greeting
    openaiWS.send(JSON.stringify({
      type: "response.create",
      response: {
        instructions: "Diz apenas: Olá! Como posso ajudar no Banco BAI?",
        modalities: ["audio"],
        audio: { voice: "aria", format: "pcm16" }
      }
    }));
  });

  // OpenAI -> Twilio (audio out)
  openaiWS.on("message", (data) => {
    try {
      const msg = JSON.parse(data.toString());
      if (msg.type === "response.output_text.delta") {
        process.stdout.write(msg.delta);
      }
      if (msg.type === "response.output_audio.delta" && msg.delta && streamSid) {
        const pcm16_16k = Buffer.from(msg.delta, "base64");
        const pcm16_8k  = downsample16kTo8k(pcm16_16k);
        const mulaw8k   = pcm16ToMuLaw(pcm16_8k);
        const payloadB64 = Buffer.from(mulaw8k).toString("base64");

        const mediaFrame = {
          event: "media",
          streamSid,
          media: { payload: payloadB64 },
        };
        if (twilioWS.readyState === WebSocket.OPEN) {
          twilioWS.send(JSON.stringify(mediaFrame));
        }
      }
    } catch {}
  });

  openaiWS.on("close", () => {
    console.log("OpenAI closed");
    if (twilioWS.readyState === WebSocket.OPEN) twilioWS.close();
  });
  openaiWS.on("error", (e) => console.error("OpenAI WS error:", e?.message || e));

  // Twilio -> OpenAI (audio in)
  twilioWS.on("message", (raw) => {
    let msg;
    try { msg = JSON.parse(raw.toString()); } catch { return; }

    switch (msg.event) {
      case "start":
        streamSid = msg.start?.streamSid;
        console.log("Twilio start", streamSid);
        break;

      case "media": {
        if (!openaiReady) return;
        const b64 = msg.media?.payload;
        if (!b64) return;

        // Twilio sends μ-law 8k by default
        const ulaw = Buffer.from(b64, "base64");
        const pcm16_8k = muLawToPCM16(ulaw);
        const pcm16_16k = upsample8kTo16k(pcm16_8k);

        openaiWS.send(JSON.stringify({
          type: "input_audio_buffer.append",
          audio: pcm16_16k.toString("base64")
        }));
        audioBytesQueued += pcm16_16k.length;

        const now = Date.now();
        if (audioBytesQueued > 3200 || now - lastCommitTs > 300) {
          openaiWS.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
          openaiWS.send(JSON.stringify({
            type: "response.create",
            response: { modalities: ["audio"], audio: { voice: "aria", format: "pcm16" } }
          }));
          audioBytesQueued = 0;
          lastCommitTs = now;
        }
        break;
      }

      case "mark":
        if (openaiReady) {
          openaiWS.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
          openaiWS.send(JSON.stringify({
            type: "response.create",
            response: { modalities: ["audio"], audio: { voice: "aria", format: "pcm16" } }
          }));
          audioBytesQueued = 0;
          lastCommitTs = Date.now();
        }
        break;

      case "stop":
        console.log("Twilio stop");
        if (openaiReady) {
          openaiWS.send(JSON.stringify({ type: "input_audio_buffer.commit" }));
          openaiWS.send(JSON.stringify({
            type: "response.create",
            response: { modalities: ["audio"], audio: { voice: "aria", format: "pcm16" } }
          }));
        }
        if (openaiWS.readyState === WebSocket.OPEN) openaiWS.close();
        break;

      default:
        break;
    }
  });

  twilioWS.on("close", () => {
    console.log("Twilio WS closed");
    if (openaiWS && openaiWS.readyState === WebSocket.OPEN) openaiWS.close();
  });
  twilioWS.on("error", (e) => console.error("Twilio WS error:", e?.message || e));
});

server.listen(PORT, () => console.log(`WS bridge on :${PORT}`));
