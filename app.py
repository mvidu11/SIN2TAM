import base64, io, json, shutil, subprocess, tempfile, time, wave
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageFont

KEY_FILE = Path(__file__).with_name("gemini_key.txt")
RATE = 16000
COLS = ["start", "end", "sinhala", "tamil"]
# name: text, outline, box, bold, size
PRESETS = {"Classic": ("#FFFFFF", "#000000", False, False, 20),
           "Cinema yellow": ("#FFE14D", "#000000", False, True, 20),
           "Boxed": ("#FFFFFF", "#000000", True, False, 19),
           "Big social": ("#FFFFFF", "#5B2EE5", False, True, 28)}

def ask_gemini(parts, key, model):
    for attempt in range(3):
        r = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": key}, timeout=300,
            json={"contents": [{"parts": parts}],
                  "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2}})
        if r.status_code not in (429, 500, 503):
            break
        time.sleep(20 * (attempt + 1))
    if not r.ok:
        raise RuntimeError(r.json().get("error", {}).get("message", r.text[:300]))
    out = r.json()["candidates"][0]["content"]["parts"]
    return {int(x["id"]): x for x in json.loads("".join(p.get("text", "") for p in out))}

def ffmpeg(folder, *args):
    r = subprocess.run(["ffmpeg", "-y", *args], cwd=folder, capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])

def speech_times(audio):
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    options = VadOptions(max_speech_duration_s=4.0, min_silence_duration_ms=250, speech_pad_ms=100)
    times = [[c["start"] / RATE, c["end"] / RATE] for c in get_speech_timestamps(audio, options)]
    for a, b in zip(times, times[1:]):
        a[1] = min(a[1], b[0])
    return times

def wav_part(samples):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
    return {"inline_data": {"mime_type": "audio/wav", "data": base64.b64encode(buf.getvalue()).decode()}}

def make_subtitles(video, suffix, key, model, bar):
    from faster_whisper.audio import decode_audio
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / f"in{suffix}"
        path.write_bytes(video)
        audio = decode_audio(str(path), sampling_rate=RATE)
    times = speech_times(audio)
    rows = []
    for first in range(0, len(times), 50):   # about 3 minutes of speech per request
        batch = times[first:first + 50]
        parts = [{"text": "Numbered clips from one Sinhala video follow, in order. For each, write exactly "
                  "what is said in Sinhala script, then a natural, accurate spoken-style Tamil subtitle. "
                  "Use the other clips for context, but keep each clip's meaning in its own entry. "
                  "Use empty strings if there is no speech. Never invent words. "
                  'Return a JSON list: [{"id":1,"sinhala":"...","tamil":"..."}]'}]
        for i, (a, b) in enumerate(batch, 1):
            parts += [{"text": f"Clip {i}"}, wav_part(audio[int(a * RATE):int(b * RATE)])]
        got = ask_gemini(parts, key, model)
        for i, (a, b) in enumerate(batch, 1):
            x = got.get(i, {})
            if x.get("sinhala") or x.get("tamil"):
                rows.append([round(a, 2), round(b, 2), x.get("sinhala", ""), x.get("tamil", "")])
        bar.progress(min(1.0, (first + 50) / len(times)))
    return pd.DataFrame(rows, columns=COLS)

def retranslate(df, key, model):
    items = [{"id": i, "sinhala": str(s)} for i, s in enumerate(df.sinhala.fillna(""))]
    got = ask_gemini([{"text": "Translate these Sinhala subtitle lines into natural, accurate Tamil, "
                       'using context. Return a JSON list [{"id":0,"tamil":"..."}].\n'
                       + json.dumps(items, ensure_ascii=False)}], key, model)
    df = df.copy()
    df["tamil"] = [got.get(i, {}).get("tamil", "") for i in range(len(df))]
    return df

def cues(df, max_chars):
    for row in df.dropna(subset=["start", "end"]).sort_values("start").itertuples():
        lines = [""]
        for word in str(row.tamil if pd.notna(row.tamil) else "").split():
            if lines[-1] and len(lines[-1]) + len(word) >= max_chars:
                lines.append(word)
            else:
                lines[-1] = f"{lines[-1]} {word}".strip()
        total = sum(map(len, lines))
        start = float(row.start)
        for text in lines if total else []:
            end = start + (float(row.end) - float(row.start)) * len(text) / total
            yield start, end, text
            start = end

def stamp(s, srt=False):
    ms = int(round(s * 1000))
    h, ms = divmod(ms, 3_600_000); m, ms = divmod(ms, 60_000); s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}" if srt else f"{h}:{m:02}:{s:02}.{ms // 10:02}"

def colour(hex_code, alpha="00"):
    return f"&H{alpha}{hex_code[5:7]}{hex_code[3:5]}{hex_code[1:3]}"

def make_ass(events, w, h, s):
    size = max(12, round(min(w, h * 1.6) * 0.045 * s["size"] / 20))
    outline = colour(s["outline"], "50" if s["box"] else "00")
    head = ("[Script Info]\nScriptType: v4.00+\n" f"PlayResX: {w}\nPlayResY: {h}\n\n[V4+ Styles]\n"
            "Format: Name,Fontname,Fontsize,PrimaryColour,OutlineColour,BackColour,Bold,BorderStyle,"
            "Outline,Shadow,Alignment,MarginL,MarginR,MarginV\n"
            f"Style: D,{s['font']},{size},{colour(s['text'])},{outline},{outline},{-1 if s['bold'] else 0},"
            f"{3 if s['box'] else 1},{max(1, size // 14)},0,{s['align']},20,20,{round(h * s['margin'] / 100)}\n\n"
            "[Events]\nFormat: Layer,Start,End,Style,Text\n")
    return head + "".join(
        f"Dialogue: 0,{stamp(a)},{stamp(b)},D,{t.replace('{', '(').replace('}', ')')}\n"
        for a, b, t in events)

def render(video, suffix, events, style, font_file, mode, at=0.0):
    """mode: frame (PNG at time `at`), preview (small and fast) or full."""
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / f"in{suffix}").write_bytes(video)
        (d / "fonts").mkdir()
        if font_file:
            (d / "fonts" / "custom.ttf").write_bytes(font_file)
        ffmpeg(d, "-ss", str(at), "-i", f"in{suffix}", "-frames:v", "1", "frame.png")
        with Image.open(d / "frame.png") as image:
            w, h = image.size
        (d / "s.ass").write_text(make_ass(events, w, h, style), encoding="utf-8")
        subs = "ass=s.ass:fontsdir=fonts"
        if mode == "frame":
            ffmpeg(d, "-i", "frame.png", "-vf", subs, "-frames:v", "1", "out.png")
            return (d / "out.png").read_bytes()
        small = ",scale=-2:'min(480,ih)'" if mode == "preview" else ""
        quality = ["-crf", "30", "-preset", "ultrafast"] if mode == "preview" else ["-crf", "17", "-preset", "slow"]
        ffmpeg(d, "-i", f"in{suffix}", "-vf", f"{subs}{small},scale=trunc(iw/2)*2:trunc(ih/2)*2",
               "-c:v", "libx264", *quality, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "out.mp4")
        return (d / "out.mp4").read_bytes()

def main():
    st.set_page_config("SIN2TAM", "🎬", layout="wide")
    st.markdown("<style>h1{letter-spacing:-.03em;font-size:3rem!important}"
                ".stButton button,.stDownloadButton button{border-radius:8px;font-weight:700}</style>",
                unsafe_allow_html=True)
    st.title("SIN2TAM")
    st.write("සිංහල video in, தமிழ் subtitles out.")
    if not shutil.which("ffmpeg"):
        st.error("FFmpeg was not found. Install it, then restart."); st.stop()
    state = st.session_state
    with st.sidebar:
        st.header("Gemini key")
        saved = KEY_FILE.read_text().strip() if KEY_FILE.exists() else ""
        key = st.text_input("API key", saved, type="password").strip()
        a, b = st.columns(2)
        if a.button("Save key") and key:
            KEY_FILE.write_text(key); st.success("Key saved.")
        if b.button("Remove saved key"):
            KEY_FILE.unlink(missing_ok=True); st.rerun()
        model = st.text_input("Model", "gemini-3.8-flash")
        st.header("Style")
        preset = st.selectbox("Preset", list(PRESETS))
        text, outline, box, bold, size = PRESETS[preset]
        upload_font = st.file_uploader("Your own Tamil font", type=["ttf", "otf"])
        if upload_font:
            font = ImageFont.truetype(io.BytesIO(upload_font.getvalue()), 20).getname()[0]
        else:
            font = st.selectbox("Font", ["Nirmala UI", "Latha", "Vijaya"])
        style = {"font": font,
                 "size": st.slider("Size", 12, 40, size, key=f"s{preset}"),
                 "text": st.color_picker("Text colour", text, key=f"t{preset}"),
                 "outline": st.color_picker("Outline or box colour", outline, key=f"o{preset}"),
                 "box": st.toggle("Background box", box, key=f"x{preset}"),
                 "bold": st.toggle("Bold", bold, key=f"b{preset}"),
                 "align": {"Bottom": 2, "Middle": 5, "Top": 8}[st.radio("Position", ["Bottom", "Middle", "Top"], horizontal=True)],
                 "margin": st.slider("Distance from edge (%)", 0, 30, 7)}
        max_chars = st.slider("Characters per line", 18, 50, 32)
    font_file = upload_font.getvalue() if upload_font else None

    upload = st.file_uploader("Choose a Sinhala video", type=["mp4", "mov", "mkv", "webm"])
    if not upload:
        st.stop()
    if state.get("file_id") != upload.file_id:
        for k in ("table", "preview", "full"):
            state.pop(k, None)
        state.file_id, state.run = upload.file_id, state.get("run", 0) + 1
    video, suffix = upload.getvalue(), Path(upload.name).suffix.lower()

    if st.button("Create Tamil subtitles", type="primary"):
        if not key:
            st.warning("Paste your Gemini key in the sidebar first.")
        else:
            try:
                with st.spinner("Listening and translating."):
                    table = make_subtitles(video, suffix, key, model, st.progress(0.0))
                if table.empty:
                    st.warning("No speech was found.")
                else:
                    state.table, state.run = table, state.run + 1
            except Exception as e:
                st.error(f"Could not create subtitles: {e}")
    if "table" not in state:
        st.video(video); st.stop()

    edit_tab, preview_tab, export_tab = st.tabs(["Edit text", "Preview", "Download"])
    with edit_tab:
        st.write("Fix any wrong words or timings (seconds). Add or delete rows as needed.")
        edited = st.data_editor(state.table, key=f"e{state.run}", num_rows="dynamic",
                                hide_index=True, width="stretch", height=420)
        if st.button("Translate again from my Sinhala"):
            try:
                state.table, state.run = retranslate(edited, key, model), state.run + 1
                st.rerun()
            except requests.RequestException as e:
                st.error(f"Could not reach Gemini: {e}")
            except (RuntimeError, ValueError, KeyError) as e:
                st.error(f"Translation failed: {e}")
    events = list(cues(edited, max_chars))
    if not events:
        st.info("Add some Tamil text to preview it."); st.stop()
    signature = (edited.to_json(), json.dumps(style), max_chars, hash(font_file))
    with preview_tab:
        i = st.select_slider("Check a line", range(len(events)), format_func=lambda n: f"{events[n][0]:.1f}s")
        start, end, line = events[i]
        try:
            st.image(render(video, suffix, [(0, 10, line)], style, font_file, "frame", (start + end) / 2))
            if st.button("Play preview with sound"):
                with st.spinner("Making a quick preview."):
                    state.preview = (signature, render(video, suffix, events, style, font_file, "preview"))
            if state.get("preview", ("",))[0] == signature:
                st.video(state.preview[1])
        except RuntimeError as e:
            st.error(f"Preview failed: {e}")
    with export_tab:
        srt = "\n".join(f"{n}\n{stamp(a, True)} --> {stamp(b, True)}\n{t}\n" for n, (a, b, t) in enumerate(events, 1))
        st.download_button("Download subtitle file (.srt)", srt.encode("utf-8"), "tamil.srt")
        if st.button("Render full-quality video", type="primary"):
            try:
                with st.spinner("Rendering. Long videos take a while."):
                    state.full = (signature, render(video, suffix, events, style, font_file, "full"))
            except RuntimeError as e:
                st.error(f"Rendering failed: {e}")
        if state.get("full", ("",))[0] == signature:
            st.download_button("Download video", state.full[1], "sin2tam.mp4", "video/mp4")

if __name__ == "__main__":
    main()
