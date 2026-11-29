"""Real-browser test of the live agent: Chrome with a fake capture device that plays a recorded wav as the microphone.
The page's own getUserMedia + AudioWorklet + WebSocket path runs unmodified."""
import time

from playwright.sync_api import sync_playwright

WAV = r"C:\Users\user\Desktop\Projects\Avaz\tts-output\mic_fake.wav"
with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", headless=True, args=[
        "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream",
        f"--use-file-for-fake-audio-capture={WAV}", "--autoplay-policy=no-user-gesture-required"])
    ctx = b.new_context(permissions=["microphone"])
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto("http://127.0.0.1:8095/")
    page.click("#start")
    time.sleep(32)
    text = page.inner_text("body")
    print(text[:1400])
    print("page errors:", errors)
    b.close()
