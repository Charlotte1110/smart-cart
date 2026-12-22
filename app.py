"""
Smart Shopping Cart Assistant

A Gradio app that keeps a shopping list, tracks fruit placed in the cart with
YOLOv8 + ByteTrack, takes voice commands, reads the remaining list aloud, and
plans a route through the store.
"""
import os
import re
import threading
from collections import Counter, defaultdict
from itertools import permutations

import cv2
import gradio as gr
import speech_recognition as sr
from aip import AipSpeech
from pydub import AudioSegment
from pydub.playback import play
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Baidu AI Cloud credentials are read from environment variables (see README)
APP_ID = os.environ.get("BAIDU_APP_ID", "")
API_KEY = os.environ.get("BAIDU_API_KEY", "")
SECRET_KEY = os.environ.get("BAIDU_SECRET_KEY", "")

MODEL_PATH = "yolov8n.pt"
CONF_THRESHOLD = 0.5
MIN_TRACK_FRAMES = 5      # a track must appear in this many frames to count as an item
LIST_FILE = "fruit_counts.md"
AUDIO_FILE = "audio.wav"

# COCO class IDs used by the pretrained YOLOv8 model
COCO_TO_FRUIT = {47: "苹果", 46: "香蕉", 49: "橘子"}
FRUIT_EN = {"苹果": "apple", "香蕉": "banana", "橘子": "orange"}

DEFAULT_LIST = {"苹果": 5, "香蕉": 12, "橘子": 2}

# Store layout for navigation, as (x, y) grid coordinates
STORE_LAYOUT = {
    "入口": (0, 0),
    "苹果": (2, 1),
    "香蕉": (3, 0),
    "橘子": (4, 4),
    "出口": (0, 2),
}


# ---------------------------------------------------------------------------
# Shopping list
# ---------------------------------------------------------------------------

class ShoppingList:
    """Remaining quantity of each item, shared by every tab and saved to Markdown."""

    def __init__(self, initial, filename):
        self.remaining = dict(initial)
        self.filename = filename
        self.lock = threading.Lock()
        self.save()

    def remove(self, counts):
        """Subtract counts (e.g. {"苹果": 2}) from the list, never going below zero."""
        with self.lock:
            for fruit, n in counts.items():
                if fruit in self.remaining:
                    self.remaining[fruit] = max(0, self.remaining[fruit] - int(n))
            self.save()
        return self.summary()

    def finish(self, fruit):
        with self.lock:
            self.remaining[fruit] = 0
            self.save()

    def needed(self):
        return [fruit for fruit, n in self.remaining.items() if n > 0]

    def summary(self):
        lines = [f"{fruit}还需{n}个" for fruit, n in self.remaining.items()]
        if not self.needed():
            lines.append("购物清单已完成！")
        return "\n".join(lines)

    def save(self):
        with open(self.filename, "w", encoding="utf-8") as f:
            f.write("# 水果数量\n\n")
            f.write("| 水果 | 数量 |\n")
            f.write("|------|------|\n")
            for fruit, count in self.remaining.items():
                f.write(f"| {fruit} | {count} |\n")


# ---------------------------------------------------------------------------
# Baidu speech recognition and synthesis
# ---------------------------------------------------------------------------

_speech_client = None


def get_speech_client():
    global _speech_client
    if _speech_client is None and APP_ID and API_KEY and SECRET_KEY:
        _speech_client = AipSpeech(APP_ID, API_KEY, SECRET_KEY)
    return _speech_client


def transcribe(wav_bytes):
    """Send 16 kHz WAV audio to Baidu ASR (Mandarin) and return the text."""
    client = get_speech_client()
    if client is None:
        print("Baidu credentials not set; skipping speech recognition.")
        return ""
    result = client.asr(wav_bytes, "wav", 16000, {"dev_pid": 1537})
    try:
        return result["result"][0]
    except (KeyError, IndexError, TypeError):
        print("Speech recognition failed:", result)
        return ""


def speak(text):
    """Read text aloud with Baidu TTS."""
    client = get_speech_client()
    if client is None:
        print("Baidu credentials not set; skipping speech output.")
        return
    # aue=6 asks for WAV output (the default is MP3)
    result = client.synthesis(text, "zh", 1, {"vol": 5, "per": 0, "aue": 6})
    if isinstance(result, dict):  # the API returns a dict when it fails
        print("Speech synthesis failed:", result)
        return
    with open(AUDIO_FILE, "wb") as f:
        f.write(result)
    try:
        play(AudioSegment.from_wav(AUDIO_FILE))
    except Exception as e:
        print("Could not play audio:", e)


# ---------------------------------------------------------------------------
# Voice commands
# ---------------------------------------------------------------------------

CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
NUMBER = r"(\d+|[零一二两三四五六七八九十]+)"


def chinese_to_int(s):
    """Convert "3", "三", "十二" or "二十三" to an int."""
    if s.isdigit():
        return int(s)
    if "十" in s:
        tens, _, ones = s.partition("十")
        return CN_DIGITS.get(tens, 1) * 10 + CN_DIGITS.get(ones, 0)
    total = 0
    for ch in s:
        total = total * 10 + CN_DIGITS.get(ch, 0)
    return total


def parse_voice_command(text):
    """Find which items to remove, e.g. "删去两个苹果和3个橘子" -> {"苹果": 2, "橘子": 3}.

    An item named without a number counts as one.
    """
    counts = {}
    for fruit in DEFAULT_LIST:
        if fruit not in text:
            continue
        match = (re.search(NUMBER + r"\s*[个根只]?\s*" + fruit, text)
                 or re.search(fruit + r"\s*" + NUMBER, text))
        counts[fruit] = chinese_to_int(match.group(1)) if match else 1
    return counts


class Recorder:
    """Records from the microphone in a background thread until stopped."""

    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.is_recording = False
        self.thread = None
        self.transcripts = []

    def _record_loop(self):
        with sr.Microphone(sample_rate=16000) as source:
            self.recognizer.adjust_for_ambient_noise(source)
            while self.is_recording:
                try:
                    audio = self.recognizer.listen(source, timeout=1, phrase_time_limit=8)
                except sr.WaitTimeoutError:
                    continue
                text = transcribe(audio.get_wav_data(convert_rate=16000, convert_width=2))
                if text:
                    self.transcripts.append(text)

    def start(self):
        if self.is_recording:
            return "已经在录音..."
        self.transcripts = []
        self.is_recording = True
        self.thread = threading.Thread(target=self._record_loop, daemon=True)
        self.thread.start()
        return "正在录音..."

    def stop(self):
        self.is_recording = False
        if self.thread is not None:
            self.thread.join(timeout=10)  # let the last phrase finish transcribing
        return "".join(self.transcripts)


# ---------------------------------------------------------------------------
# Vision: detection + tracking
# ---------------------------------------------------------------------------

def count_tracked_items(frames_seen, class_votes, min_frames=MIN_TRACK_FRAMES):
    """Count each confirmed track once, using the class it was most often detected as.

    Tracks seen in fewer than min_frames frames are ignored, which filters out
    one-off false detections.
    """
    counts = Counter()
    for track_id, n_frames in frames_seen.items():
        if n_frames >= min_frames:
            cls = class_votes[track_id].most_common(1)[0][0]
            counts[COCO_TO_FRUIT[cls]] += 1
    return dict(counts)


def track_cart():
    """Track fruit in the live camera feed until q is pressed, then update the list."""
    model = YOLO(MODEL_PATH)  # a fresh model so track IDs start over each session
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return "无法打开摄像头"

    frames_seen = defaultdict(int)       # track ID -> number of frames it appeared in
    class_votes = defaultdict(Counter)   # track ID -> class ID -> votes
    window = "Smart Cart Camera (press q to finish)"
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("无法读取图像")
                break
            result = model.track(frame, persist=True, conf=CONF_THRESHOLD,
                                  classes=list(COCO_TO_FRUIT), tracker="bytetrack.yaml",
                                  verbose=False)[0]
            if result.boxes.id is not None:
                ids = result.boxes.id.int().tolist()
                classes = result.boxes.cls.int().tolist()
                for track_id, cls in zip(ids, classes):
                    frames_seen[track_id] += 1
                    class_votes[track_id][cls] += 1

            counts = count_tracked_items(frames_seen, class_votes)
            annotated = result.plot()
            label = "  ".join(f"{FRUIT_EN[f]}: {counts.get(f, 0)}" for f in DEFAULT_LIST)
            cv2.putText(annotated, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(window, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    counts = count_tracked_items(frames_seen, class_votes)
    summary = shopping_list.remove(counts)
    speak(summary.replace("\n", "，"))
    found = "，".join(f"{fruit}{n}个" for fruit, n in counts.items()) or "没有识别到商品"
    return f"识别到: {found}\n\n{summary}"


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def plan_route(items):
    """Shortest route from the entrance through every item to the exit.

    Tries every order of the items, which is fast for a handful of items.
    """
    best_order, best_dist = (), None
    for order in permutations(items):
        stops = ["入口", *order, "出口"]
        dist = sum(manhattan(STORE_LAYOUT[a], STORE_LAYOUT[b]) for a, b in zip(stops, stops[1:]))
        if best_dist is None or dist < best_dist:
            best_order, best_dist = order, dist
    return best_order, best_dist


def parse_item_names(text):
    lowered = text.lower()
    return [fruit for fruit in DEFAULT_LIST if fruit in text or FRUIT_EN[fruit] in lowered]


# ---------------------------------------------------------------------------
# Gradio handlers
# ---------------------------------------------------------------------------

def on_start_recording():
    return recorder.start()


def on_stop_recording():
    text = recorder.stop()
    if not text:
        return "停止录音。没有识别到语音。"
    counts = parse_voice_command(text)
    if not counts:
        return f"停止录音。识别结果: {text}\n没有识别到商品名称。"
    return f"停止录音。识别结果: {text}\n\n{shopping_list.remove(counts)}"


def on_manual_update(apple, banana, orange, apple_done, banana_done, orange_done):
    shopping_list.remove({"苹果": apple, "香蕉": banana, "橘子": orange})
    for fruit, done in (("苹果", apple_done), ("香蕉", banana_done), ("橘子", orange_done)):
        if done:
            shopping_list.finish(fruit)
    return shopping_list.summary()


def on_navigate(text):
    # Use the items typed in, or everything still on the shopping list
    items = parse_item_names(text) if text.strip() else shopping_list.needed()
    order, dist = plan_route(items)
    route = " --> ".join(["入口", *order, "出口"])
    return f"{route}\n总距离: {dist}"


def build_ui():
    with gr.Blocks() as tab_interact:
        start_button = gr.Button("开始录音")
        stop_button = gr.Button("停止录音")
        visual_button = gr.Button("视觉识别")
        output = gr.Textbox(label="结果", interactive=False, lines=6)
        start_button.click(on_start_recording, outputs=output)
        stop_button.click(on_stop_recording, outputs=output)
        visual_button.click(track_cart, outputs=output)

    with gr.Blocks() as tab_list:
        current = gr.Textbox(label="当前购物清单", value=shopping_list.summary,
                             interactive=False, lines=4)
        apple_slider = gr.Slider(0, 20, value=0, step=1, label="减少几个苹果")
        banana_slider = gr.Slider(0, 20, value=0, step=1, label="减少几个香蕉")
        orange_slider = gr.Slider(0, 20, value=0, step=1, label="减少几个橘子")
        apple_done = gr.Checkbox(label="苹果已完成")
        banana_done = gr.Checkbox(label="香蕉已完成")
        orange_done = gr.Checkbox(label="橘子已完成")
        submit_button = gr.Button("提交")
        submit_button.click(
            on_manual_update,
            inputs=[apple_slider, banana_slider, orange_slider,
                    apple_done, banana_done, orange_done],
            outputs=current,
        )

    with gr.Blocks() as tab_navigate:
        nav_input = gr.Textbox(label="想去的商品（留空则使用购物清单）")
        nav_button = gr.Button("规划路线")
        nav_output = gr.Textbox(label="路线", interactive=False)
        nav_button.click(on_navigate, inputs=nav_input, outputs=nav_output)

    return gr.TabbedInterface([tab_interact, tab_list, tab_navigate],
                              ["交互模块", "购物单记录", "导航"])


shopping_list = ShoppingList(DEFAULT_LIST, LIST_FILE)
recorder = Recorder()

if __name__ == "__main__":
    build_ui().launch()
