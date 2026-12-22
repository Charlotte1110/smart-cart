# Smart Shopping Cart Assistant

A prototype assistant for a smart shopping cart. It keeps a shopping list, tracks fruit placed in the cart with a camera, takes voice commands, reads the remaining list aloud, and plans a route through the store.

🏆 **Outstanding Project**, Shanghai Jiao Tong University Winter AI Camp

<p align="center">
  <img src="images/interaction-tab.png" alt="Interaction tab with voice input and visual recognition buttons" width="45%">
  &nbsp;
  <img src="images/shopping-list-tab.png" alt="Shopping list tab with sliders and finished checkboxes" width="45%">
</p>
<p align="center">
  <img src="images/list-output.png" alt="Shopping list output showing remaining apples, bananas, and oranges" width="70%">
</p>
<p align="center"><em>Interface from the camp version. The current version adds a navigation tab and live tracking.</em></p>

## Features

- **Item tracking.** The camera feed runs YOLOv8 detection with ByteTrack multi-object tracking, so each apple, banana, or orange gets a persistent ID across frames. An item counts once it has been tracked for 5 frames, which filters out one-off false detections. A live counter is drawn on the video, and when you finish, the tracked items are subtracted from the shopping list.
- **Voice commands.** Speech is transcribed with Baidu AI Cloud speech recognition (Mandarin), and the app removes the items you name, for example "删去两个苹果和3个橘子" (remove two apples and three oranges). Both Arabic and Chinese numerals work.
- **Spoken feedback.** After a camera session, the updated list is read aloud with Baidu text-to-speech.
- **Manual editing.** A separate tab lets you remove items with sliders or mark an item as finished.
- **Route planning.** The store is modeled as a grid with an entrance, an exit, and a shelf for each fruit. The app finds the shortest route (by Manhattan distance) from the entrance through every needed item to the exit, by checking every order of the items. With no input, it plans a route for everything still on the list.

The interface is built with Gradio and has three tabs: 交互模块 (Interaction), 购物单记录 (Shopping List), and 导航 (Navigation). Interface labels and spoken output are in Chinese.

## How it works

```
Camera ──► YOLOv8n detection ──► ByteTrack IDs ──► confirmed items ──┐
Microphone ──► Baidu ASR ──► parse "两个苹果" ───────────────────────┤
Manual sliders ──────────────────────────────────────────────────────┤
                                                                     ▼
                                                         Shopping list (shared)
                                                          │        │        │
                                              Gradio display   Baidu TTS   Route planner
```

Detection uses the pretrained `yolov8n.pt` model from Ultralytics, filtered to COCO class IDs 47 (apple), 46 (banana), and 49 (orange). Each track is assigned the class it was detected as most often, so a brief misclassification doesn't change the count.

## Getting started

**Requirements:** Python 3.9+, a webcam, a microphone, and a [Baidu AI Cloud](https://cloud.baidu.com/) speech app (for the App ID, API key, and secret key). The camera and list features work without Baidu credentials. Only voice input and spoken output need them.

```bash
git clone https://github.com/charlotte1110/smart-cart.git
cd smart-cart
pip install -r requirements.txt
```

Set your Baidu credentials as environment variables:

```bash
export BAIDU_APP_ID="your-app-id"
export BAIDU_API_KEY="your-api-key"
export BAIDU_SECRET_KEY="your-secret-key"
```

Then run:

```bash
python app.py
```

Gradio prints a local URL to open in your browser.

- **Camera:** click 视觉识别 (Visual Recognition), hold fruit up to the camera or place it in view, and press **q** in the camera window when you're done.
- **Voice:** click 开始录音 (Start Recording), say which items to remove, then click 停止录音 (Stop Recording).
- **Route:** in the Navigation tab, type item names (in English or Chinese) or leave the box empty, then click 规划路线 (Plan Route).

The YOLOv8n weights download automatically the first time the app runs.

## Project structure

```
smart-cart/
├── app.py            # Gradio app: tracking, voice, shopping list, navigation
├── images/           # screenshots used in this README
├── requirements.txt
└── README.md
```

## Updates since the camp

The camp version detected fruit in single frames captured with the space bar. After the camp, I:

- replaced single-frame capture with continuous ByteTrack tracking,
- connected voice input to the shopping list, as the original design intended,
- rewrote the route planner, which had crashed before returning a route,
- fixed bugs where camera results never reached the interface, counts could go negative, saved audio was in the wrong format, and the list reset between actions,
- moved credentials out of the code and removed hard-coded file paths.
 

## Limitations and next steps

- The pretrained model recognizes only the three fruit classes in COCO. A model fine-tuned on product images could cover a real store's inventory.
- If an item leaves the frame and comes back, the tracker may give it a new ID and count it twice. Counting items as they cross into a defined cart region would be more robust.
- The store layout and starting list are hard-coded. The route planner checks every order of items, which is fine for a few items but would need a heuristic for a full shopping list.
