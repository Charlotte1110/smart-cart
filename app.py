# from openai import OpenAI
from aip import AipSpeech
import gradio as gr
from ultralytics import YOLO
import speech_recognition as sr
import threading
import cv2
from playsound import playsound
from pydub import AudioSegment
from pydub.playback import play
import shutil
import os
'''# os.environ['OPENAI_API_KEY'] is read from your environment, never hard-coded

# client = OpenAI()

def format_chat_prompt(message, chat_history):
    prompt = []
    for turn in chat_history:
        user_message, bot_message = turn
        msg = {'role':'user','content':user_message}
        prompt.append(msg)
        msg = {'role':'assistant','content':bot_message}
        prompt.append(msg)
    msg={'role':'user','content':message}
    prompt.append(msg)
    return prompt

def get_completion(prompt, client_instance, model="gpt-4"):
    messages = prompt
    response = client_instance.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0,
        )
    return response.choices[0].message.content
'''

# Baidu AI Cloud credentials are read from environment variables (see README)
APP_ID = os.environ.get('BAIDU_APP_ID', '')
API_KEY = os.environ.get('BAIDU_API_KEY', '')
SECRET_KEY = os.environ.get('BAIDU_SECRET_KEY', '')

# Folders for captured frames and cached detection results
CAPTURE_DIR = 'captures/'
os.makedirs(CAPTURE_DIR, exist_ok=True)
os.makedirs('runs/cache', exist_ok=True)
a0=5
b0=12
c0=2
fruit_counts = {
        "苹果":a0,
        "香蕉":b0,
        "橘子":c0
    }
client = AipSpeech(APP_ID, API_KEY, SECRET_KEY)
str="苹果还需{a}个\n香蕉还需{b}个\n橘子还需{o}个\n"
def save_dict_to_markdown(data, filename):
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("# 水果数量\n\n")  # 文件标题
            f.write("| 水果 | 数量 |\n")
            f.write("|------|------|\n")
            for fruit, count in data.items():
                f.write(f"| {fruit} | {count} |\n")

# 保存字典到 markdown 文件

save_dict_to_markdown(fruit_counts, 'fruit_counts.md')
# 调用百度智能云asr接口
def get_text(wav_bytes):
    result = client.asr(wav_bytes, 'wav', 16000, {'dev_pid': 1537})
    try:
        text = result['result'][0]  # 返回值中包含多项参数，此处只需识别结果的文本
    except Exception as e:
        print(e)
        text = ""
    return text

class Recorder:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.is_recording = False
        self.transcribed_text = ""
    def start_recording(self):
        self.is_recording = True
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source)
            while self.is_recording:
                audio = self.recognizer.listen(source)
                audio_data = audio.get_wav_data(convert_rate=16000)
                self.transcribed_text = get_text(audio_data)
    def stop_recording(self):
        self.is_recording = False
recorder = Recorder()

def start_recording():
    threading.Thread(target=recorder.start_recording).start()
    return "正在录音..."

def stop_recording():
    recorder.stop_recording()
    return "停止录音。识别结果: " + recorder.transcribed_text

def visualbutton():
    model = YOLO('yolov8n.pt')
    cap = cv2.VideoCapture(0)
    list={'apple':10,'banana':5,'orange':3}
    window_name = "Camera Feed"
    i=0
    s1=0
    s2=0
    s3=0
    while True:
        ret, frame = cap.read()

        if not ret:
            print("无法读取图像")
            break
        cv2.imshow(window_name, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  
            image_path = 'captured_image'
            cv2.imwrite(CAPTURE_DIR+image_path+'.jpg', frame)
            print(f"照片已保存为 {image_path}")

            results = model.predict(source=CAPTURE_DIR+image_path+'.jpg',project='runs', name='result', conf=0.5, save=True, save_txt=True, save_conf=True)

            txt_file='runs/result/labels/'+image_path+'.txt'
            i+=1
            dst_file='runs/cache/back'+repr(i)+'.txt'
            shutil.copy(txt_file, dst_file)
            txt_pic='runs/result/'+image_path+'.jpg'
            dst_pic='runs/cache/back'+repr(i)+'.jpg'
            shutil.copy(txt_pic, dst_pic)
            with open(txt_file, 'r')as file:
                content=file.readlines()
            # print(content)
            for item in content:
                # print(item)
                classes = int(item.split()[0])
                # print(classes)
                # if classes==0:
                #     print('person!')
                if classes==47:
                    # list['apple']-=1
                    s1+=1
                elif classes==46:
                    # list['banana']-=1
                    # print(1)
                    s2+=1
                elif classes==49:
                    # list['orange']-=1
                    s3+=1
            # print(list)
            # edit(s1,s2,s3,' ',' ',' ')
            path='runs/result'
            shutil.rmtree(path)
        if key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    num = {
        "苹果":a0-s1,
        "香蕉":b0-s2,
        "橘子":c0-s3
    }
    a=a0-s1
    b=b0-s2
    o=c0-s3
    save_dict_to_markdown(num,'fruit_counts.md')
    read_text="苹果还需"+repr(a)+"个,香蕉还需"+repr(b)+"个,橘子还需"+repr(o)+"个"
    print(read_text)
    result  = client.synthesis(read_text,'zh',1, {
        'vol': 5,       #音量参数
        'per': 0,       #音色参数（用绕口令对比，0较为清晰）
    })
    if not isinstance(result, dict):
        with open('audio.wav', 'wb') as f:
            f.write(result)
        f.close()
        # print("successful")
        # audio = AudioSegment.from_wav("audio.wav")
        # play(audio)
    # playsound("audio.wav")
    # save_dict_to_markdown(num, 'fruit_counts.md')
    # content=
    # with open("fruit_counts.md", "w", encoding="utf-8") as file:
    #     file.write(content)
    # return edit(s1,s2,s3,' ',' ',' ')

def edit(s1,s2,s3,Apl,Ban,Org):
    a=a0
    a=a-s1
    if a < 0:
        a=0
    if Apl == ["finished"]:
        a=0  
    b=b0
    b=b-s2
    if b<0:
        b=0
    if Ban == ["finished"]:
        b=0    
    c=c0
    c=c-s3
    if c<0:
        c=0
    if Org == ["finished"]:
        c=0 
    return f"苹果还需{a}个\n香蕉还需{b}个\n橘子还需{c}个\n"

#界面
with gr.Blocks() as tab_chat:
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label='promt')
    '''clear = gr.ClearButton([msg, chatbot])
    
    def respond(message, chat_history):
        promt_with_history=format_chat_prompt(message,chat_history)
        print(promt_with_history)
        bot_message = get_completion(promt_with_history,client)
        chat_history.append((message, bot_message))
        return "", chat_history

    myinput.click(respond,[msg, chatbot], [msg, chatbot]) 
    msg.submit(respond, [msg, chatbot], [msg, chatbot])
    '''
    start_button = gr.Button("开始录音")
    stop_button = gr.Button("停止录音")
    output_text = gr.Textbox(label="识别结果", interactive=False)

    start_button.click(start_recording, outputs=output_text)
    stop_button.click(stop_recording, outputs=output_text)
    # gr.Button("视觉识别")

    # gr.Button("语言输入")
    Visual=gr.Button("视觉识别")
    # output=gr.Textbox(label="输出",interactive=False)
    Visual.click(visualbutton,)

def read_fruit_counts_from_markdown(filename):
    # 初始化变量

    # 打开并读取文件
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
            # 查找包含水果数量的行
                if "苹果" in line:
                    a0 = int(line.split("|")[2].strip())  # 提取苹果数量
                elif "橘子" in line:
                    b0 = int(line.split("|")[2].strip())  # 提取橘子数量
                elif "香蕉" in line:
                    c0 = int(line.split("|")[2].strip())  # 提取香蕉数量

        return a0, b0, c0

with gr.Blocks() as tab_show:    
    
# 调用函数并将值赋给变量
    a0, b0, c0 = read_fruit_counts_from_markdown('fruit_counts.md')

# 输出结果
    print(f"苹果的数量:{a0}")
    print(f"香蕉的数量:{b0}")
    print(f"橘子数量:{c0}")
    
    apple_slider = gr.Slider(0, 100, value=4, label="减少几个苹果")
    banana_slider = gr.Slider(0, 100, value=4, label="减少几个香蕉")
    orange_slider = gr.Slider(0, 100, value=4, label="减少几个橘子")
    
    apple_checkbox = gr.CheckboxGroup(["finished"], label="苹果")
    banana_checkbox = gr.CheckboxGroup(["finished"], label="香蕉")
    orange_checkbox = gr.CheckboxGroup(["finished"], label="橘子")
    
    submit_btn = gr.Button("提交")
    output_text = gr.Textbox(label="输出", interactive=False)

    submit_btn.click(
        edit,
        inputs=[
            apple_slider,
            banana_slider,
            orange_slider,
            apple_checkbox,
            banana_checkbox,
            orange_checkbox
        ],
        outputs=output_text
    )

with gr.Blocks() as tab_navigate:

    fruit={'apple':1,'banana':2,'orange':3}
    anti={1:'apple',2:'banana',3:'orange'}
    loc=[(0,0),(2,1),(3,0),(4,4),(0,2)]
    flag=[True,False,False,False,True]
    n=0

    def dis(a,b):
        return abs(a[0]-b[0])+abs(a[1]-b[1])

    def f(p,t):
        if t==0:
            return (dis(loc[p],loc[4]),0)
        ans=0xffff
        for i in range(1,4):
            if flag[i]:
                flag[i]=False
            t-=1
            # ans=min(ans,f(i,t)+dis(loc[p],loc[i]))
            tmp=f(i,t)
            m=tmp[0]+dis(loc[p],loc[i])
            if ans>m:
                ans=m
                br=tmp[1]*10+i
                flag[i]=True
                t+=1
    # print(ans)
        return (ans,br)

    def nav(str):
        
        if 'apple'in str:
            flag[fruit['apple']]=True
            n+=1
        if 'banana'in str:
            flag[fruit['banana']]=True
            n+=1
        if 'orange'in str:
            flag[fruit['orange']]=True
            n+=1
        print(flag)
        res=f(0,n)
        route=res[1]
        print('entrance','-->',end=' ')
        while not route==0:
            print(anti[route%10],'-->',end=' ')
            route//=10
        print('exit')
        return f"entrance-->{flag}-->exit"
    fn=nav,
    submit_button = gr.Button("提交")

    submit_button.click(
        nav,    # 处理函数
        inputs=gr.Textbox(label="输入框"), # 输入框
        outputs= gr.Textbox(label="输出框") # 输出框
        )
    
tabbed_interface = gr.TabbedInterface([tab_chat, tab_show,tab_navigate], ["交互模块", "购物单记录","导航"])
tabbed_interface.launch()

