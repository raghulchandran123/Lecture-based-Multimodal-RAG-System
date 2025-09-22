import os
import whisper
import torch
model=whisper.load_model("base").to("cuda")
all_text=""
for i in os.listdir():
    if i.endswith(".m4a"):
        result=model.transcribe(i)
        all_text+=result['text']
all_text
a=open("all_text.txt","w",encoding="utf-8")
a.write(all_text)
a.close()