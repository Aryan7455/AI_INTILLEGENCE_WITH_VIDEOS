import whisper
import json

model=whisper.load_model("large-v2")
title="parent_interviews"
result=model.transcribe(audio= "audios/SEO and Core Web Vitals in HTML .mp3",
                        language="en",
                        task="transcribe")
print(result)
chunks=[]
for segment in result["segments"]:
    chunks.append({"title": title, "start": segment["start"], "end": segment["end"], "text": segment["text"]})
    chunks_with_metadata={"chunks":chunks, "text": result["text"]}
# print(chunks)
with open("output1.json", "w") as f:
    json.dump(chunks_with_metadata, f)