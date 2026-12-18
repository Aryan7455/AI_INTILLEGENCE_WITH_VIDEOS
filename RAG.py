import requests
import os
import json
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib
from openai import OpenAI


def create_embeddings(text_lst):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_lst
    })
    embeddings = r.json()["embeddings"]
    return embeddings

def inference(prompt):
    r= requests.post("http://localhost:11434/api/generate", json={
        # "model" : "deepseek-r1",
        "model" : "llama3.2",
        "prompt" : prompt,
        "stream" : False
    })
    response=r.json()
    print(response)
    return response

# def inference_openai(prompt):
#     response=client.responses.create(
#         model="gpt-5",
#         input=prompt
#     )
#     return response.output_text


df=joblib.load("embeddings.joblib")


incoming_query=input("Enter your query: ")
query_embedding=create_embeddings([incoming_query])[0]
# print(query_embedding)
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding'].shape))

similarites=cosine_similarity(np.vstack(df['embedding']), [query_embedding]).flatten()
# print(similarites)
top_result=3
max_index=similarites.argsort()[::-1][0:top_result]
# print(max_index)
new_df=df.iloc[max_index]
# print(new_df[["title","chunk_id","text"]])
prompt=f''' I am teaching a cource.Here are video subtitles chunks containing video title,
video number , Start time in seconds, End time in seconds, the text at that time.
{new_df[["title","chunk_id","start","end","text"]].to_json(orient="records")}
 _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _
 {incoming_query}
User asked this question related to the video chunks, you have to answer in a human 
way(don't mention the above format, its just for you) where and how much 
content is tought in which video (i which video and at what timestamp) and guide the user to go that perticular video.
if user ask unrelated question then answer "I am sorry I can only answer questions related to these video contents"


'''
with open("prompt.txt","w") as f:
    f.write(prompt)

response=inference(prompt)["response"]
print(response)

# response= inference_openai(prompt) can be used to get better response but paid

with open("response.txt","w") as f:
    f.write(response)
# for index, item in new_df.iterrows():
#     print(index, item['title'], item['chunk_id'], item['text'],item['start'],item['end'])