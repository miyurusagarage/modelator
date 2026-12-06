"""Collect llama.cpp reference data from a running llama-server: rendered prompts + token ids for test messages,
and a long greedy continuation. python llama_oracle.py URL out.json"""
import json, sys
import requests

url, out = sys.argv[1], sys.argv[2]
msgs_sets = {
    "prose": [{"role": "user", "content": "[run 1] Write a detailed 700-word essay about how bread is made."}],
    "count": [{"role": "user", "content": "[run 1] Count from 1 to 400, separated by commas, no other text."}],
    "long": [{"role": "system", "content": "You are a careful assistant. Answer in plain prose without lists."},
             {"role": "user", "content": (
                 "Here is some background. The harbour town of Wrenmouth sits at the mouth of a slow river. For two "
                 "hundred years its economy rested on herring, then on shipbuilding, and lately on tourists who come "
                 "for the cliffs and the old lighthouse. The lighthouse was automated in 1987; its last keeper, a "
                 "woman named Agnes Pell, kept a diary of storms, wrecks and the slow arrival of electricity. The town "
                 "council now wants to turn the keeper's cottage into a museum, but a developer has offered to buy it "
                 "for holiday flats. Residents are split: older families favour the museum, younger ones want the jobs "
                 "the flats might bring, and the fishing cooperative worries about parking near the quay. "
                 "Write a balanced article of about 500 words for the town newsletter that explains the choice, "
                 "quotes two invented residents on each side, and ends with the date of the public meeting.")}],
}
res = {}
for name, msgs in msgs_sets.items():
    r = requests.post(url + "/apply-template", json={"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}}).json()
    text = r["prompt"]
    t = requests.post(url + "/tokenize", json={"content": text, "add_special": False, "parse_special": True}).json()
    res[name] = {"messages": msgs, "text": text, "ids": t["tokens"]}
    print(name, len(t["tokens"]), repr(text[-60:]))
ids = res["long"]["ids"]
c = requests.post(url + "/completion", json={"prompt": ids, "n_predict": 300, "temperature": 0, "top_k": 1,
                                          "cache_prompt": False, "return_tokens": True, "ignore_eos": True}).json()
res["long"]["gen_ids"] = c["tokens"]
res["long"]["gen_text"] = c["content"]
print("long gen", len(c["tokens"]), repr(c["content"][:200]))
json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
