import json
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from corpus import rows
from lexicon import scan
from music_solver import solve,FIELDS

def compact(x):
    return json.dumps(x,ensure_ascii=False,separators=(',',':'))

class Qwen:
    def __init__(self):
        self.device='mps' if torch.backends.mps.is_available() else 'cpu'
        self.tok=AutoTokenizer.from_pretrained('models/qwen')
        self.model=AutoModelForCausalLM.from_pretrained('models/qwen',dtype=torch.float16 if self.device=='mps' else torch.float32).to(self.device).eval()
        self.examples=[]
        data=rows('fit')
        for action in ('build_scale','build_chord','list','chain'):
            self.examples.append(min((r for r in data if r['command']['intent']==action),key=lambda r:len(r['text'])))

    @torch.inference_mode()
    def predict(self,text,mode):
        command=mode>=3
        instruction=('Составь команду JSON для решателя. Действия и поля '+compact(FIELDS) if command
                     else 'Реши задание. Ответ JSON с ключом answer. Ноты C D E F G A B, знаки # и b. Для списка вложенные ответы. При нехватке данных ключ clarify.')
        messages=[dict(role='system',content=instruction+' Верни только один объект JSON без пояснений.')]
        for r in self.examples+[dict(text=text)]:
            question=r['text']
            if mode in (2,4):
                question+='\nСловарь '+compact([[s['text'],s.get('value')] for s in scan(question)])
            messages.append(dict(role='user',content=question))
            if 'command' in r:
                messages.append(dict(role='assistant',content=compact(r['command' if command else 'result'])))
        prompt=self.tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        x=self.tok(prompt,return_tensors='pt').to(self.device)
        n=x.input_ids.shape[1]
        ids=self.model.generate(**x,do_sample=False,max_new_tokens=256,pad_token_id=self.tok.eos_token_id)[0,n:]
        raw=self.tok.decode(ids,skip_special_tokens=True)
        out=dict(raw=raw,input_tokens=n,output_tokens=len(ids),result=None)
        try:
            obj=json.loads(raw.strip().removeprefix('```json').removesuffix('```'))
            if not isinstance(obj,dict): raise ValueError()
            if command:
                out.update(command=obj,result=solve(obj))
            else: out['result']=obj
        except (ValueError,TypeError,KeyError,IndexError):
            out['invalid']=True
        return out
