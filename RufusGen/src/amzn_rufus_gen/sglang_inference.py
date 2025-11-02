
import argparse
from transformers import AutoTokenizer
import json
import os
import time
from utils import is_s3_path, write_data, load_data, download_s3_folder
import tempfile
import sglang as sgl
import asyncio


def generate(model, tokenizer, data, sampling_params, output_path, candidates=1, cot=False, chat_format=False):
    if cot:
        append_tokens = tokenizer.encode("Let's think step by step.", add_special_tokens=False)

    queries = []
    for row in data:
        if "conversation" not in row and 'problem' not in row:
            continue
        if chat_format:
            chat = row['conversation']
        else:
            chat = [
                {"role": 'user',
                "content": row['problem']}
            ]
        text = tokenizer.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
        if cot:
            text += append_tokens
        queries += [text] * candidates

    ans = model.generate(input_ids=queries, sampling_params=sampling_params)
    results = []
    for i, row in enumerate(ans):
        #assert row.prompt_token_ids == queries[i]
        orig_data = data[i//candidates]
        output_row = {
            'id': orig_data.get('id', ''),
            'split': orig_data.get('split', ''),
            'task': orig_data.get("task", ''),
            'question': orig_data.get('problem', ''),
            'conversation': orig_data.get('conversation', ''),
            'answer': orig_data.get('solution', ''),
            'language': orig_data.get('language', ''),
            'prediction': row['text']
        }
        results.append(json.dumps(output_row))
    
    write_data('\n'.join(results), output_path)
    time.sleep(5)



def main(args):
    assert len(args.input) == len(args.output), "number of input paths not equal to output paths"
    
    if args.max_len is not None:
        max_model_len = args.max_len
    else:
        max_model_len = 8192

    if args.tp is not None:
        tp_size = args.tp
    else:
        tp_size = 8
    origin_pretrained = args.model
    if is_s3_path(origin_pretrained):
        tmpdir = tempfile.TemporaryDirectory()
        download_s3_folder(origin_pretrained, tmpdir.name)
        pretrained = tmpdir.name
    else:
        pretrained = args.model
    model = sgl.Engine(model_path=pretrained, tp_size=tp_size,  log_level='info', enable_dp_attention='deepseek' in args.model.lower())

    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    
    best_of = args.best_of
    candidates = args.candidates
    temperature = args.temperature
    
    assert best_of >= candidates
    
    sampling_params = {"temperature": temperature, 
                        "top_p": 0.95,
                        "max_new_tokens": max_model_len,
                        #"n": candidates
                        }

    for i, input_path in enumerate(args.input):
        inf_data = load_data(input_path)
        if args.limit:
            inf_data = inf_data[: args.limit]
        output_path = os.path.join(args.output[i], f'{temperature}-{candidates}-{best_of}'.replace('.', '_'))
        print(output_path)
        generate(model, tokenizer, inf_data, sampling_params, output_path, candidates=candidates, cot=args.cot, chat_format=args.chat)
    if origin_pretrained.startswith("s3://"):
        tmpdir.cleanup()
        print("cleanup the temp folder")
            
    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, nargs='+',
                         help='input path')
    parser.add_argument('--output', type=str, nargs='+',
                        help='output path')
    parser.add_argument('--model', type=str,
                        help='model path')
    parser.add_argument('--temperature', type=float, default=0.8,
                         help='temperature')
    parser.add_argument('--candidates', type=int, default=1,
                        help='candidates')
    parser.add_argument('--best_of', type=int, default=1,
                        help='best_of')
    parser.add_argument('--tp', type=int, default=None,
                        help='tp')
    parser.add_argument('--max_len', type=int, default=None,
                        help='max_len')
    parser.add_argument('--cot', action='store_true')
    parser.add_argument('--chat', action='store_true')
    parser.add_argument('--limit', type=int, default=None,
                        help='limit number of data to run')
    args = parser.parse_args()
    main(args)