import vllm
from vllm import SamplingParams
import argparse
from transformers import AutoTokenizer
import json
import os
import time
from utils import is_s3_path, write_data, load_data, download_s3_folder
import tempfile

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

    ans = model.generate(prompt_token_ids=queries, sampling_params=sampling_params)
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
            'answer': orig_data.get('answer', ''),
            'solution': orig_data.get('solution', ''),
            'prediction': [item.text for item in row.outputs],
            'token_ids': [item.token_ids for item in row.outputs],
            # 'cumulative_logprob': [item.cumulative_logprob for item in row.outputs],
            # 'logprobs': [[list(probs.values())[0].logprob for probs in item.logprobs] for item in row.outputs],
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
    model = vllm.LLM(
                model=pretrained,
                tokenizer=pretrained,
                tensor_parallel_size=tp_size,
                trust_remote_code=True,
                gpu_memory_utilization=0.97,
                max_model_len=max_model_len,
                max_num_seqs=64,
                swap_space=50,
                enforce_eager=True,
            )
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    
    best_of = args.best_of
    candidates = args.candidates
    temperature = args.temperature
    
    assert best_of >= candidates
    
    
    sampling_params = SamplingParams(max_tokens=max_model_len, 
                                temperature=temperature, 
                                top_p=0.95,
                                # the vllm version we used tends to fail frequently
                                # when using n>1, disable it for now
                                # n=candidates,
                                #best_of=best_of,
                                # not needed for general inference
                                # logprobs=1
                                )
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
    parser.add_argument('--limit', type=int, default=None,
                        help='limit number of data to run')
    parser.add_argument('--cot', action='store_true')
    parser.add_argument('--chat', action='store_true')
    args = parser.parse_args()
    main(args)