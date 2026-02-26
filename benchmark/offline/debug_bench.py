# Adapted from: https://github.com/GeeeekExplorer/nano-vllm/blob/main/bench.py

import time
from random import randint, seed

from minisgl.core import SamplingParams
from minisgl.llm import LLM

import sys
from pathlib import Path
def main():
    seed(0)
    num_seqs = 256
    max_input_len = 1024
    max_ouput_len = 128

    # align the hyperparameters
    # cuda_graph_max_bs=0 是禁用cuda graph
    llm = LLM(
        "/home/admin/zhangmaolin7/models/Qwen3-0.6B/", max_seq_len_override=4096, max_extend_tokens=16384, cuda_graph_max_bs=0,cache_type="radix"
    )

    prompt_token_ids = [
        [randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)
    ]
    sampling_params = [
        SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len))
        for _ in range(num_seqs)
    ]
    #llm.generate(["Benchmark: "], SamplingParams(temperature=0.6))  # to warm up flashinfer
    t = time.time()
    result = llm.generate(["list all prime numbers within 100","111+234=?"], SamplingParams(temperature=0.6))
    # llm.generate(prompt_token_ids, sampling_params)
    t = time.time() - t
    print(f" result={result}")
    print(f"duration = {t}")
    print("=" * 60)
    print("call second")
    print("=" * 60)
    t = time.time()
    result = llm.generate(["list all prime numbers within 100","111+234=?"], SamplingParams(temperature=0.6))
    # llm.generate(prompt_token_ids, sampling_params)
    t = time.time() - t
    print(f"2. result={result}")
    print(f"2. duration = {t}")
    #total_tokens = sum(sp.max_tokens for sp in sampling_params)
    #throughput = total_tokens / t
    #print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")


if __name__ == "__main__":
    main()
