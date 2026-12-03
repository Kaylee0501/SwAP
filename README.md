<h1 align="center">
  <img src="assets/swap.svg" width="120" height="40" alt="SwAP">
</h1>

<h3 align="center">Stepwise Penalization for Length-Efficient<br>Chain-of-Thought Reasoning</h3>

<p align="center"><b>NeurIPS 2026</b></p>

<p align="center">
  <a href="https://arxiv.org/abs/2603.00296"><img src="https://img.shields.io/badge/arXiv-2603.00296-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="Paper on arXiv"></a>
  <a href="https://xintongli.notion.site/Stepwise-Penalization-for-Length-Efficient-Chain-of-Thought-Reasoning-4271c056671980a29a35c9aeb7ba4813"><img src="https://img.shields.io/badge/Notion-Blog-000000?style=flat-square&logo=notion&logoColor=white" alt="SwAP blog"></a>
  <a href="https://huggingface.co/models?author=Kaylee0501&amp;search=SwAP"><img src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?style=flat-square&logo=huggingface&logoColor=FFD21E" alt="SwAP models on Hugging Face"></a>
</p>

Reasoning models often overthink: many steps add length without making meaningful progress toward the answer. Penalizing total length alone can shorten useful reasoning along with redundant steps.

**SwAP** introduces **stepwise allocation of length penalties**. It uses the model's own log-probability gains to measure each step's contribution to the correct answer, then redistributes the overall penalty so that less informative steps receive larger penalties. This targets redundant reasoning while preserving useful steps, without an extra reward model.

<p align="center">
  <a href="assets/overview.png"><img src="assets/overview.png" width="100%" alt="SwAP overview: reasoning steps differ in information gain; adaptive penalties target less informative steps."></a>
</p>

## Results

<p align="center">
  <b>1.5B: 56.3% fewer tokens &nbsp; · &nbsp; Accuracy 42.3 → 46.5</b><br>
  <b>7B: 50.0% fewer tokens &nbsp; · &nbsp; Accuracy 57.8 → 59.5</b><br>
  <sub>Average pass@1 (%) across six math, science, and coding benchmarks.</sub>
</p>

<p align="center">
  <a href="assets/results.png"><img src="assets/results.png" width="100%" alt="Full paper results, Table 1: DeepSeek-Distill-Qwen-1.5B and 7B compared with all baselines across six benchmarks. SwAP achieves the highest average accuracy at both scales, with 56.3% and 50.0% fewer tokens than the base models."></a>
  <br><sub>Table 1 from the paper. Accuracy ↑ / generated tokens ↓.</sub>
</p>

## Setup & quick start

```bash
git clone https://github.com/Kaylee0501/SwAP.git
cd SwAP
python3.12 -m venv .venv
source .venv/bin/activate
bash scripts/install.sh
```

Try [SwAP-1.5B](https://huggingface.co/Kaylee0501/SwAP-1.5B):

```bash
CUDA_VISIBLE_DEVICES=0 python -m swap.infer \
  --prompt "Find all real x such that x^2 - 5x + 6 = 0."
```

## Training

Prepare [DeepScaleR](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset), then train SwAP-1.5B on eight H100 GPUs:

```bash
python -m swap.prepare_data train
GPUS=0,1,2,3,4,5,6,7 bash scripts/train_1.5b.sh algorithm.theta=0.3
```

**Tune compression with θ.** `algorithm.theta` weights the step-wise objective, including progress rewards and adaptive length penalties. Larger values generally encourage stronger compression and can trade off accuracy. The default is **0.3**; change it in the command above to adjust the balance.

**Implementation:** [step rewards and penalties](verl/workers/reward_manager/step_pos_reward.py) · [GRPO advantage](verl/trainer/ppo/core_algos.py) · [training recipe](swap/configs/swap_1_5b.yaml).

See the [training guide](docs/TRAINING.md) for SwAP settings and custom data/model paths.

## Evaluation

**Start with one benchmark**, for example MATH-500:

```bash
python -m swap.prepare_data eval --datasets math500
CUDA_VISIBLE_DEVICES=0 python -m swap.evaluate \
  --datasets math500 \
  --output-dir outputs/eval-math500
```

This evaluates the released SwAP-1.5B checkpoint. Use the same `--datasets` selection in both commands to evaluate `amc23`, `aime2024`, `aime2025`, or `gpqa`. Add `--model /path/to/checkpoint` to evaluate your own model.

Defaults: **16 samples/question, T=0.6, top-p=0.95, 32,768 tokens**. Accuracy and average response length are saved in `summary.json`.

<details>
<summary>Evaluate all five math and science benchmarks</summary>

```bash
python -m swap.prepare_data eval
CUDA_VISIBLE_DEVICES=0 python -m swap.evaluate \
  --output-dir outputs/eval-swap-1.5b
```

GPQA requires [dataset access](https://huggingface.co/datasets/Idavidrein/gpqa) and `hf auth login`. See the [evaluation guide](docs/EVALUATION.md) for dataset selection and custom model paths.

</details>

## Citation

```bibtex
@inproceedings{li2026stepwise,
  title     = {Stepwise Penalization for Length-Efficient Chain-of-Thought Reasoning},
  author    = {Li, Xintong and Li, Sha and Lin, Rongmei and Jin, Hongye and Li, Linwei
               and Cui, Hejie and Zhang, Sarah and Chang, Chia-Yuan and Cheng, Kewei
               and Zhang, Yuwei and Yin, Qingyu and Shang, Jingbo and Yin, Bing},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2603.00296}
}
```

---

Built on [verl](https://github.com/volcengine/verl), [vLLM](https://github.com/vllm-project/vllm), and [Math-Verify](https://github.com/huggingface/Math-Verify). Code: [Apache 2.0](LICENSE) · [Third-party notices](NOTICE).
