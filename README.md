# Lumen

Lumen is a small Mixture-of-Experts language model that I train from scratch on a single
Tesla T4 GPU. The default setup is about 44M parameters, trained on 100M tokens of
[SmolLM's Cosmopedia v2 corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus).
It fits on a free Colab T4 or a Kaggle T4 (x2 is fine, only one GPU is used).

## What this project does (and doesn't)

- **Does:** pre-training from scratch, and text generation from a trained checkpoint.
- **Doesn't yet:** instruction tuning (SFT) or reinforcement learning. The model is a base
  model. It continues text, it does not chat. Those stages are on the roadmap below.

## Layout

```
config.yaml            all settings (data, model, training, paths, Kaggle)
train_moe.py           training entry point
infer.py               text generation from a checkpoint
models/                MoE transformer, attention with latent KV cache, experts, router
optimizers/muon.py     Muon optimizer (for 2D weight matrices)
training/              training loop and evaluation
data/                  streaming tokenizer and dataset
configs/               loads config.yaml into a typed config object
kaggle_full_run/       notebook and instructions for the full run on Kaggle
tests/                 unit tests (run on CPU)
```

## Setup

You need Python 3.10+ and a PyTorch build that matches your machine. On a GPU machine,
install the CUDA build of PyTorch first. Then:

```bash
git clone https://github.com/<your-user>/lumen-llm.git
cd lumen-llm
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests        # quick CPU check that the model and cache work
```

## Training on Kaggle

Kaggle gives each account a free T4 for up to 12 hours per session. The full run takes
about 1.5 to 2.5 hours. Full steps are in [`kaggle_full_run/RUN_ON_KAGGLE.md`](kaggle_full_run/RUN_ON_KAGGLE.md).
In short:

1. Install and authenticate the Kaggle CLI (`~/.kaggle/kaggle.json`, permissions 600).
2. Package the code as a Kaggle dataset. Copy the project without the big local folders,
   then create the dataset once, and push new versions after code changes:

   ```bash
   rm -rf /tmp/lumen-src && mkdir -p /tmp/lumen-src
   rsync -a --exclude data_cache --exclude __pycache__ --exclude .pytest_cache \
         --exclude out --exclude kaggle_outputs --exclude kaggle_full_run ./ /tmp/lumen-src/
   cat > /tmp/lumen-src/dataset-metadata.json <<'EOF'
   {"title": "lumen-src", "id": "<your-user>/lumen-src", "licenses": [{"name": "CC0-1.0"}]}
   EOF
   kaggle datasets create -p /tmp/lumen-src --dir-mode zip      # first time only
   kaggle datasets version -p /tmp/lumen-src -m "update" --dir-mode zip   # later
   ```

3. Set `project.kaggle_username` in `config.yaml` to your Kaggle username.
4. Push the notebook in `kaggle_full_run/` as a kernel. The notebook reads the dataset
   and runs `train_moe.py` on the GPU.
5. Download the output (`kaggle kernels output <your-user>/lumen-t4-full -p kaggle_outputs`).
   You get `out/moe_checkpoint.pt` and `out/results.json`.

Checkpoints are only saved at the end of a run. If a session hits the 12-hour limit,
the run is lost.

## Configuration

Everything lives in `config.yaml`, with comments on each setting. Scripts read it through
`configs/moe_config.py`. Command-line flags are optional overrides for the most common
values:

```bash
python train_moe.py --max-steps 400 --num-documents 2000 --max-tokens 1000000 --out-dir /tmp/smoke
```

The first run streams the dataset and tokenizes it into `data_cache/`. Later runs with the
same data settings reuse that cache.

## Generating text

```bash
python infer.py --checkpoint out/moe_checkpoint.pt --prompt "The water cycle is" --max-new-tokens 100
```

Use `--temperature 0` for greedy decoding. Context length is 2048 tokens. The model uses
rotary positions, so quality drops past the length it was trained on.

## Roadmap

- **Instruction tuning (SFT):** the next step. The plan is to fine-tune on
  [`HuggingFaceTB/smol-smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk)
  for models around this size, and [`HuggingFaceTB/smoltalk`](https://huggingface.co/datasets/HuggingFaceTB/smoltalk)
  for larger ones. Other fine-tuning datasets can come from your own Hugging Face repos.
- **Preference / RL stage:** after SFT, if the chat quality is worth it.
- **Longer runs and bigger models:** the T4 budget is the main limit. Saving checkpoints
  during a run would keep a session timeout from losing everything. Not done yet.

## License

See [LICENSE](LICENSE).
