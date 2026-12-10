# Running the full Lumen training on Kaggle (T4 GPU)

This folder holds a headless notebook that trains the 44M-parameter MoE model on 650M tokens
(SmolLM cosmopedia-v2 corpus), then writes the checkpoint and a results report to Kaggle's output.

Everything below runs in a terminal on your PC, from the `lumen-llm` project folder.

Kernel: `michaelowusuntim/lumen-t4-full` (private)
Source dataset: `michaelowusuntim/lumen-src` (must match the current code)

---

## 0. One-time setup

The Kaggle CLI must be installed and authenticated. Check it:

```bash
kaggle --version
ls ~/.kaggle/kaggle.json   # must exist, permissions 600
```

---

## 1. Push the code (only if you changed code since the last push)

The source dataset is what the notebook reads. Skip this step if the code has not changed.

```bash
rm -rf /tmp/lumen-src && mkdir -p /tmp/lumen-src
rsync -a --exclude data_cache --exclude __pycache__ --exclude .pytest_cache \
      --exclude out --exclude kaggle_outputs --exclude kaggle_full_run ./ /tmp/lumen-src/
cat > /tmp/lumen-src/dataset-metadata.json <<'EOF'
{"title": "lumen-src", "id": "michaelowusuntim/lumen-src", "licenses": [{"name": "CC0-1.0"}]}
EOF
kaggle datasets version -p /tmp/lumen-src -m "update source" --dir-mode zip
```

The first time, the dataset does not exist yet, so create it instead:

```bash
kaggle datasets create -p /tmp/lumen-src --dir-mode zip
```

Wait about a minute for the new dataset version to finish processing before you start the run.

---

## 2. Start the run (push the notebook)

```bash
kaggle kernels push -p kaggle_full_run
```

The output shows a URL like `https://www.kaggle.com/code/michaelowusuntim/lumen-t4-full`.
The notebook starts in the queue. Starting takes a few minutes.

---

## 3. Check whether it is still running

```bash
kaggle kernels status michaelowusuntim/lumen-t4-full
```

Status values:

- `KernelWorkerStatus.QUEUED`: waiting for a GPU.
- `KernelWorkerStatus.RUNNING`: training or data prep is in progress.
- `KernelWorkerStatus.COMPLETE`: finished. Outputs are ready to download.
- `KernelWorkerStatus.ERROR`: failed. Read the logs (step 4).

To watch the live log while it runs:

```bash
kaggle kernels logs -f michaelowusuntim/lumen-t4-full
```

Press Ctrl+C to stop watching. Watching does not stop the run.

Expected timing (from the T4 smoke test at about 21.9k tokens/s):

- Data streaming and tokenizing: depends on Kaggle's network, roughly 10–30 min.
- Training: about 70 min for 7,325 micro-batches, plus evaluation.
- Total: about 1.5–2.5 hours.

The run is done when `status` shows `COMPLETE` and the log ends with `RC 0` and the results JSON.

---

## 4. Read the log and results

```bash
kaggle kernels logs michaelowusuntim/lumen-t4-full
```

After the run finishes, the report is also in the downloaded outputs (step 5):

- `out/results.json`: final validation loss, accuracy, perplexity, tokens/s, peak GPU memory.
- `out/train_log.txt`: full training log.
- `pytest.txt`: test results from the start of the run.

---

## 5. Download the weights and results to your PC

Run this from the project folder after `COMPLETE`:

```bash
kaggle kernels output michaelowusuntim/lumen-t4-full -p kaggle_outputs
```

Files you get:

- `kaggle_outputs/out/moe_checkpoint.pt`: the trained weights and config (about 180 MB).
- `kaggle_outputs/out/results.json`
- `kaggle_outputs/out/train_log.txt`
- `kaggle_outputs/pytest.txt`

Download speed depends on your connection. The checkpoint is the largest file.
If the download is interrupted, rerun the same command.

---

## 6. Stop a session

Once a run is `COMPLETE` or `ERROR`, nothing is running and there is nothing to stop.

To stop a run that is still `RUNNING`:

1. Open `https://www.kaggle.com/code/michaelowusuntim/lumen-t4-full` in your browser.
2. Use the session controls to stop or cancel the running session.

The Kaggle CLI has no stop command. Do **not** use `kaggle kernels delete`, which deletes the notebook.

---

## 7. Run inference on the downloaded weights

Inference runs on your PC from the same project folder, using the Python environment that has torch and torchtune.
A CPU is enough for short generations.

```bash
python infer.py --checkpoint kaggle_outputs/out/moe_checkpoint.pt \
    --prompt "The water cycle is" --max-new-tokens 100 --temperature 0.8 --top-k 50
```

Options:

- `--temperature 0`: greedy decoding, the same output every time.
- `--top-k 0`: turn off top-k filtering.
- `--max-new-tokens`: must keep prompt plus new tokens within 2048.

The first run downloads the SmolLM tokenizer (`HuggingFaceTB/SmolLM-135M`) if it is not already cached.

---

## Does progress survive the 12-hour Kaggle limit?

No, not reliably. The training does not save checkpoints during the run. It saves only at the end.
If the session hits the 12-hour limit before the end, the training progress is lost.
This run should finish in about 2–2.5 hours, well under 12 hours.
If you want protection against a timeout, add periodic checkpoint saves to `training/trainer.py`.
