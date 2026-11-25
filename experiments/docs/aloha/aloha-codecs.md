# ALOHA FAST+ versus binning

The [codec script](../../aloha/compare_aloha_codecs.py) compares FAST+ against per-frame and subsampled bins. After [setup](aloha-setup.md), run from the repository root:

```sh
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split validation --output-dir outputs/aloha-codec-validation
MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split test --validation-results outputs/aloha-codec-validation/validation.json --output-dir outputs/aloha-codec-test
```

The test run requires matching validation provenance. The script overwrites existing output files, so choose different output directories to preserve previous runs. The notebook reads `outputs/aloha-codec-test/test.json` by default.

See the [codec report](../../../results/aloha-codec-report.md) for the protocol, results, and limitations.

## Simulated insertion validation

Use the same environment and pinned FAST+ checkpoint as in the [setup guide](aloha-setup.md). The insertion run uses LeRobot v3 at revision [`cc571a3c661df81b566dbfde3d5c1e85fcdf7884`](https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human/tree/cc571a3c661df81b566dbfde3d5c1e85fcdf7884). Download the general metadata, episode boundary metadata, and the four action Parquet shards from the repository root. The Parquet shards also contain other tabular columns. The comparison reads only actions and boundary columns.

```sh
dataset_dir=data/aloha_sim_insertion_human
dataset_url=https://huggingface.co/datasets/lerobot/aloha_sim_insertion_human/resolve/cc571a3c661df81b566dbfde3d5c1e85fcdf7884
for file in meta/info.json meta/episodes/chunk-000/file-000.parquet \
    data/chunk-000/file-000.parquet data/chunk-000/file-001.parquet \
    data/chunk-000/file-002.parquet data/chunk-000/file-003.parquet; do
    mkdir -p "$dataset_dir/$(dirname "$file")" || break
    curl --fail --silent --show-error --location --retry 2 "$dataset_url/$file" -o "$dataset_dir/$file" || break
done
```

Both datasets use episodes 0–39 for fitting the 1st and 99th percentiles and episodes 40–44 for validation. Episodes 45–49 are the test split. Insertion validation checks boundary columns for all shards and leaves the test action column undecoded. Each chunk has 50 consecutive frames at 50 Hz and stays within one episode. Gripper indices are 6 (left) and 13 (right), zero-based.

Run the validation and smoke checks on CPU. Set `run_dir` to a fresh directory for each run. Omitting `--dataset` uses cube transfer at revision `6a43d500f101255823a9d2b9dc244eeb01a2cd31`.

```sh
export MPLCONFIGDIR=/tmp/fast-matplotlib-cache HF_HOME=/tmp/fast-hf-cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
run_dir=outputs/aloha-insertion-comparison-2026-11-24
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --dataset insertion --split validation --output-dir "$run_dir/insertion"
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split validation --output-dir "$run_dir/cube-transfer"
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split validation --max-chunks-per-episode 1 --output-dir "$run_dir/cube-smoke"
```

The full validations use 50 insertion chunks and 40 cube-transfer chunks. The smoke check uses the first chunk of each cube validation episode. Each command writes a `validation.json` with file hashes, splits, training quantiles, per-chunk measurements, clipping fractions and reference MSE, and per-gripper MAE and MSE.

Released FAST+ at scale 10 averaged 40.38 tokens per insertion chunk and 47.50 per cube chunk, with normalized MSE 0.001208 and 0.001246, respectively. The closest tested bin stride was 12 at 84 tokens per chunk on both tasks. Each task uses its own training quantiles, and the validation samples come from five episodes per task. See the full results and limits in the [experiment log](../../../docs/experiment-log/aloha.md#24-nov-2026--simulated-insertion-validation).

### Closer token-budget validation

Add `--include-coarser-bins` to evaluate strides 16 and 25 alongside the original five bin strides. These use 70 and 42 tokens per chunk, respectively, with the final frame included. Use the same environment variables and pinned data as above.

```sh
run_dir=outputs/aloha-insertion-comparison-2026-11-25
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --dataset insertion --split validation --include-coarser-bins --output-dir "$run_dir/insertion"
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split validation --include-coarser-bins --output-dir "$run_dir/cube-transfer"
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --split validation --max-chunks-per-episode 1 --output-dir "$run_dir/cube-smoke"
```

The notebook reads the two full validation JSON files from this directory. If you use a different output path, update `run` in its validation cell. Each JSON records the evaluated strides, per-episode clipping-only MSE under `clipping.reference_mse_by_episode`, and per-episode gripper MAE and MSE under `summary.<method>.episodes`. See the [follow-up results](../../../docs/experiment-log/aloha.md#25-nov-2026--closer-token-budget-validation).

### Held-out insertion evaluation

The test protocol fixes released FAST+ at scale 10, stride-25 256-bin encoding (42 tokens per chunk), and full-rate 256-bin encoding (700 tokens per chunk). Stride 25 was selected using the mean FAST+ token count on insertion validation. Use the pinned dataset and processor above, the insertion quantiles fitted on episodes 0–39, and the same clipping and nonoverlapping 50-frame chunks. Evaluate all 50 chunks from insertion episodes 45–49.

The primary error metric is normalized reconstruction MSE against the pre-clipping actions. Report mean tokens, clipping-only MSE, and left and right gripper MAE alongside it, overall and by episode. Use cube-transfer validation as context. Each task uses its own training quantiles, and the experiment measures offline action reconstruction on a small episode sample.

Run complete insertion validation with the current script first. The test command checks the dataset, checkpoint, script, package versions, training quantiles, and validation stride before decoding the held-out actions. Use the same offline environment variables as above.

```sh
run_dir=outputs/aloha-insertion-held-out
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --dataset insertion --split validation --include-coarser-bins --output-dir "$run_dir"
.venv-aloha/bin/python experiments/aloha/compare_aloha_codecs.py --dataset insertion --split test --validation-results "$run_dir/validation.json" --output-dir "$run_dir"
```

The notebook's held-out section reads `$run_dir/test.json`. The same directory holds the per-chunk rate–distortion plot, first-chunk trajectories, and the test metrics table. See the [held-out results](../../../docs/experiment-log/aloha.md#25-nov-2026--held-out-insertion-evaluation).
