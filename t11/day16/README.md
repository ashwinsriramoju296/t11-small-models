# Track 11 Day 16 - small neural classifier trained from scratch on CPU

Date: 2027-01-02. Owner: Ashwin Sriramoju. Repo: t11-small-models.

## What was trained

One real CPU experiment. No GPU. A small neural classifier trained from scratch with torch CPU on PubMedQA, as one honest step up from the day 14 linear model. Architecture: word embedding (vocab 8002, dim 128) + mean pooling + one hidden layer (128, ReLU, dropout 0.3) + 3-class head. About 1.04M parameters. Class-weighted cross entropy. A confidence band routes low-confidence rows to "maybe", tuned only on the held-out calibration fold.

## Data

Source: PubMedQA ori_pqal.json (1000 records). Jin et al. 2019. MIT licence. Fetched from https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json. Splits: train 702 / cal_fold 99 / val 100 / test 99 (seed 20261223 then 20261228, stratified), same discipline as day 14.

## Readings (val, 100 rows)

- Loss curve: first epoch train loss 1.0994, last epoch train loss 0.0436 (val loss 1.1140 -> 3.1106, overfit).
- Accuracy (banded): 0.41. Accuracy (argmax): 0.47.
- Macro recall (banded): 0.3542. Macro recall (argmax): 0.3810.
- Per-class recall banded: yes 0.4286 / no 0.5714 / maybe 0.0625.
- Per-class recall argmax: yes 0.5357 / no 0.6071 / maybe 0.0000.
- Chosen tau (cal fold only): 0.55.
- Model size: 4.13 MB.
- Parameters: 1,041,155.
- Training time: 5.01 s.
- Inference latency: mean 0.072 ms/row, p95 0.085 ms/row.

Test (99 rows, banded): accuracy 0.4949, macro recall 0.4114, yes/no/maybe 0.5636/0.4706/0.2000.

## Comparison with day 14 (val, banded)

| Metric | Day 14 linear | Day 16 neural | Change |
|---|---:|---:|---:|
| Accuracy | 0.42 | 0.41 | -0.01 |
| Macro recall | 0.3631 | 0.3542 | -0.0089 |
| yes recall | 0.4643 | 0.4286 | -0.0357 |
| no recall | 0.5000 | 0.5714 | +0.0714 |
| maybe recall | 0.1250 | 0.0625 | -0.0625 |
| Latency mean | 0.22 ms | 0.072 ms | faster |
| Model size | n/a | 4.13 MB | - |

## Verdict

Negative. The neural model did not beat the day 14 linear model on the held-out val fold: accuracy 0.41 vs 0.42, macro recall 0.3542 vs 0.3631, maybe recall 0.0625 vs 0.1250. It is faster (0.072 ms vs 0.22 ms) and the argmax accuracy is higher (0.47), but the calibrated maybe band still under-performs. A negative result reported honestly is a pass.

## Serving

stdlib HTTP server (serve_day16.py) with /health and /predict, standing in for the Magnitude and Sastra serving layer that is not available here. Tested locally with real requests; responses recorded in run.log.

## Next step toward the 1.7B Unsloth run

The 1.7B fine-tune stays blocked: no GPU, no Hugging Face write token, no Unsloth install on this machine (logged once, not retried). Next useful step is a bigger CPU-friendly model or better features (pretrained embeddings) before attempting the GPU route on a machine that has one.

## Files

- train_day16.py
- eval_day16.py
- serve_day16.py
- model_day16.pt (4.13 MB, stored locally; regenerate via train_day16.py)
- train_day16.json
- eval_day16.json
- run.log
- README.md

## Run

python t11/day16/train_day16.py
python t11/day16/eval_day16.py
PORT=8000 python t11/day16/serve_day16.py
