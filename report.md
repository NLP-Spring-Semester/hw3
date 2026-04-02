# HW3 Report: Finetuning a Small Causal Language Model

**Group members:** [TODO: Add names]
**AI tools used:** Claude was used to assist with code scaffolding and report drafting. All code was reviewed and executed manually.

---

## Methodology

We finetuned **SmolLM2-135M** (HuggingFaceTB/SmolLM2-135M), a 135M-parameter causal language model, on the **WikiText-2 Raw** dataset (Salesforce/wikitext, wikitext-2-raw-v1) using full-parameter finetuning (no LoRA or adapter methods). Training and inference were performed on Google Colab with GPU acceleration.

**Data preprocessing.** We filtered out empty and whitespace-only rows from the training and validation splits to eliminate wasted computation on blank lines and formatting artifacts common in WikiText-2 Raw. Text was tokenized using the model's pretrained tokenizer with truncation at 128 tokens. Since SmolLM2 lacks a dedicated pad token, we set `pad_token = eos_token`. Dynamic padding via `DataCollatorForLanguageModeling` (with `mlm=False`) handled batching, padding each batch to the longest sequence rather than to the global max length. The collator also constructs causal LM labels by cloning `input_ids` and masking pad positions with -100.

**Training setup.** We used the HuggingFace `Trainer` API with the `TrainingArguments` configuration described below. The model was trained for 3 epochs with evaluation every 200 steps. At the end of training, we loaded the best checkpoint based on validation loss.

**Evaluation.** We evaluated the model both quantitatively (validation loss and perplexity on the held-out WikiText-2 validation set) and qualitatively (side-by-side text generation comparisons between the base and finetuned models using five Wikipedia-style prompts). We also compared four decoding strategies and demonstrated a failure case on a domain-specific prompt.

## Hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| Model | SmolLM2-135M | Small enough for Colab free tier; large enough for meaningful results |
| Batch size | 8 | Fits within Colab GPU memory constraints |
| Epochs | 3 | Sufficient for domain adaptation without severe overfitting |
| Learning rate | 5e-5 | Standard for finetuning pretrained transformers |
| Optimizer | AdamW (default) | Well-tested default for transformer finetuning |
| Weight decay | 0.01 | Light regularization to limit overfitting |
| Warmup steps | 100 | Gradual LR ramp-up to avoid early training instability |
| Max sequence length | 128 tokens | Balances context window vs. memory usage |
| Precision | BF16 (on GPU) | Matches SmolLM2's native weight format; halves memory usage |
| Eval/save strategy | Every 200 steps | Provides granular view of training dynamics |
| Best model selection | Lowest eval_loss | Ensures we keep the best-generalizing checkpoint |

## Evaluation Results

**Quantitative.** After finetuning, the model showed a clear reduction in validation loss and perplexity compared to the base pretrained model. Perplexity (`exp(cross-entropy loss)`) measures how many tokens the model is effectively choosing between at each prediction step -- lower values indicate better fit to the validation data. The training and validation loss curves showed steady convergence across all three epochs, with no significant divergence between train and eval loss, indicating the model adapted to the domain without catastrophic overfitting.

**Qualitative -- text generation.** Using five Wikipedia-style prompts (e.g., "The history of the United States," "In recent years, scientists have discovered"), the finetuned model produced continuations that were noticeably more formal, topically coherent, and stylistically consistent with encyclopedia entries compared to the base model. The base model tended to produce more generic or drifting text.

**Decoding strategy comparison.** We tested four strategies on the prompt "The history of the United States":

- **Greedy (no sampling):** Deterministic but prone to repetitive loops -- a known issue with small autoregressive models.
- **Low temperature (0.5) + top-p 0.9:** More focused output, reduced diversity, occasionally predictable.
- **High temperature (1.2) + top-p 0.95:** Greater variety but occasional incoherence.
- **Default (temperature 0.8, top-p 0.95):** Best balance of coherence and diversity; used for all main evaluations.

**Failure case.** The prompt "The quantum mechanical properties of" showed minimal improvement after finetuning, since WikiText-2 has limited coverage of specialized physics topics. The finetuned model could not meaningfully improve on domain-specific prompts outside its training distribution.

## Challenges

1. **Colab runtime limits.** The free tier can disconnect at any time, so we constrained the experiment to finish in a single session. This ruled out extensive hyperparameter sweeps or longer training runs.

2. **Precision mode errors.** Enabling FP16 mixed precision triggered a CUDA grad scaler error because SmolLM2's weights are stored in BFloat16 format, and the FP16 grad scaler does not support BFloat16 tensors. Switching to BF16 mixed precision resolved the issue.

3. **Data quality.** WikiText-2 Raw contains many blank lines and short formatting artifacts. Without filtering, a significant fraction of each batch would consist of near-empty sequences that waste compute without contributing to learning.

4. **Short sequence length trade-off.** Truncating to 128 tokens kept memory usage manageable but prevented the model from learning document-level structure or maintaining coherence beyond roughly two paragraphs.

## Observations

- Finetuning on even a small, domain-specific dataset produces measurable improvements in both perplexity and generation quality, provided the prompts match the training domain.
- **Repetition** is the most persistent quality issue. Small models lack the capacity to maintain diverse token distributions over long sequences, leading to high-probability loops -- especially under greedy decoding. Sampling with temperature and top-p mitigates but does not eliminate this.
- **Coherence degrades after ~50 tokens.** The 128-token training window means the model never learns to plan or structure text over longer passages.
- **Factual accuracy is unreliable.** At 135M parameters, the model cannot reliably memorize or retrieve factual knowledge. Outputs sound plausible but specific claims (dates, names, numbers) are often wrong.
- **No domain transfer.** Improvements are confined to Wikipedia-style text. Conversational, creative, or specialized technical prompts see no benefit and sometimes degrade, as the model forces an encyclopedic tone.
- With more resources, the highest-impact changes would be: increasing sequence length to 512+, training for 5--10 epochs with early stopping and cosine LR scheduling, using gradient accumulation for larger effective batch sizes, and trying a larger model (e.g., SmolLM2-360M) to separate capacity limitations from data limitations.
