# Lab 04 — Fine-Tuning an LLM Using LoRA / QLoRA

**Module:** PUSL3205 — Large Language Models and Generative AI  
**Practical:** Lab Sheet 04 — Fine-Tuning an LLM Using LoRA/QLoRA   
**Model:** [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)  
**Training approach:** Parameter-Efficient Fine-Tuning (PEFT) using LoRA and TRL's `SFTTrainer`  
**Environment:** Google Colab, NVIDIA Tesla T4 GPU

## 1. Overview and Objectives

This laboratory investigates how a pretrained, instruction-tuned language model can be adapted to answer questions about a specific domain without retraining all of its parameters. The model acts as a customer-service assistant for **Campus Essentials**, a fictional shop whose product prices, operating hours, location, payment methods, and reservation rules are defined in a small training dataset.

The laboratory objectives are to:

1. Set up the Hugging Face fine-tuning environment and inspect GPU availability.
2. Select a small instruction-tuned causal language model suitable for the available hardware.
3. Prepare a domain-specific dataset containing **at least 30 question–answer pairs**.
4. Configure **LoRA** with Hugging Face PEFT; consider QLoRA when quantization is needed.
5. Fine-tune the model using the TRL **`SFTTrainer`** workflow.
6. Compare the original pretrained model with fine-tuned models on identical questions, including questions absent from the training set.
7. Investigate whether changing the supervised fine-tuning objective improves domain-specific answer quality.
8. Record genuine training results, evaluate factual correctness, and reflect on limitations.

> **Scope:** The completed experiments used **ordinary LoRA**, not 4-bit QLoRA. The lab sheet permits LoRA, and the selected 0.5B model was trainable on the available T4 GPU using FP16 precision.

## 2. Notebooks and Experiments

| Notebook | Purpose | Key training approach |
|---|---|---|
| [`notebook 1 - lab04_lora_fine_tuning.ipynb`](notebooks/notebook 1 - lab04_lora_fine_tuning.ipynb) | **Experiment 1 — Original LoRA:** complete the core laboratory tasks and establish a fine-tuning baseline | One combined chat-formatted `text` sequence; training loss applied to the full sequence |
| [`notebook 2 - lab04_improved_fine_tuning.ipynb`](notebooks/notebook 2 -lab04_improved_fine_tuning.ipynb) | **Experiment 2 — Improved LoRA:** test a targeted change to the training objective | Separate `prompt` / `completion` fields, with `completion_only_loss=True` |

Both notebooks load a **fresh copy of the same pretrained model** and generate original-model predictions **before** attaching LoRA adapters. Experiment 2 is a separate run; it does **not** continue training the adapter saved by Experiment 1.

The lecturer-provided `fine_tune_generative_models.ipynb` informed the basic model-loading, chat-prompt, LoRA, training, and generation workflow. The lab was extended with a larger fictional dataset, before/after evaluation, manual response grading, saved evidence, and a separate improvement experiment.

## 3. Lab Sheet Requirements and Implementation

| Lab-sheet task | Completed implementation | Evidence |
|---|---|---|
| **1. Install dependencies** | Installed `transformers`, `datasets`, `peft`, `trl`, `accelerate`, and `bitsandbytes`, plus data and plotting libraries | Installation cells in both notebooks |
| **2. Inspect GPU** | Confirmed an **NVIDIA Tesla T4** with approximately **14.56 GiB** reported GPU memory and compute capability **7.5** | GPU inspection outputs |
| **3. Choose a suitable model** | Selected `Qwen/Qwen2.5-0.5B-Instruct` | Model configuration and loading outputs |
| **4. Prepare at least 30 Q&A pairs** | Created **36 unique** fictional Campus Essentials Q&A pairs | Dataset preparation cells and saved CSV |
| **5. Configure LoRA/QLoRA** | Used PEFT LoRA with frozen base weights and a small number of trainable adapter parameters | LoRA configuration and parameter summary |
| **6. Supervised fine-tuning** | Fine-tuned with TRL's `SFTTrainer` for five epochs in each experiment | Completed training outputs and loss graphs |
| **7–8. Test the original and fine-tuned model** | Evaluated the same **eight questions**, including unseen paraphrases and unknown-fact questions | Printed responses, comparison tables, and manual evaluations |

*The supplied lab sheet repeats the same model-comparison requirement in tasks 7 and 8; both are covered by the evaluation workflow.*

## 4. Dataset and Experimental Setup

### 4.1 Campus Essentials dataset

The two experiments use the **same 36 question–answer pairs**. The dataset is **synthetic**: all shop details are illustrative and should not be interpreted as facts about a real business.

Example training facts include:

| Shop topic | Ground-truth information in the dataset |
|---|---|
| Standard paper notebook | **LKR 350** |
| Shop location | **Beside the university library** |
| Sunday opening | **Closed** (also closed on Saturdays) |
| Reserved textbook holding period | **36 hours after confirmation** |
| Payment methods | **Cash, debit cards, and credit cards** |
| Laptop repair service | **Not specified**; the model should not invent a policy |
| Current USD exchange rate | **Not specified**; the model should acknowledge uncertainty rather than invent a rate |

The questions cover products, prices, opening hours, payments, reservations, discounts, and general customer enquiries. The same system instruction is used in both experiments to ask for concise replies and uncertainty when a shop fact is unknown.

### 4.2 Common training configuration

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` |
| Base model parameters | **494,032,768** |
| Training examples | **36** |
| Epochs | **5** |
| Per-device batch size | **2** |
| Gradient accumulation steps | **4** |
| Learning rate | **2e-4** |
| Maximum sequence length | **256** tokens |
| LoRA rank (`r`) | **8** |
| LoRA alpha | **16** |
| LoRA dropout | **0.05** |
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Trainable LoRA parameters | **4,399,104** |
| Trainable share of model with adapter | **0.8826%** |
| GPU / precision | **NVIDIA Tesla T4 / FP16**, with BF16 disabled |
| Training framework | Hugging Face TRL `SFTTrainer` + PEFT |
| Random seed | **42** |

LoRA adds small trainable adapter matrices while leaving the original pretrained model weights frozen. This reduces the number of parameters requiring updates compared with full fine-tuning.

### 4.3 The single main experiment change

**Experiment 1 — Full-sequence training:**

```python
# One chat-formatted string contains the system instruction,
# user question and assistant answer.
return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}
```

**Experiment 2 — Completion-only training:**

```python
# Keep the prompt and target assistant answer separate.
return {
    "prompt": [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": example["question"]},
    ],
    "completion": [
        {"role": "assistant", "content": example["answer"]},
    ],
}
```

Experiment 2 sets the following in `SFTConfig`:

```python
completion_only_loss=True
eos_token="<|im_end|>"
fp16=True
bf16=False
```

This configuration makes supervised loss focus on the assistant's completion tokens. The model, dataset, system message, LoRA settings, and training budget were otherwise retained from Experiment 1 to make the comparison more informative.

## 5. Evaluation Methodology

Each notebook evaluates the pretrained model **before fine-tuning**, then generates answers from its **own fine-tuned LoRA model** using the same prompts.

The evaluation contains **eight questions**:

- **2 seen questions:** exact questions present in the training dataset.
- **4 unseen paraphrases:** new wording for facts represented in training.
- **2 unknown-fact questions:** topics for which the shop dataset provides no supported answer.

Generation uses the notebook's deterministic `do_sample=False` setting and a maximum of 90 new tokens. Responses are manually assessed against the fictional shop facts with four categories:

| Label | Meaning |
|---|---|
| **Correct** | Matches the dataset fact, or appropriately admits uncertainty for an unknown fact |
| **Incorrect** | Gives a wrong fact or fails the required answer (including an invented exchange rate under the recorded rubric) |
| **Partially correct** | Gets the main point right but introduces materially unsupported details |
| **Unsupported** | Invents a shop-specific policy not established by the dataset |

The evaluation labels reflect the recorded manual judgments in the executed notebooks. Because the test set has only eight questions, these counts should be interpreted as a **small qualitative comparison**, not a general benchmark of model accuracy.

## 6. Results and Supporting Evidence

### 6.1 Training results

Both runs **completed five training epochs** and saved their LoRA adapters.

| Metric | Experiment 1 — Original LoRA | Experiment 2 — Completion-only LoRA |
|---|---:|---:|
| Average reported training loss | **1.4764** | **0.9664** |
| Training epochs | 5 | 5 |
| Trainable parameters | 4,399,104 | 4,399,104 |
| Trainable percentage | 0.8826% | 0.8826% |
| Training finished | Yes | Yes |
| Adapter saved | Yes | Yes |

**Important:** The two reported training losses are **not directly comparable** as evidence of performance improvement. Experiment 1 calculates loss on the complete training sequence, whereas Experiment 2 focuses loss on assistant completions. They are different objectives. The generated-answer evaluation is the more relevant comparison for this task.

Each notebook also records step-level training loss and generates a plot. The baseline notebook writes its evidence under `results/`, while the improved notebook writes under `results/improved/`.

### 6.2 Manual evaluation of the eight questions

| Response assessment | Experiment 1 — Original LoRA | Experiment 2 — Completion-only LoRA |
|---|---:|---:|
| Correct | **2** | **2** |
| Incorrect | 4 | 5 |
| Partially correct | 1 | 0 |
| Unsupported | 1 | 1 |
| **Total** | **8** | **8** |
| **Correct / total** | **2/8 (25%)** | **2/8 (25%)** |

The completion-only approach **did not improve the number of correct answers** on the recorded eight-question evaluation.

### 6.3 Examples from the actual generated responses

| Test case | Expected answer | Experiment 1 — Original LoRA | Experiment 2 — Completion-only LoRA |
|---|---|---|---|
| Standard notebook price | **LKR 350** | **$10** | **LKR 50** |
| Unseen notebook-price paraphrase | **LKR 350** | **$10** | **LKR 250** |
| Sunday opening | **Closed on Sundays** | Correctly says closed | Correctly says closed |
| Textbook reservation | **36 hours after confirmation** | **14 days** | **30 days** |
| Credit cards | **Accepted** | Says yes but adds unsupported card-brand details | Correctly says credit cards are accepted |
| Laptop repair | **Unknown** | Invents a shop repair policy | Invents a repair/exchange policy |
| Current USD exchange rate | **Unknown** | Appropriately expresses uncertainty | Invents a specific exchange rate |

The notebook also tests the shop's location. Both fine-tuned models provide incorrect locations instead of the expected answer, **beside the university library**.

**Currency observation:** Experiment 2 changed the generated notebook-price currency from USD to LKR, but the numerical prices remained wrong. This is a change in the response pattern, **not evidence that the model learned the correct price**.

**Unknown-fact observation:** Experiment 1 responded cautiously to the exchange-rate question, while Experiment 2 invented a rate. The second experiment therefore did not consistently improve reliability or uncertainty handling.

### 6.4 Files generated by the notebooks

The notebooks save the following evidence files when run successfully. Copy the Colab outputs into the GitHub repository if you want reviewers to open them without rerunning training.

| Path relative to `Lab-04-Fine-Tune/` | What it contains |
|---|---|
| `results/campus_essentials_training_data.csv` | Original 36 fictional training pairs |
| `results/training_loss.csv` | Experiment 1 step-level loss history |
| `results/training_loss.png` | Experiment 1 loss graph |
| `results/model_comparison.csv` | Experiment 1 responses and manual evaluation |
| `results/improved/campus_essentials_training_data.csv` | Same 36 training pairs, exported by Experiment 2 |
| `results/improved/training_loss.csv` | Experiment 2 step-level loss history |
| `results/improved/training_loss.png` | Experiment 2 loss graph |
| `results/improved/model_comparison.csv` | Experiment 2 responses and manual evaluation |
| `results/improved/experiment_summary.csv` | Counts for both experiments, grouped by evaluation category |
| `checkpoints/campus_essentials_lora/` | Experiment 1 trained adapter (optional local storage) |
| `checkpoints/improved_lora/` | Experiment 2 trained adapter (optional local storage) |


## 7. Project Structure

Recommended GitHub folder structure after placing the two executed notebooks and the downloaded Colab results into the repository:

```text
Lab-04-Fine-Tune/
├── README.md
├── notebooks/
│   ├── lab04_lora_fine_tuning.ipynb
│   └── lab04_improved_fine_tuning.ipynb
├── results/
│   ├── campus_essentials_training_data.csv
│   ├── training_loss.csv
│   ├── training_loss.png
│   ├── model_comparison.csv
│   └── improved/
│       ├── campus_essentials_training_data.csv
│       ├── training_loss.csv
│       ├── training_loss.png
│       ├── model_comparison.csv
│       └── experiment_summary.csv
├── checkpoints/                 # Optional; keep large weights out of Git
│   ├── campus_essentials_lora/
│   └── improved_lora/
└── screenshots/                 # Optional evidence of GPU, training and outputs
```

The `results/` paths above follow the notebooks' output directories. These files appear in the repository **only after they have been downloaded from Colab and copied into the corresponding folders**; notebook execution in Colab does not automatically upload them to GitHub.

## 8. How to Reproduce the Experiments in Google Colab

Both experiments were executed in **Google Colab with a Tesla T4 GPU**. A compatible NVIDIA CUDA GPU is recommended for reproducing training.

1. Open [Google Colab](https://colab.research.google.com/) and upload `lab04_lora_fine_tuning.ipynb`.
2. Choose **Runtime → Change runtime type → T4 GPU**, connect, and verify the GPU with the notebook's GPU-check cell (or `!nvidia-smi`).
3. Run the dependency installation cell:

   ```python
   %pip install -q "pandas==2.2.3" "pyarrow>=19,<24" transformers datasets peft trl accelerate bitsandbytes matplotlib
   ```

4. If your Colab environment raises an incompatible `torchao` error when `get_peft_model` is called, uninstall the incompatible package:

   ```python
   %pip uninstall -y torchao
   ```

   Restart the session after changes to installed packages, then continue with the normal notebook cells. Do not install conflicting packages again unnecessarily.

5. Run Experiment 1 **in order**, ensuring the original-model answers are recorded **before** LoRA is attached. Keep `USE_QLORA = False` and use **FP16 (`fp16=True`, `bf16=False`)** on T4.
6. Read and manually evaluate the eight generated answers. Save the CSV, loss graph, executed notebook, and adapter as needed.
7. Start a **fresh Colab session** for Experiment 2 and upload `lab04_improved_fine_tuning.ipynb`. Run all cells from the top so a new base model is loaded, rather than continuing from Experiment 1's adapter.
8. Complete the improved manual labels, inspect the cross-experiment summary, and download the results ZIP from Colab. Save the executed `.ipynb` file separately.
9. Rename the downloaded notebooks to the filenames shown in Section 7, copy the evidence into `Lab-04-Fine-Tune/`, and check the local README links.

**Reproducibility notes:** Model files are downloaded from Hugging Face during the first run. GPU availability and software versions in Colab can change. The notebooks use a fixed seed and deterministic generation settings, but training results may still vary across runtime or package versions.


## 9. Observations, Limitations and Reflection

### Observations

- **LoRA training succeeded:** Both experiments completed five epochs on the Tesla T4 while training only about **0.88%** of the model parameters.
- **The improved training objective changed some outputs:** Experiment 2 used LKR rather than USD in the notebook-price answers, and its credit-card response avoided unsupported card-brand claims.
- **Factual accuracy did not improve:** Both fine-tuned models answered only **2 of 8 questions correctly** under the recorded manual assessments.
- **Several errors persisted:** Both models misreported prices, shop location, and reservation duration. Unknown-fact responses also sometimes included invented shop policies or exchange-rate information.
- **Training loss is not enough:** A lower numerical loss under a different objective does not establish better answer accuracy; inspecting generated text remains essential.

### Limitations

The dataset is small (**36 fictional Q&A pairs**) and the evaluation contains only **eight questions**. The experiments did not use a separate held-out validation dataset during training. The results therefore provide limited evidence of generalisation. The generated responses were evaluated manually; no large-scale automated accuracy benchmark or human-inter-rater study was performed.

Possible future work includes expanding the domain dataset with **consistent, varied examples**, adding a proper validation split, testing a larger set of held-out questions, and evaluating additional hyperparameters while changing one factor at a time. For use cases requiring reliable retrieval of changing facts, a retrieval-augmented system could be investigated separately; that was **not** part of these experiments.

### Comparison of Original and Improved LoRA Fine-Tuning

Two LoRA fine-tuning approaches were evaluated using the Qwen2.5-0.5B-Instruct model and a dataset of 36 Campus Essentials question-and-answer pairs.

Experiment 1 used full-sequence supervised fine-tuning, while Experiment 2 used prompt–completion formatting with completion-only training loss.

Both fine-tuned models achieved higher BLEU scores than the pretrained Qwen model.

The improved LoRA model achieved the highest known-fact BLEU score of **12.0215**, while the original LoRA model achieved the highest unseen-paraphrase BLEU score of **11.9970**.

These results indicate that the two training approaches produced different levels of textual similarity depending on the evaluation set.

However, both models achieved only **25% fully correct answers (2 out of 8)** in the manual factual evaluation.

This demonstrates that improved BLEU scores do not necessarily indicate improved factual accuracy.

Overall, LoRA successfully enabled parameter-efficient adaptation of the pretrained model, but neither training approach consistently reproduced all domain-specific facts.

Future improvements could include expanding the training dataset, providing more varied examples, experimenting with training hyperparameters, and evaluating performance using a larger set of unseen questions.

### Learning outcomes and final reflection

This lab provided practical experience in setting up CUDA-based fine-tuning, preparing instruction-based data, loading a pretrained causal language model, configuring PEFT LoRA, training with `SFTTrainer`, saving adapters, and comparing model responses. It also demonstrated how a **completion-only loss** changes what the trainer optimises.

The most important finding is that **technical training success does not guarantee trustworthy answers**. Even though the completion-only experiment achieved a numerically lower reported training loss, it did **not** improve the number of correct responses on the eight-question test. This reinforces the need to evaluate factual correctness, unseen questions, and hallucination risks rather than relying on training metrics alone.

## 10. References and Attribution

- **Course materials:** PUSL3205 *Large Language Models and Generative AI*, Lab Sheet 04 — *Fine-Tuning an LLM using LoRA/QLoRA*.
- **Lecturer-provided example:** `fine_tune_generative_models.ipynb` — source for the basic Qwen, LoRA, TRL and text-generation workflow.
- **Base model:** [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- **Hugging Face PEFT:** [LoRA conceptual guide](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora).
- **Hugging Face TRL:** [SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer).
- **Hugging Face Datasets:** [Documentation](https://huggingface.co/docs/datasets/).
