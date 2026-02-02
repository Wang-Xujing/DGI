# DGI: Differentiable Geometric Indexing for End-to-End Generative Retrieval

> **Notice**: This repository is provided for anonymous peer review. To maintain anonymity, author names and institutional affiliations have been removed.

DGI is a novel framework designed to resolve the two intrinsic conflicts in Generative Retrieval (GR): the **Optimization Conflict** (gradient blockage due to discrete indexing) and the **Geometric Conflict** (Hubness problems caused by unnormalized inner-product objectives).



## 🌟 Core Contributions

* **End-to-End Structural Unification**: DGI replaces non-differentiable argmax operations with Gumbel-Softmax relaxation (Soft Teacher Forcing), establishing a fully differentiable pathway from the retrieval objective to the item encoder.
* **Symmetric Weight Sharing**: The framework enforces strict alignment between the indexing space and retrieval space by sharing parameters between the quantizer codebooks and the decoder classifier.
* [cite_start]**Isotropic Geometric Optimization**: By replacing dot-product logits with Scaled Cosine similarity on a unit hypersphere, DGI decouples popularity bias from semantic relevance, significantly improving long-tail item recall.

## 📂 Repository Structure

```text
DGI/
├── scripts/                
│   ├── data_prepare.py     
│   ├── train.py    
│   └── test.py     
├── src/dgi_gr/     
│   ├── models/     
│   ├── data/       
│   └── utils/      
├── requirements.txt
└── README.md

## 🚀 Getting Started

### 1. Requirements
Install the dependencies using the provided requirements file: 
```bash
pip install -r requirements.txt

```

### 2. Data Preparation

To simulate realistic streaming retrieval, DGI adopts a **Global Time-based Split** (80% Train, 20% Test).
Place the raw AOL dataset files (`data.csv`, `query.csv`, `doc.csv`) in `data_raw/` and run: 

```bash
python scripts/data_prepare.py --raw_data_dir ./data_raw --output_dir ./data --train_ratio 0.8

```

### 3. Training

DGI utilizes a differential learning rate strategy ( for the backbone and  for the quantizer). Launch distributed training via `torchrun`: 

```bash
torchrun --nproc_per_node=8 scripts/train.py \
    --data_path ./data/AOL-train-clean.jsonl \
    --lr 5e-5 \
    --epochs 15 \
    --batch_size 16

```

### 4. Evaluation

The evaluation process includes **Phase 1 (Full Corpus Indexing)** and **Phase 2 (Retrieval with Lexicographical Re-ranking)** to resolve hash collisions.

```bash
python scripts/test.py \
    --checkpoint ./checkpoints/dgi_model.pth \
    --data_path ./data/AOL-test-clean.jsonl \
    --train_data_path ./data/AOL-train-clean.jsonl \
    --beam_size 20

```

---

## 📊 Performance Summary

Extensive experiments on **AOL4PS** and **AE-PV** demonstrate that DGI consistently outperforms competitive sparse, dense, and generative baselines.

* 
**Robustness**: DGI exhibits superior performance in long-tail scenarios (Zero-shot/Cold-start buckets) by breaking the popularity feedback loop.


* 
**Stability**: Soft Gradient Flow (via Gumbel-Softmax) ensures smooth gradient magnitude variance compared to the unstable Straight-Through Estimator (STE) baselines.
