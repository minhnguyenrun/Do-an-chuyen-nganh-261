# Presentation Speaker Script (15 Minutes — 3 Presenters, English)

> **Project:** Building a Pipeline for Document Layout Analysis  
> **Supervisor:** Dr. Tran Tuan Anh  
> **Team:** Nguyen Thien Minh (2312097) · Nguyen Dang The Hoang · Nguyen Van Xuan  
> **Total Duration:** 15 minutes (16 slides) — **Hoang (4:45)** → **Minh (5:55)** → **Xuan (4:20)**

---

## PART 1: NGUYEN DANG THE HOANG (Slides 1–6 | 0:00 – 4:45)

### Slide 1 — Title Slide (0:00 – 0:30 | 30s)
> "Good morning, esteemed members of the defense committee. My name is **Nguyen Dang The Hoang**, representing our team alongside **Nguyen Thien Minh** and **Nguyen Van Xuan**, supervised by **Dr. Tran Tuan Anh**. Today we present our Specialized Project: **Building a Pipeline for Document Layout Analysis**. Our 15-minute talk has three parts: I will cover the problem statement, dataset analysis, and baseline benchmarks; Minh will present our modular architectural upgrades and 20-model evaluation results; and Xuan will present the end-to-end pipeline, post-processing, and our 16-week Graduation Thesis plan."

### Slide 2 — Context, Problems & Research Questions (0:30 – 1:30 | 60s)
> "In Intelligent Document Processing systems, Document Layout Analysis sits right before OCR to identify where each semantic region—such as text columns, titles, tables, or formulas—is located. Any layout error propagates directly into OCR and downstream RAG pipelines.
>
> We identified **five practical challenges**: fragmented label taxonomies across datasets and models (causing up to a 20-point gap between Loose and Strict F1 on PP-DocLayoutV2), unmeasured image quality where blind preprocessing can harm clean pages, a **four-order-of-magnitude latency gap** across model families on an 8 GB GPU, hidden configuration bugs that shift F1 by 10 to 40 points, and raw detector outputs containing duplicates and split/merge errors.
>
> These motivate **three Research Questions**: RQ1 on the accuracy–speed–VRAM trade-off across three model families on an 8 GB GPU; RQ2 on whether remaining errors come from localization or classification; and RQ3 on the true isolated value of cross-page Book-Context."

### Slide 3 — Project Objectives & DocLayNet EDA (1:30 – 2:30 | 60s)
> "Our Specialized Project addresses **five objectives (MT1–MT5)**, from label standardization and quantitative EDA to building a unified evaluation engine, improving the detection module, and designing a 5-stage pipeline.
>
> We selected **DocLayNet** (80,863 human-annotated pages, 11 classes, 6 domains) as our primary benchmark. Our EDA over all 4,999 test pages revealed two key facts: first, severe class imbalance—*Text* appears **171 times** more often than *Title*, and headers/footers are ultra-thin strips; second, **96.9% of pages have skew below 0.2 degrees** with low noise, while the only major anomaly is 90-degree rotated scans. Therefore, preprocessing (M1) is designed to be **conditional**, activating only when quality thresholds are exceeded."

### Slide 4 — Unified Evaluation & Error Analysis (2:30 – 3:20 | 50s)
> "Before running any model, we built a **unified evaluation engine** that enforces strict train/valid/test split isolation and computes COCO mAP, AP50, AP75, AP95, and Strict/Loose F1. Crucially, we designed a **two-stage IoA-based error analyzer** ($\alpha = 0.8$) that explicitly separates document-specific **Split** and **Merge** errors—as illustrated on the right, where multiple paragraphs are erroneously merged into one box. We verified the engine by feeding Ground Truth as predictions, obtaining exact 1.000 F1, 1.000 mAP, and 0% spurious errors."

### Slide 5 — 3-Family Baseline Trade-off on an 8 GB GPU (3:20 – 4:10 | 50s)
> "Benchmarking all three families on an 8 GB GPU yields a clear trade-off:
> - **End-to-end VLMs** (dots.ocr, Chandra) match Docling in layout F1 (~86%) but take 11 to 109 seconds per page—31 hours to 12.6 days for 10,000 pages—making them impractical for batch layout detection.
> - **Fine-tuned vision-only detectors** (Methods 8, 9, 11) run at 24 to 51 pages per second, forming the high-speed Pareto frontier.
> - **Multimodal DINO+M2Doc** leads accuracy at **83.35% mAP and 89.8% Strict F1**. Yet a crucial observation emerged: its classification accuracy (**Cls-Acc**) is already **96.6%**, whereas **AP95 is only 33.63%** and **Merge GT is 4.05%**. This proves the real bottleneck is **fine-grained boundary localization and split/merge**, not classification."

### Slide 6 — Engineering Lessons & Handoff (4:10 – 4:45 | 35s)
> "Along the way, we uncovered and fixed critical configuration bugs—missing EOS tokens in dots.ocr/Chandra, a mismatched Heron preprocessor, and a denoising-mask bug in Transformers 4.49's RT-DETRv2 that added $+1$ instead of $-\infty$ during training.
>
> Guided by our localization bottleneck finding, we adopted `DINO+M2Doc` as the standard high-accuracy foundation and designed a family of Zero-Init extensions (Methods 15 to 31). I will now hand over to **Nguyen Thien Minh** to present the architectures and breakthrough results."

---

## PART 2: NGUYEN THIEN MINH (Slides 7–12 | 4:45 – 10:40)

### Slide 7 — Modular Zero-Init Architecture Overview (4:45 – 5:40 | 55s)
> "Thank you, Hoang. To upgrade `DINO+M2Doc` on an **8 GB GPU** without destabilizing weights already converged on 69,000 pages, we enforced a strict **Zero-Init Neutrality** principle: every newly added gate or output projection is initialized to exact zero, guaranteeing 100% identical predictions at step 0. This allows safe fine-tuning for just 1 epoch on 1,400 stratified pages with bf16 AMP (~24 minutes per model on an RTX 4060).
>
> This diagram summarizes our two extension waves: the **Single-Page DINO Suite (Methods 15–19)** on top, and the **2024–2026 Next-Generation Suite (Methods 20–25)** plus our standalone vision-only branch (Method 23) below."

### Slide 8 — Single-Page DINO Suite: Methods 15–19 (5:40 – 6:50 | 70s)
> "Briefly highlighting the mathematical formulation of our first five extensions:
> - **Method 15 (`Relation-DINO`)** injects an 8D pairwise geometric relation bias into Decoder Self-Attention via zero-initialized gates $\gamma_l$, lifting mAP to **84.94%** (+1.59) and AP95 to **44.47%**.
> - **Method 16 (`Align-DINO`)** combines IoU-Aware Varifocal Loss with Hybrid One-to-Many matching and Merge/Split Trap Suppression, cutting Merge GT down to **3.21%** and Missed rate to **0.45%**, though it requires NMS at inference.
> - **Method 17 (`TypoOCR-DINO`)** fuses an 8-channel Typography Sidecar into all four Neck scales, injects 64 OCR line proposals into tail queries, and applies **Cell-Snapping**—tightening each predicted box to the convex hull of enclosed PDF text cells ($\mathrm{IoA} \ge 0.55$). This achieves a massive jump to **91.41% mAP** and **84.19% AP95**.
> - **Method 18 (`HiRes5S-DINO`)** uses Weight Surgery to route high-resolution $P_2$ features (stride 4) into Decoder Cross-Attention within 8 GB VRAM, achieving the **highest Strict F1 overall (89.97%)** and **highest pure-network AP95 (45.04%)**.
> - **Method 19 (`StructRel-DINO`)** adds a training-only 4-class structural relation head (*Caption-Of, Section-Parent, Reading-Next*) with **0 ms inference overhead**."

### Slide 9 — Next-Generation 2024–2026 Suite: Methods 20–25 (6:50 – 7:55 | 65s)
> "Building on 2024–2026 breakthroughs, we implemented six additional methods:
> - **Method 20 (`DFINE-DINO`, ICLR 2025)** replaces scalar regression with a 17-bin non-uniform discrete edge distribution plus **GO-LSD** self-distillation (0 ms overhead). It achieves the **highest pure-network mAP (85.13%)** and **highest Macro F1 overall (88.34%)** without any heuristic cell-snapping.
> - **Method 21 (`DEIM-Align-DINO`, CVPR 2025)** pairs Matchability-Aware Loss with Dense-O2O matching, solving Method 16's NMS limitation—achieving the **highest AP50 overall (93.87%)** and reducing Merge GT to **3.53%** with **zero NMS**.
> - **Method 22 (`Synergy-DINO`)** combines our strongest complementary components ($P_2$-Dec + Typo + StructRel + Cell-Snap), matching **91.41% mAP** with the **highest Cls-Acc overall (96.63%)**.
> - Finally, **Method 23** explores a standalone vision-only 50–120 FPS detector (dropping mBERT) for scanned documents; **Method 24 (`CellGraph-DINO`)** uses an Edge-GAT over `pdf_cells` to learn boundary grouping (reaching **50.25% AP95**); and **Method 25 (`Axial-RoDLA`)** adds Axial Strip Attention and RoDLA scan robustness (**84.84% mAP**)."

### Slide 10 — Overall Max-Setting 20-Model Benchmark (7:55 – 8:55 | 60s)
> "To eliminate any metric inconsistency from earlier stages, we evaluated all **20 models** through a single Max-Setting engine on the complete **4,999-page DocLayNet TEST split**.
>
> The chart tells a remarkably consistent story: **every single one of our nine Zero-Init `DINO+M2Doc` extensions (green and purple) beats the 83.35% pretrained baseline** (dashed line). Even more strikingly, on the right-hand AP95 chart, ultra-tight boundary accuracy rises from **33.63%** to **44–45%** purely inside the network and surges to **84.19%** with `cell-snap`."

### Slide 11 — AP95 Leap & Merge GT Trade-off (8:55 – 9:45 | 50s)
> "The left panel directly confirms **RQ2**: AP95 climbs step-by-step from 33.6% (baseline) to 45.0% (pure-network M18/M20), 50.3% (learned GAT M24), and **84.2%** (+50.6 points with Cell-Snap), proving that sub-pixel boundary offset—not classification—was the dominant remaining error.
>
> The right panel shows the Merge GT versus mAP trade-off: Methods 16 and 21 push strongly to the right (fewer merged blocks), while Methods 20, 18, and 22 anchor the mAP Pareto frontier."

### Slide 12 — Advancing RQ3: Book-Context LOO Suite (9:45 – 10:40 | 55s)
> "To answer **RQ3** rigorously on our strongest backbone, we built a shared **Zero-Leakage Leave-One-Out `BookContextStore`**—strictly excluding the current page $i$ from its document $\mathcal{B}(i)$—and implemented six new Book-Context architectures (**Methods 26 to 31**), spanning 22-channel prior heatmaps (M26), compact 11-class style prototypes (M27, 11 KB/book), visual LOO features (M28), anchor-page query injection (M29), **Method 30** (book-normalized typography + even/odd page parity + cell-snap requiring zero prior labels), and flagship **Method 31** (D-FINE + neighbor window $t\pm 1,2$ attention + cross-page consistency loss).
>
> All six models passed 100% of unit and integration tests with exact 0.0 step-0 neutrality and are currently running full 4,999-page evaluation. I now hand over to **Nguyen Van Xuan** for the end-to-end pipeline and Graduation Thesis plan."

---

## PART 3: NGUYEN VAN XUAN (Slides 13–16 | 10:40 – 15:00)

### Slide 13 — Five-Module Pipeline & Multi-Mode Strategy (10:40 – 11:40 | 60s)
> "Thank you, Minh. Synthesizing all empirical evidence, rather than relying on a slow monolithic VLM or a closed-box toolkit, we propose a **five-module pipeline (M0–M4)** communicating via a standardized 11-class JSON schema: M0 Ingestion, M1 Conditional Preprocessing, M2 Hot-Swappable Detection, M3 Spatial Post-Processing, and M4 Export for OCR and table parsers.
>
> Crucially, M2 operates in **three deployment modes**:
> 1. **Fast Mode for scanned documents** (24–120 pages/sec, zero OCR required): Methods 9, 11, or full-trained Method 23.
> 2. **Pure-Network Accurate Mode**: **Method 20 (85.13% mAP)** or **Method 18 (89.97% Strict F1)** without heuristic snapping.
> 3. **Max-Precision Mode for digital PDFs**: **Method 17 or 22 with `cell-snap`**, delivering **91.41% mAP and 84.19% AP95**."

### Slide 14 — Spatial Post-Processing & Reading Order (11:40 – 12:35 | 55s)
> "For M3 Spatial Post-Processing, we build directly on our unit-tested prototype in **Method 2 (Cascaded v3)**, structured into **five verifiable stages**: per-class validation thresholds, NMS combined with IoA ($\ge 90\%$) to remove nested duplicates, minimal semantic conflict rules (such as removing text boxes enclosed inside tables), geometric boundary tightening (ink-hull for scans or `cell-snap` for PDFs), and **DAG-based reading order** using a directed column/vertical constraint graph with deterministic cycle breaking and XY-cut fallback. In the thesis phase, M3 will be extracted into a shared module with step-by-step ablation and Kendall~$\tau$ reading-order benchmarks."

### Slide 15 — 16-Week Graduation Thesis Plan (12:35 – 13:50 | 75s)
> "To deliver the production-ready end-to-end pipeline in our Graduation Thesis, we structured a **16-week plan across 9 work packages (WP1–WP9)** with **5 supervisor checkpoints (M1–M5)**:
> - **Weeks 1–2 (M1):** Hoang and Minh integrate the completed Methods 26–31 results and unified latency benchmarks across all 26 models.
> - **Weeks 2–5 (M2):** full 69,375-page training of Method 23 to lock our fast vision-only mode ($\ge 20$ pages/sec, F1 $\ge 0.871$).
> - **Weeks 3–10 (M3):** Hoang delivers conditional M1 preprocessing and RoDLA robustness benchmarks; I extract the shared M3 module, reduce Method 24's Split rate, and benchmark reading order via Kendall~$\tau$; Minh and Hoang complete 3-seed statistical testing for RQ3.
> - **Weeks 8–14 (M4):** cross-dataset generalization on PubLayNet, UIT-DODV, and 100–200 annotated Vietnamese document pages, followed by full CLI integration with Table Transformer and an interactive 8 GB GPU demo.
> - **Weeks 13–16 (M5):** final thesis report, defense slides, and tagged code release."

### Slide 16 — Summary & Thank You (13:50 – 15:00 | 70s)
> "In summary, during the Specialized Project phase we achieved all five objectives with four core contributions: (1) a two-level unified label taxonomy and 4,999-page image quality EDA justifying conditional preprocessing; (2) a unified 20-model Max-Setting benchmark with document-specific IoA split/merge diagnostics; (3) 11 Zero-Init architectural extensions on an 8 GB GPU that all surpass the pretrained baseline—reaching **91.41% mAP and 84.19% AP95** with `cell-snap` and **85.13% mAP** purely inside the network; and (4) a modular 5-stage pipeline, 6 ready-to-evaluate LOO Book-Context models, and a concrete 16-week Graduation Thesis roadmap.
>
> Thank you very much for your attention. We are happy to answer any questions from the committee."

---

## COMMITTEE Q&A CHEAT SHEET (ENGLISH)

1. **Q:** *Why does `cell-snap` boost AP95 by +50.6 points (33.6% → 84.2%)? Is there any Ground-Truth leakage?*  
   **A (Minh):** Zero leakage. `cell-snap` uses only **unlabeled PDF text-cell coordinates (`pdf_cells`)** already embedded in digital PDFs or OCR outputs. It never alters predicted classes or adds boxes—it simply snaps the four edges of a predicted box to the tight hull of enclosed text cells. This directly validates RQ2: the model already classifies and locates regions accurately (96.6% Cls-Acc), with remaining error concentrated in sub-pixel boundary margins. We also report pure-network numbers without `cell-snap` (M20: 85.13% mAP, M18: 45.04% AP95) side-by-side for full transparency.

2. **Q:** *How does the pipeline handle scanned or camera-captured documents without `pdf_cells`?*  
   **A (Xuan):** That is exactly why M2 is multi-mode. Without `pdf_cells`, the pipeline automatically routes to our **vision-only detectors** (Methods 9/11 or Method 23 `DEIM-DFINE-DocLayout`, which drops mBERT completely and runs at 50–120 FPS), while M3 switches from `cell-snap` to ink-hull tightening.

3. **Q:** *Is fine-tuning for 1 epoch on 1,400 pages sufficient?*  
   **A (Hoang / Minh):** The base checkpoint `dino_m2doc_r50.pth` is already converged after 12 epochs on all 69,375 DocLayNet pages. With frozen ResNet-50 and **Zero-Init Neutral** gates, 1,400 stratified pages (covering all 6 domains) act as targeted residual adaptation without catastrophic forgetting—proven by 9 out of 9 fine-tuned variants outperforming the baseline on all 4,999 unseen TEST pages.

4. **Q:** *How do Methods 26–31 guarantee zero leakage across pages of the same book?*  
   **A (Minh):** Every Book-Context tensor is computed strictly under **Leave-One-Out (LOO)**: for page $i$ in document $\mathcal{B}(i)$, priors, prototypes, anchor boxes, and neighbor windows aggregate only over $\mathcal{B}(i)\setminus\{i\}$, using either base-model predictions or unlabeled `pdf_cells`—never Ground Truth from any validation or test page.
