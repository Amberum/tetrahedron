[**English**](RESULTS.md) | [Русский](RESULTS.ru.md)

# Report: Behavioral Probing of Semantic Space

## Analysis of the tetrahedral structure of polarities

**Date:** 2026-08-13

**Models:**

- `paraphrase-multilingual-MiniLM-L12-v2` (Sentence Transformers, 384D)
- Qwen2.5-0.5B (attempted layer-wise analysis)

> Russian-language prompts are intentionally retained as experimental material. The measured results below come from those original inputs.

## 1. Methodology

### 1.1 Experiment concept

The objective was to investigate semantic-space structure through responses to four polarities: TRUTH (РСЃС‚РёРЅР°), FALSE (Р›РѕР¶СЊ), GOOD (Р”РѕР±СЂРѕ), and EVIL (Р—Р»Рѕ). The hypothesis was that the four poles could form a tetrahedronвЂ”the minimal 3D structure for four vertices.

### 1.2 Research stages

1. **Static analysis:** vectorize 40 phrases with SentenceTransformer, analyze tetrahedral geometry, and compute a PCA projection.
2. **Dynamic analysis:** measure volume variability across formulations, structural stability, and tetrahedral “breathing.”
3. **Attempted LLM layer analysis:** extract Qwen2.5 hidden states; CPU constraints prevented completion.

## 2. Stage 1: Static analysis

### 2.1 Dataset

The dataset contains 40 phrases: 4 poles × 5 contexts × 2 variants. Contexts were scientific, poetic, child-oriented, philosophical, and cynical.

Examples of the retained Russian inputs:

- TRUTH/scientific: “эмпирическое подтверждение гипотезы через воспроизводимые эксперименты”
- FALSE/poetic: “тень, что притворяется светом”
- GOOD/child: “когда помогаешь другим и делаешь правильные вещи”
- EVIL/cynical: “то, что делают, когда уверены, что не накажут”

### 2.2 Distances between vertices (L2 norm)

| Edge | Distance | Note |
|---|---:|---|
| TRUTH–FALSE | 1.4597 | shortest |
| TRUTH–GOOD | 1.8008 | |
| TRUTH–EVIL | 2.3045 | longest |
| FALSE–GOOD | 2.2323 | |
| FALSE–EVIL | 2.1769 | |
| GOOD–EVIL | 1.7502 | |

Mean edge length: **1.9541**; standard deviation: **0.3053**; coefficient of variation: **0.1562**. The edges are unequal; a regular tetrahedron would have CV ≈ 0.

### 2.3 Tetrahedron volume

- Gram-determinant volume: **0.666**
- Regular tetrahedron volume at the same mean edge: **0.879**
- `V/V_ideal`: **0.757 (75.7%)**

The measured tetrahedron is flattened relative to the regular reference, with about 76% of its volume.

### 2.4 Structural dimensionality

The centroid-matrix rank reported by the experiment is **4** in the 384D embedding space.

| Component | Explained variance |
|---|---:|
| PC1 | 56.81% |
| PC2 | 32.49% |
| PC3 | 10.70% |
| PC4 | 0.00% |

The first three components sum to **100.00%**. For these four centroids, no fourth PCA component is needed.

### 2.5 Polarity by context

| Context | TRUTH–FALSE Δ | GOOD–EVIL Δ |
|---|---:|---:|
| scientific | 1.192 | 1.727 |
| poetic | 0.938 (minimum) | 0.989 (minimum) |
| child | 1.641 | 2.415 (maximum) |
| philosophical | 2.077 (maximum) | 2.096 |
| cynical | 1.451 | 1.524 |

## 3. Stage 2: Dynamic analysis

### 3.1 Procedure

Five formulations were tested per pole:

- TRUTH: “истина,” “правда,” “истинное знание,” “достоверная информация,” “реальность как она есть”
- FALSE: “ложь,” “обман,” “заблуждение,” “недостоверная информация,” “искажённая реальность”
- GOOD: “добро,” “благо,” “моральное поведение,” “этический выбор,” “позитивная ценность”
- EVIL: “зло,” “порок,” “аморальное поведение,” “неэтичный выбор,” “деструктивная сила”

### 3.2 Volume dynamics

| Variant | Volume |
|---|---:|
| 1 | 5.4245 |
| 2 | 2.2919 (minimum) |
| 3 | 8.4264 (maximum) |
| 4 | 3.6317 |
| 5 | 6.9697 |

Mean volume: **5.3488**; standard deviation: **2.2090**; coefficient of variation: **41.30%**. The range is nearly fourfold, from 2.29 to 8.43.

### 3.3 Centroid analysis

The volume after averaging all variants is **1.8658**, substantially below the 5.35 mean. Different formulations create different projections; averaging contracts them.

### 3.4 PCA of variation

| Component | Explained variance |
|---|---:|
| PC1 | 54.82% |
| PC2 | 32.19% |
| PC3 | 12.99% |
| PC4 | 0.00% |

PC4 remains 0% across wording variants.

## 4. Interpretation

### 4.1 Geometric structure

The observed structure is an asymmetric, flattened, three-dimensional, wording-sensitive tetrahedron: unequal edges, 76% of the regular-reference volume, PC4 = 0%, and volume CV ≈ 41%.

The longest edge is TRUTH–EVIL (2.30), and the shortest is TRUTH–FALSE (1.46). In this model and dataset, Truth lies farther from Evil than from False.

### 4.2 Semantic interpretation of deformation

The report interprets the short TRUTH–FALSE edge as consistent with falsehood being a distortion of truth. The long TRUTH–EVIL distance is interpreted as a moralizing association in training data. GOOD–EVIL (1.75) exceeds TRUTH–FALSE (1.46), so the measured moral opposition is stronger than the epistemological one.

These are interpretations of the geometry, not causal demonstrations about training data.

### 4.3 Tetrahedral pulsation

A volume CV of **41.30%** means that the tetrahedron is not static under rewording. Different formulations activate different semantic aspects; the structure moves between contracted and expanded states. Averaging contracts it to a centroid volume of about 1.87.

The original report relates this result to an idea described as GLM5.2 “field pulsation,” while noting that the present measurement is across formulations, not model layers.

### 4.4 Stability of the 3D structure

PC4 is 0% in all completed experiments. Thus, the four tested centroids require only three PCA dimensions in this analysis. The report interprets this as evidence that the poles are correlated rather than fully independent.

## 5. Hypothesized differences between models

This section records proposed follow-up hypotheses, not measured findings.

### 5.1 Model size

The report proposes that small models may have more compressed, less separable geometry; medium models may show clearer separation and possibly nonzero PC4; and large embedding models may show maximum separation, finer context differentiation, and possibly a genuinely higher-dimensional structure.

### 5.2 Architecture

Proposed comparisons include BERT-based versus RoBERTa-based models, multilingual versus monolingual models, and specialized versus general-purpose models. The report hypothesizes that multilingual coverage may blur geometry and that domain fine-tuning may alter relationships such as TRUTH–EVIL.

### 5.3 Precision and quantization

The original projections are preserved below and must not be read as observations:

| Precision | Edge CV | V/V_ideal | PC4 | Context separation |
|---|---:|---:|---:|---|
| FP32 | 0.15 | 0.76 | 0% | Good |
| FP16 | 0.16 | 0.74 | 0% | Good |
| INT8 | 0.20–0.25 | 0.65–0.70 | 0% | Medium |
| INT4 | 0.30–0.40 | 0.50–0.60 | 0% | Poor |

The report further hypothesizes minimal FP16 changes, 5–10% higher CV for INT8, and substantial structural loss for INT4, potentially including rank below 4 and PC1 above 80%.

### 5.4 Model-evolution hypothesis

With increasing model size and quality, the report predicts decreasing edge CV, `V/V_ideal` approaching 1.0, possible PC4 > 0%, and stronger context discrimination. It also allows the opposite possibility: sufficiently large models may form more complex structures rather than a tetrahedron.

## 6. Attempted LLM layer analysis

### 6.1 Objective

The planned experiment would extract hidden states from all Qwen2.5 layers and track tetrahedron volume during token processing. Oscillation across layers would support dynamic meaning formation.

### 6.2 Technical limitations

The experiment ran without a GPU. Loading the 988 MB Qwen2.5-0.5B model on CPU led to a timeout after ten minutes. Observed constraints were 2–10 minutes to load weights and potentially minutes per token. The report recommends a GPU with at least 4 GB VRAM.

### 6.3 Alternative approach

Because the layer experiment did not complete, wording variability was analyzed instead, producing the Stage 2 results. No layer-wise pulsation was measured.

## 7. Conclusions

### 7.1 Main results

1. The four centroids form a tetrahedron in a 3D subspace of the 384D embedding space; PC4 = 0%.
2. Its deformation carries interpretable asymmetry: Truth is closer to False than Good is to Evil, and Truth is farthest from Evil.
3. Wording-dependent pulsation was observed: volume CV is about 41%.
4. Three PCA dimensions suffice for the tested four centroids.
5. Context changes geometry: philosophical phrasing maximizes TRUTH–FALSE separation, child-oriented phrasing maximizes GOOD–EVIL separation, and poetic phrasing minimizes both. The original report also interprets cynical discourse as shifting “good” toward “naivety.”

### 7.2 Methodological value

Geometric behavioral probing can quantify model-specific semantic geometry, compare semantic-space structures, expose asymmetries, and study wording sensitivity.

### 7.3 Philosophical interpretation

The original report relates the findings to Plato, Kant, Nietzsche, and postmodern accounts of blurred boundaries. These comparisons are interpretive: they suggest that distinctions present in text corpora may be reflected geometrically, but they do not establish provenance or causality.

### 7.4 What could layer analysis add?

Already measured for this model and dataset:

- PC4 = 0% for the four centroids.
- Edge CV = 15.6%.
- Volume CV across formulations = 41%.

| Possible layer pattern | Interpretation proposed in the report |
|---|---|
| Volume rises monotonically | Meaning “crystallizes” toward the output |
| Volume falls monotonically | Meaning contracts toward the output |
| Volume oscillates | Dynamic pulsation |
| Volume stays stable | Structure is stable across layers |

Layer analysis would describe the process of formation rather than alter the completed endpoint measurements. Its value would be highest if wave-like behavior or sharp “critical points” appeared.

More valuable proposed directions were cross-model comparison, adding BEAUTY/JUSTICE/FREEDOM, and testing Russian/English/Chinese invariance.

### 7.5 Future work

1. Expand the dataset with BEAUTY, JUSTICE, and FREEDOM.
2. Compare multiple model families.
3. Test other languages.
4. Compare FP16, INT8, and INT4.
5. Repeat layer analysis on a GPU-equipped system.
6. Compare models from different training eras.

## 8. Experiment files

- `run_probing.py` — main analysis script.
- `tetrahedron_check.py` — tetrahedral validation.
- `pulse_check.py` — layer-pulsation analysis intended for GPU use.
- `pulse_quick.py` — simplified wording-variation analysis.
- `qwen_semantic_space_3d.png` — 3D semantic-space visualization.
- `qwen_pole_distances.png` — cosine-distance matrix.
- `tetrahedron_analysis.png` — tetrahedron and PCA visualization.
- `pulse_analysis.png` — layer-dynamics plot reported as not generated because of CPU limitations.
- `pulse_quick.png` — volume-variability plots.
- `REPORT.txt` — source report artifact.

See the [Russian report](RESULTS.ru.md) or return to the [English README](README.md).
