**English** | [Р СѓСЃСЃРєРёР№](README.ru.md)

# Behavioral Probing of Semantic Space: The Tetrahedron of Polarities

This repository contains the code, experimental material, and results of an investigation into the geometry of four semantic polarities in language-model embedding space: **TRUTH, FALSE, GOOD, and EVIL**.

The Russian-language prompts are intentionally retained in the scripts and reports as part of the experimental material. Translating them would change the inputs and could affect reproducibility.

## Hypothesis

The four polarities form a tetrahedral structure (a 3-simplex) in a high-dimensional embedding space. The structure is deformed rather than regular and changes volume as wording activates different semantic facetsвЂ”a behavior described here as вЂњpulsation.вЂќ

## Methodology

The main experiment used `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensions) to embed 40 Russian phrases: four poles Г— five contexts Г— two variants. The contexts were scientific, poetic, child-oriented, philosophical, and cynical. The analysis measured centroid distances, tetrahedron volume, and PCA dimensionality.

A second experiment used five alternative formulations for each pole to measure volume variability. A layer-wise Qwen2.5-0.5B experiment was attempted but did not complete under the available CPU-only conditions; no layer-wise conclusion is claimed.

## Key findings

1. **Three-dimensional centroid geometry:** the first three principal components explain 100.00% of variance among the four centroids; PC4 is 0.00%.
2. **Semantic asymmetry:** `TRUTHвЂ“EVIL` is the longest edge (2.3045), while `TRUTHвЂ“FALSE` is the shortest (1.4597). Edge CV is 15.62%.
3. **Flattening relative to a regular tetrahedron:** measured volume is 0.666 versus 0.879 for a regular tetrahedron with the same mean edge; `V/V_ideal = 0.757`.
4. **Wording-dependent pulsation:** volumes range from 2.2919 to 8.4264, with mean 5.3488, standard deviation 2.2090, and CV 41.30%.

These observations apply to the tested model, prompts, and analysis. Interpretive and cross-model projections in the report are hypotheses, not measured results.

## Repository contents

- `run_probing.py` вЂ” static embedding, centroid, and PCA analysis.
- `tetrahedron_check.py` вЂ” geometric validation.
- `pulse_quick.py` вЂ” wording-variation volume analysis.
- `pulse_check.py` вЂ” optional layer-wise experiment intended for a GPU-equipped system.
- [RESULTS.md](RESULTS.md) вЂ” detailed English report.
- [RESULTS.ru.md](RESULTS.ru.md) вЂ” complete Russian report.
- `*.png` вЂ” generated visualizations.

## Reproduction

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python run_probing.py
python tetrahedron_check.py
python pulse_quick.py

# Optional, heavier layer-wise experiment:
python pulse_check.py
```

## Results summary

| Metric | Value | Interpretation |
|---|---:|---|
| PC4 | 0.00% | Four centroids fit a 3D affine subspace |
| Edge CV | 15.62% | Asymmetric tetrahedron |
| Volume CV | 41.30% | Strong wording-dependent variability |
| V/V_ideal | 0.757 | Volume is 75.7% of the regular reference |

## Citation

```bibtex
@misc{semantic_tetrahedron_2026,
  title        = {Behavioral Probing of Semantic Space: The Tetrahedron of Polarities},
  author       = {Amberum.Space},
  year         = {2026},
  howpublished = {\url{https://github.com/Amberum/tetrahedron}}
}
```

## License

[MIT](LICENSE)

## Contact

For questions or collaboration, open an issue at <https://github.com/Amberum/tetrahedron>.