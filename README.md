# GitHub README package

## Upload to GitHub

1. Extract `Residual_Stress_GitHub_Package.zip`.
2. Copy `README.md` and the complete `assets/` directory into the same directory in your repository, normally the repository root.
3. Open `README.md` in GitHub's rendered view.

Keep the asset filenames and directory structure intact. The README uses relative paths, so uploading the README without `assets/` will leave missing images.

## Included files

| File or directory | Purpose |
| --- | --- |
| `README.md` | Ready-to-upload README with all 27 display equations and 27 inline expressions rendered as local SVG images |
| `assets/*.png` | The four figures referenced by the README |
| `assets/figures_pdf/` | PDF exports of the same four figures, preserving the available vector content |
| `assets/equations/` | Self-contained SVG equation images with accessible text labels and no external font dependencies |
| `assets/badges/` | Local versions of the four method/solver badges |
| `README_MATH.md` | Editable native-math version with explicit command arguments and protected inline math delimiters |
| `source/equations.json` | Every equation's source, label, output path, and dimensions |
| `source/equations.tex` | A standalone LaTeX document containing the same display and inline expressions |
| `preview.html` | Offline preview of the ready-to-upload README; open it in a browser after extracting the ZIP |

The main `README.md` and the offline preview display the already-rendered equation images. Viewing them requires no LaTeX installation, MathJax download, or math plugin. The SVGs include a white background so their black mathematical notation stays readable on both light and dark page backgrounds.

Use `README_MATH.md` if you prefer GitHub to typeset the editable mathematical source. GitHub documents both fenced `math` blocks and backtick-protected inline math in its [mathematical-expression guide](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions). The equations were also parsed and rendered using MathJax 3.2.2. The main image-based README is independent of that renderer at viewing time.

If you change mathematical content in the native-math source, update the corresponding SVG before using the image-based README; the source files and images do not synchronize automatically.

The offline preview was checked in Chromium at desktop and mobile widths. All 62 referenced images loaded, no remote image requests were required, and neither viewport had horizontal page overflow. This is a local rendering check; the package has not been published to a GitHub repository.

## Figure provenance

All four figures were cropped from the supplied `Residual_stress_phase_field(8).pdf`. These exports use the latest manuscript's figures, rather than the older separately attached graphical-abstract PDFs.

| Asset | Figure | PDF page |
| --- | --- | ---: |
| `assets/Graphical_Abstract.png` | Graphical abstract | 1 |
| `assets/Fig_2_Conceptual_Overview.png` | Paper Figure 1: conceptual overview | 5 |
| `assets/Fig_3_Configurational_Workflow.png` | Paper Figure 2: configurational workflow | 10 |
| `assets/Fig_4_Staggered_Acceleration.png` | Paper Figure 3: staggered acceleration | 19 |

The existing asset filenames have been retained, while the captions follow the current paper's figure numbering. PNG exports are rendered at 360 dpi; PDF exports preserve the available source quality. The figure captions remain in the README, outside the exported images.

This is the complete README-and-figures package. The supplied material did not contain the numerical solver's repository files.
