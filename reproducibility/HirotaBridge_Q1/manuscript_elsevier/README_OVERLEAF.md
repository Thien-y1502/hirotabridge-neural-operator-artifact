# Overleaf build instructions

1. Upload the complete contents of this archive as one Overleaf project.
2. Select `main.tex` as the main document.
3. Select **pdfLaTeX** and a current TeX Live distribution.
4. Compile twice if Overleaf does not automatically repeat the bibliography pass.

The source uses Elsevier's two-column CAS class (`cas-dc`) with sorted and compressed numeric citations. All class support files, bibliography files, thumbnails, section files, and publication figures required for a self-contained build are included.

The local `cas-common.sty` differs from the upstream CAS 2.4 support file only by a zero-width-box glue fix that suppresses an intentional keyword-overlay overflow warning without changing placement. `main.tex` also suppresses the empty ORCID footnote produced by CAS when no verified ORCID has been supplied. No author identifier has been inferred.

The supplied PDF was compiled from this source. The final build was checked for undefined citations, undefined cross-references, and overfull boxes; none remained. Every rendered page was also inspected for clipped equations, tables, captions, and references.

