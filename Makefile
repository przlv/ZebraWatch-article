LATEX ?= tectonic
PYTHON ?= python3

.PHONY: all article example dist clean

all: article example

article:
	mkdir -p build
	$(LATEX) -o build article.tex

example:
	mkdir -p example/build
	cd example && $(LATEX) -o build example.tex

# Keep relative paths to the figures and control crops in the Overleaf zip.
dist:
	"$(PYTHON)" -c "from pathlib import Path; Path('dist').mkdir(exist_ok=True)"
	"$(PYTHON)" -m zipfile -c dist/misis-article.zip article.tex misisarticle.cls LICENSE figures data README.md analyze.py extra.py rerun.py reference.py

clean:
	rm -rf build example/build dist
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.bcf *.run.xml *.xdv *.synctex.gz *.fls *.fdb_latexmk
	rm -f article.pdf example/example.pdf
