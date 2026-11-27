# Builds main.pdf. Uses latexmk when it is installed, tectonic otherwise.

SOURCES := main.tex references.bib $(wildcard sections/*.tex) $(wildcard tables/*.tex) $(wildcard figures/*.pdf)

.PHONY: all clean

all: main.pdf

main.pdf: $(SOURCES)
	if command -v latexmk >/dev/null; then latexmk -pdf -interaction=nonstopmode main.tex; else tectonic -X compile main.tex; fi

clean:
	if command -v latexmk >/dev/null; then latexmk -c; fi
	rm -f *.aux *.bbl *.blg *.fls *.fdb_latexmk *.log *.out *.synctex.gz
