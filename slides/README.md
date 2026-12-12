# Beamer deck: the cmdjax implementation

`main.pdf` is the compiled deck (99 frames, 292 pages with overlays; the bidomain section is frames 72-91).

## Build

LuaLaTeX is required (Fira Sans / Fira Mono / Fira Math via `fontspec` + `unicode-math`, metropolis theme):

    lualatex main.tex && lualatex main.tex

TeX Live packages used: beamer, beamertheme-metropolis, fira, firamath, unicode-math, tikz/pgfplots,
listings, animate, booktabs.

## Layout

    main.tex        title page and section includes
    preamble.tex    fonts, Okabe-Ito palette, theme colours, TikZ/pgfplots/listings styles
    sec/*.tex       one file per section
    data/*.dat      plot data (spectra, convergence, 1-D Karma runs, helix angles)
    tools/*.py      scripts that regenerate data/ (NumPy/SciPy only)
    media/          bidomain figure and video frames (multipage PDFs for the animate package),
                    taken from cmd_sicmd_jax/docs/bidomain/

## Regenerating the data

    python tools/gen_data.py data      # spectra, dt limits, convergence, sparsity, helix angles
    python tools/karma1d.py data       # 1-D Karma pulses (CMD/SICMD) and the CMD instability frames
    python tools/pulse_anim.py data    # frames for the animate-package slide
    python tools/gen_bidomain.py data  # spectra of the 1-D flux operator vs D2hat

The media/ frames were extracted with ffmpeg (every 5th / 4th frame of
karma_bidomain_spiral.mp4 / bidomain_heart.mp4) and packed into multipage PDFs with Pillow.

The scripts re-implement the package's Lobatto points, D1/D2, the overlapping grid and the
no-flux elimination in NumPy (`tools/gen_lib.py`), so they run without JAX.

## Notes

* Animations are beamer overlays (work in any viewer) plus three `animate` slides
  (they need Acrobat Reader, Okular or PDF-XChange; other viewers show the first frame).
* Colours: Okabe-Ito; lines in plots also differ by dash style and marker.
