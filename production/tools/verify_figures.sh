#!/usr/bin/env bash
# Check PDF geometry, fonts, size, and shared-style usage; render grayscale previews.
set -uo pipefail

FIG_DIR="${APJ_FIG_DIR:-../Paper/figures}"
PREVIEW_DIR="${APJ_PREVIEW_DIR:-production/preview}"   # Julia honours this too (apj_style.jl)

# Exit 2 means the checker is unavailable; exit 1 means a figure failed.
for t in pdfinfo pdffonts python3; do
  command -v "$t" >/dev/null 2>&1 || {
    echo "MISSING: $t — the mechanical checks cannot run on this machine"; exit 2; }
done
GREY_DIR="${GREY_DIR:-/tmp/apj_grey}"
COL_W=241.92      # 3.36 in
TEXT_W=511.20     # 7.10 in
MAX_H=561.60      # 7.80 in
TOL=0.5

# Use a plain list for compatibility with Bash 3.2.
ALL_FIGURES="
snapshot_maps:double
profiles_volume:single
heating_cooling_volume:single
profiles_mass:single
heating_cooling_mass:single
dissipation_convergence:double
numerical_dissipation:single
cooling_equilibria:single
magnetic_spectra_combined:single
emissivity_midplane:single
survey_history:single
"

# Check only the requested build products, avoiding stale unrelated PDFs.
FIGURES="$ALL_FIGURES"
if [[ -n ${APJ_VERIFY_FIGURES:-} ]]; then
  FIGURES=""
  for want in $APJ_VERIFY_FIGURES; do
    for entry in $ALL_FIGURES magnetic_spectra:single phase_diagrams:single heating_correlation:single; do
      [[ ${entry%%:*} == "$want" ]] && FIGURES="$FIGURES $entry"
    done
  done
  n_sel=$(echo $FIGURES | wc -w | tr -d " "); n_all=$(echo $ALL_FIGURES | wc -w | tr -d " ")
  echo "checking $n_sel of $n_all figure(s) — the ones this build wrote"
  if [[ -z ${FIGURES// /} ]]; then
    echo "this build wrote no figures — nothing to check."; exit 0
  fi
fi

fail=0
note() { printf '  %-9s %s\n' "$1" "$2"; }
mkdir -p "$GREY_DIR"

for entry in $FIGURES; do
  name=${entry%%:*}; slot=${entry##*:}
  pdf="$FIG_DIR/$name.pdf"
  echo "── $name  ($slot)"
  if [[ ! -f $pdf ]]; then note FAIL "not built: $pdf"; fail=1; continue; fi

  # One page, correct column width, and height below the caption allowance.
  info=$(pdfinfo "$pdf")
  pages=$(awk '/^Pages:/{print $2}' <<<"$info")
  read -r w h < <(awk '/^Page size:/{print $3, $5}' <<<"$info")
  target=$([ "$slot" = double ] && echo "$TEXT_W" || echo "$COL_W")
  [[ $pages == 1 ]] || { note FAIL "$pages pages (must be 1 — no PDFmerger)"; fail=1; }
  awk -v w="$w" -v t="$target" -v tol="$TOL" 'BEGIN{exit !(w-t<tol && t-w<tol)}' \
    && note ok "width $w pt = $target pt" \
    || { note FAIL "width $w pt != $target pt (±$TOL)"; fail=1; }
  awk -v h="$h" -v m="$MAX_H" 'BEGIN{exit !(h<=m)}' \
    && note ok "height $h pt <= MAX_H $MAX_H pt" \
    || { note FAIL "height $h pt exceeds MAX_H $MAX_H pt"; fail=1; }

  mb=$(awk -v b="$(stat -f%z "$pdf" 2>/dev/null || stat -c%s "$pdf")" 'BEGIN{printf "%.2f", b/1e6}')
  awk -v m="$mb" 'BEGIN{exit !(m>10)}' \
    && note WARN "$mb MB — set rasterize = 6 on the heatmaps" \
    || note ok "$mb MB"

  # Require embedded STIX Two Text or Computer Modern fonts.
  bad=$(pdffonts "$pdf" | tail -n +3 | awk '{print $1}' \
        | grep -vE 'STIXTwoText|NewCM' || true)
  [[ -z $bad ]] && note ok "fonts: only STIX Two Text + New Computer Modern" \
                || { note FAIL "font fallback: $(tr '\n' ' ' <<<"$bad")"; fail=1; }

  # Render grayscale copies for visual inspection.
  png="$PREVIEW_DIR/$name.png"
  if [[ -f $png ]]; then
    python3 -c "from PIL import Image; Image.open('$png').convert('L').save('$GREY_DIR/$name.png')" \
      && note ok "greyscale → $GREY_DIR/$name.png (LOOK AT IT)"
  else
    note WARN "no preview PNG — rerun the figure to regenerate it"
  fi
done

# Check that presentation constants are centralized in apj_style.jl.
echo "── style leaks (figure scripts)"
leak=$(grep -nE 'fontsize|linewidth|markersize|size = \(' production/*.jl \
       | grep -vE 'apj_style|FS_|LW_|MARKER_SZ|TL_|COL_W|TEXT_W|MAX_H|# ' || true)
[[ -z $leak ]] && note ok "none" || { printf '%s\n' "$leak"; note FAIL "hard-coded style above"; fail=1; }

echo
[[ $fail == 0 ]] && echo "ALL MECHANICAL CHECKS PASSED — now LOOK at $PREVIEW_DIR and $GREY_DIR." \
                 || echo "FAILURES above."
exit $fail
