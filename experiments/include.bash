SINGULARITY_IMAGE_FILE=neural-network-recognizers.sif
BASE_DIR=data
FIGURES_DIR=$BASE_DIR/figures

FINITE_AUTOMATON_LANGUAGES=( \
  even-pairs \
  repeat-01 \
  parity \
  cycle-navigation \
  modular-arithmetic-simple \
  dyck-2-3 \
  first \
)
HAND_WRITTEN_LANGUAGES=( \
  majority \
  stack-manipulation \
  marked-reversal \
  unmarked-reversal \
  marked-copy \
  missing-duplicate-string \
  odds-first \
  binary-addition \
  binary-multiplication \
  compute-sqrt \
  bucket-sort \
)
LANGUAGES=( \
  "${FINITE_AUTOMATON_LANGUAGES[@]}" \
  "${HAND_WRITTEN_LANGUAGES[@]}"
)

FIXED_K_VALS=()
FIXED_K_LANGUAGES=()
declare -A FIXED_K_TRAIN_MIN
declare -A FIXED_K_TRAIN_MAX

for i in {0..25}; do
  FIXED_K_VALS+=("$i");
  FIXED_K_LANGUAGES+=("fixed-k-$i")

  FIXED_K_TRAIN_MIN["$i"]=64
  FIXED_K_TRAIN_MAX["$i"]=128
done

DILUTION_LENGTHS=(256 384 512 640 768 896 1024) #Full uniform sequence (2x, 3x, 4x, 5x, 6x, 7x, 8x)

FIXED_K_ARCHITECTURES=(transformer transformer-none)

ARCHITECTURES=(transformer rnn lstm transformer-none transformer-rope transformer-alibi transformer-txl)
TRANSF_ENCODINGS_ARCHITECTURES=(transformer transformer-none transformer-rope transformer-alibi transformer-txl)
POSITIONAL_ENCODINGS=(sinusoidal none rope alibi txl) # Only applies to transformers; sinusoidal is the default
LOSS_TERMS=(rec rec+lm rec+ns rec+lm+ns)
VALIDATION_SETS=(validation-{short,long})
TRIALS=({1..10})
PROBING_ARCHITECTURES=(transformer transformer-none)

submit_job() {
  bash experiments/submit_job.bash "$@"
}

to_latex_id() {
  sed '
    s/[-_]//g;
    s/0/zero/g;
    s/1/one/;
    s/2/two/;
    s/3/three/;
    s/4/four/;
    s/5/five/;
    s/6/six/;
    s/7/seven/;
    s/8/eight/;
    s/9/nine/;
  ' <<<"$1"
}

format_language_name() {
  if [[ "$1" == fixed-k-* ]]; then
    local k_val
    k_val=$(echo "$1" | sed 's/fixed-k-//')
    
    local word_val=""
    for (( i=0; i<${#k_val}; i++ )); do
      case "${k_val:$i:1}" in
        0) word_val+="zero" ;;
        1) word_val+="one" ;;
        2) word_val+="two" ;;
        3) word_val+="three" ;;
        4) word_val+="four" ;;
        5) word_val+="five" ;;
        6) word_val+="six" ;;
        7) word_val+="seven" ;;
        8) word_val+="eight" ;;
        9) word_val+="nine" ;;
      esac
    done
    
    echo "\\languagefixedk${word_val}{}"
  else
    echo "\\language$(to_latex_id "$1"){}"
  fi
}
