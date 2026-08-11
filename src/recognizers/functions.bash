get_model_dir() {
  local base_dir=$1
  local language=$2
  local architecture=$3
  local loss_terms=$4
  local validation_data=$5
  local trial_no=$6
  printf %s "$base_dir/models/$language/$architecture/$loss_terms/$validation_data/$trial_no"
}

get_language_dir() {
  local base_dir=$1
  local language=$2
  printf %s "$base_dir/languages/$language"
}

format_row_name() {
  local architecture=$1
  local loss_terms=$2
  local validation_data=$3
  case $architecture in
    transformer) a='\transformerabbrev{} (SPE)' ;;
    transformer-rope) a='\transformerabbrev{} (RoPE)' ;;
    transformer-alibi) a='\transformerabbrev{} (ALiBi)' ;;
    transformer-txl) a='\transformerabbrev{} (TXL)' ;;
    transformer-none) a='\transformerabbrev{} (NoPE)' ;;
    rnn) a='\rnnabbrev{}' ;;
    lstm) a='\lstmabbrev{}' ;;
    *) return 1 ;;
  esac
  case $loss_terms in
    rec) l='' ;;
    rec+lm) l='+\languagemodelingabbrev{}, ' ;;
    rec+ns) l='+\nextsymbolsabbrev{}, ' ;;
    rec+lm+ns) l='+\languagemodelingabbrev{}+\nextsymbolsabbrev{}, ' ;;
    *) return 1 ;;
  esac
  case $validation_data in
    validation-short) v='\validationshortabbrev{}' ;;
    validation-long) v='\validationlongabbrev{}' ;;
    *) return 1 ;;
  esac
  echo -n "$a ($l$v)"
}
