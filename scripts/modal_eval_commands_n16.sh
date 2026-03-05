#!/bin/bash
# ==============================================================================
# V1-Infer Pairwise Verification Commands — N=16, Budget=3.0 (Modal)
# ==============================================================================
#
# 10 commands total: 4 math + 6 code
# - 2 models: openai/gpt-oss-20b, Qwen/Qwen3-4B-Instruct-2507
# - Math benchmarks: aime_2025, hmmt_feb_2025
# - Code benchmarks: test_livecodebench_v6, test_livecodebench, code_contests
# - USE_GPTOSS=true for GPT-OSS, false for Qwen
#
# ==============================================================================

cd "$(dirname "$0")/.."

################################################################################
#                              MATH COMMANDS (4)
################################################################################
#
# Shell script: run_e2e_pairwise_math.sh
# Positional args (16):
#   $1  MODEL_PATH
#   $2  MODEL_DIR_NAME_OVERRIDE
#   $3  DATASET_NAME
#   $4  START_IDX
#   $5  TOTAL_SAMPLES
#   $6  BUDGET_MULTIPLIER
#   $7  USE_GPTOSS
#   $8  REASONING_EFFORT
#   $9  TEMPERATURE
#   $10 LOAD_CACHE
#   $11 SEED
#   $12 MAX_WINDOW
#   $13 TAU
#   $14 N_PASSES
#   $15 FLEXIBLE_THINK
#
################################################################################

# ------------------------------------------------------------------------------
# Command 1: GPT-OSS | AIME 2025 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  openai/gpt-oss-20b
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                aime_2025
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# USE_GPTOSS                  true
# REASONING_EFFORT            medium
# TEMPERATURE                 1.0
# LOAD_CACHE                  false
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise_math.sh "openai/gpt-oss-20b" "" "aime_2025" 0 -1 3.0 true medium 1.0 false 1234 8 0.1 16 false' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 2: GPT-OSS | HMMT Feb 2025 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  openai/gpt-oss-20b
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                hmmt_feb_2025
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# USE_GPTOSS                  true
# REASONING_EFFORT            medium
# TEMPERATURE                 1.0
# LOAD_CACHE                  false
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise_math.sh "openai/gpt-oss-20b" "" "hmmt_feb_2025" 0 -1 3.0 true medium 1.0 false 1234 8 0.1 16 false' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 3: Qwen-4B | AIME 2025 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  Qwen/Qwen3-4B-Instruct-2507
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                aime_2025
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# USE_GPTOSS                  false
# REASONING_EFFORT            medium
# TEMPERATURE                 1.0
# LOAD_CACHE                  false
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise_math.sh "Qwen/Qwen3-4B-Instruct-2507" "" "aime_2025" 0 -1 3.0 false medium 1.0 false 1234 8 0.1 16 false' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 4: Qwen-4B | HMMT Feb 2025 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  Qwen/Qwen3-4B-Instruct-2507
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                hmmt_feb_2025
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# USE_GPTOSS                  false
# REASONING_EFFORT            medium
# TEMPERATURE                 1.0
# LOAD_CACHE                  false
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise_math.sh "Qwen/Qwen3-4B-Instruct-2507" "" "hmmt_feb_2025" 0 -1 3.0 false medium 1.0 false 1234 8 0.1 16 false' --n-gpus 3


################################################################################
#                              CODE COMMANDS (6)
################################################################################
#
# Shell script: run_e2e_pairwise.sh
# Positional args (19):
#   $1  MODEL_PATH
#   $2  MODEL_DIR_NAME_OVERRIDE
#   $3  DATASET_NAME
#   $4  START_IDX
#   $5  TOTAL_SAMPLES
#   $6  BUDGET_MULTIPLIER
#   $7  CODE_PROMPT_TEMPLATE
#   $8  USE_GPTOSS
#   $9  REASONING_EFFORT
#   $10 TEMPERATURE
#   $11 LOAD_CACHE
#   $12 DATA_SOURCE
#   $13 SEED
#   $14 MAX_WINDOW
#   $15 TAU
#   $16 N_PASSES
#   $17 FLEXIBLE_THINK
#   $18 USE_SGLANG
#
################################################################################

# ------------------------------------------------------------------------------
# Command 5: GPT-OSS | LCB-v6 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  openai/gpt-oss-20b
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                test_livecodebench_v6
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# CODE_PROMPT_TEMPLATE        livecodebench_v6_prompt_default
# USE_GPTOSS                  true
# REASONING_EFFORT            medium
# TEMPERATURE                 0.6
# LOAD_CACHE                  false
# DATA_SOURCE                 livecodebench
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# USE_SGLANG                  true
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise.sh "openai/gpt-oss-20b" "" "test_livecodebench_v6" 0 -1 3.0 livecodebench_v6_prompt_default true medium 0.6 false livecodebench 1234 8 0.1 16 false true' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 6: GPT-OSS | LCB-v5 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  openai/gpt-oss-20b
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                test_livecodebench
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# CODE_PROMPT_TEMPLATE        livecodebench_v6_prompt_default
# USE_GPTOSS                  true
# REASONING_EFFORT            medium
# TEMPERATURE                 0.6
# LOAD_CACHE                  false
# DATA_SOURCE                 livecodebench
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# USE_SGLANG                  true
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise.sh "openai/gpt-oss-20b" "" "test_livecodebench" 0 -1 3.0 livecodebench_v6_prompt_default true medium 0.6 false livecodebench 1234 8 0.1 16 false true' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 7: GPT-OSS | CodeContests | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  openai/gpt-oss-20b
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                code_contests
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# CODE_PROMPT_TEMPLATE        livecodebench_v6_prompt_default
# USE_GPTOSS                  true
# REASONING_EFFORT            medium
# TEMPERATURE                 0.6
# LOAD_CACHE                  false
# DATA_SOURCE                 code_contests
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# USE_SGLANG                  true
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise.sh "openai/gpt-oss-20b" "" "code_contests" 0 -1 3.0 livecodebench_v6_prompt_default true medium 0.6 false code_contests 1234 8 0.1 16 false true' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 8: Qwen-4B | LCB-v6 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  Qwen/Qwen3-4B-Instruct-2507
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                test_livecodebench_v6
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# CODE_PROMPT_TEMPLATE        livecodebench_v6_prompt_instruct
# USE_GPTOSS                  false
# REASONING_EFFORT            medium
# TEMPERATURE                 0.6
# LOAD_CACHE                  false
# DATA_SOURCE                 livecodebench
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# USE_SGLANG                  true
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise.sh "Qwen/Qwen3-4B-Instruct-2507" "" "test_livecodebench_v6" 0 -1 3.0 livecodebench_v6_prompt_instruct false medium 0.6 false livecodebench 1234 8 0.1 16 false true' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 9: Qwen-4B | LCB-v5 | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  Qwen/Qwen3-4B-Instruct-2507
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                test_livecodebench
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# CODE_PROMPT_TEMPLATE        livecodebench_v6_prompt_instruct
# USE_GPTOSS                  false
# REASONING_EFFORT            medium
# TEMPERATURE                 0.6
# LOAD_CACHE                  false
# DATA_SOURCE                 livecodebench
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# USE_SGLANG                  true
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise.sh "Qwen/Qwen3-4B-Instruct-2507" "" "test_livecodebench" 0 -1 3.0 livecodebench_v6_prompt_instruct false medium 0.6 false livecodebench 1234 8 0.1 16 false true' --n-gpus 3

# ------------------------------------------------------------------------------
# Command 10: Qwen-4B | CodeContests | Budget 3.0 | N=16
# ------------------------------------------------------------------------------
# Variable                    Value
# --------                    -----
# MODEL_PATH                  Qwen/Qwen3-4B-Instruct-2507
# MODEL_DIR_NAME_OVERRIDE     (empty)
# DATASET_NAME                code_contests
# START_IDX                   0
# TOTAL_SAMPLES               -1
# BUDGET_MULTIPLIER           3.0
# CODE_PROMPT_TEMPLATE        livecodebench_v6_prompt_instruct
# USE_GPTOSS                  false
# REASONING_EFFORT            medium
# TEMPERATURE                 0.6
# LOAD_CACHE                  false
# DATA_SOURCE                 code_contests
# SEED                        1234
# MAX_WINDOW                  8
# TAU                         0.1
# N_PASSES                    16
# FLEXIBLE_THINK              false
# USE_SGLANG                  true
# ------------------------------------------------------------------------------
modal run modal_eval.py --cmd './eval/scripts/run_e2e_pairwise.sh "Qwen/Qwen3-4B-Instruct-2507" "" "code_contests" 0 -1 3.0 livecodebench_v6_prompt_instruct false medium 0.6 false code_contests 1234 8 0.1 16 false true' --n-gpus 3
