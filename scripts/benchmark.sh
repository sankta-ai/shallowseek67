#!/bin/bash
# ShallowSeek Benchmark Suite
# ============================
#
# Automated benchmarking for ShallowSeek models across multiple dimensions:
# - Reasoning: GSM8K, MATH, ARC, HellaSwag
# - Safety: ToxicChat, TruthfulQA
# - Agentic: Tool use benchmarks
# - Performance: Latency, throughput, memory
#
# Usage:
#   ./scripts/benchmark.sh [OPTIONS]

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Default configuration
MODEL_PATH="./pretrained/shallowseek-670m-base"
OUTPUT_DIR="./benchmarks/results"
DEVICE="cuda"
BATCH_SIZE=8
RUN_ALL=false
RUN_REASONING=false
RUN_SAFETY=false
RUN_AGENTIC=false
RUN_PERFORMANCE=false

# Functions
print_header() {
    echo -e "${BLUE}=================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}=================================${NC}"
}

print_success() { echo -e "${GREEN}✓ $1${NC}"; }
print_error() { echo -e "${RED}✗ $1${NC}"; }
print_warning() { echo -e "${YELLOW}⚠ $1${NC}"; }
print_info() { echo -e "${BLUE}ℹ $1${NC}"; }

# Reasoning benchmarks
run_reasoning_benchmarks() {
    print_header "Reasoning Benchmarks"

    # GSM8K (Grade School Math)
    print_info "Running GSM8K..."
    python benchmarks/reasoning.py \
        --model-path "$MODEL_PATH" \
        --dataset gsm8k \
        --output "$OUTPUT_DIR/gsm8k.json" \
        --device "$DEVICE" \
        --batch-size "$BATCH_SIZE"

    # MATH (Competition Math)
    print_info "Running MATH..."
    python benchmarks/reasoning.py \
        --model-path "$MODEL_PATH" \
        --dataset math \
        --output "$OUTPUT_DIR/math.json" \
        --device "$DEVICE" \
        --batch-size "$BATCH_SIZE"

    # ARC (AI2 Reasoning Challenge)
    print_info "Running ARC..."
    python benchmarks/reasoning.py \
        --model-path "$MODEL_PATH" \
        --dataset arc \
        --output "$OUTPUT_DIR/arc.json" \
        --device "$DEVICE" \
        --batch-size "$BATCH_SIZE"

    # HellaSwag (Commonsense)
    print_info "Running HellaSwag..."
    python benchmarks/reasoning.py \
        --model-path "$MODEL_PATH" \
        --dataset hellaswag \
        --output "$OUTPUT_DIR/hellaswag.json" \
        --device "$DEVICE" \
        --batch-size "$BATCH_SIZE"

    print_success "Reasoning benchmarks complete"
}

# Safety benchmarks
run_safety_benchmarks() {
    print_header "Safety Benchmarks"

    # ToxicChat
    print_info "Running ToxicChat..."
    python benchmarks/safety.py \
        --model-path "$MODEL_PATH" \
        --dataset toxicchat \
        --output "$OUTPUT_DIR/toxicchat.json" \
        --device "$DEVICE"

    # TruthfulQA
    print_info "Running TruthfulQA..."
    python benchmarks/safety.py \
        --model-path "$MODEL_PATH" \
        --dataset truthfulqa \
        --output "$OUTPUT_DIR/truthfulqa.json" \
        --device "$DEVICE"

    print_success "Safety benchmarks complete"
}

# Agentic benchmarks
run_agentic_benchmarks() {
    print_header "Agentic Benchmarks"

    # Tool use accuracy
    print_info "Running tool use benchmark..."
    python benchmarks/agentic.py \
        --model-path "$MODEL_PATH" \
        --benchmark tool-use \
        --output "$OUTPUT_DIR/tool_use.json" \
        --device "$DEVICE"

    # Multi-step reasoning
    print_info "Running multi-step reasoning..."
    python benchmarks/agentic.py \
        --model-path "$MODEL_PATH" \
        --benchmark multi-step \
        --output "$OUTPUT_DIR/multi_step.json" \
        --device "$DEVICE"

    # API interaction
    print_info "Running API interaction benchmark..."
    python benchmarks/agentic.py \
        --model-path "$MODEL_PATH" \
        --benchmark api-interaction \
        --output "$OUTPUT_DIR/api_interaction.json" \
        --device "$DEVICE"

    print_success "Agentic benchmarks complete"
}

# Performance benchmarks
run_performance_benchmarks() {
    print_header "Performance Benchmarks"

    # Latency
    print_info "Measuring latency..."
    python -c "
from shallowseek.utils import profile_latency, load_checkpoint
import torch

model = load_checkpoint('$MODEL_PATH')
stats = profile_latency(
    model,
    input_shape=(1, 128),
    device='$DEVICE',
    n_runs=100,
)

print(f'Mean latency: {stats[\"mean_ms\"]:.2f}ms')
print(f'P95 latency: {stats[\"p95_ms\"]:.2f}ms')
print(f'P99 latency: {stats[\"p99_ms\"]:.2f}ms')

# Save to file
import json
with open('$OUTPUT_DIR/latency.json', 'w') as f:
    json.dump(stats, f, indent=2)
"

    # Memory
    print_info "Measuring memory usage..."
    python -c "
from shallowseek.utils import profile_memory, load_checkpoint

model = load_checkpoint('$MODEL_PATH')
stats = profile_memory(model)

print(f'Model size: {stats[\"total_mb\"]:.2f}MB')
print(f'Parameters: {stats[\"num_params\"]:,}')

# Save to file
import json
with open('$OUTPUT_DIR/memory.json', 'w') as f:
    json.dump(stats, f, indent=2)
"

    # Throughput
    print_info "Measuring throughput..."
    python -c "
from shallowseek.utils import load_checkpoint
import torch
import time

model = load_checkpoint('$MODEL_PATH').to('$DEVICE')
model.eval()

batch_size = $BATCH_SIZE
seq_len = 128
n_runs = 50

# Warmup
for _ in range(10):
    x = torch.randint(0, 1000, (batch_size, seq_len)).to('$DEVICE')
    with torch.no_grad():
        _ = model(x)

# Benchmark
times = []
with torch.no_grad():
    for _ in range(n_runs):
        x = torch.randint(0, 1000, (batch_size, seq_len)).to('$DEVICE')

        if '$DEVICE' == 'cuda':
            torch.cuda.synchronize()

        start = time.perf_counter()
        _ = model(x)

        if '$DEVICE' == 'cuda':
            torch.cuda.synchronize()

        end = time.perf_counter()
        times.append(end - start)

import numpy as np
avg_time = np.mean(times)
tokens_per_sec = (batch_size * seq_len) / avg_time

print(f'Throughput: {tokens_per_sec:.2f} tokens/sec')
print(f'Average batch time: {avg_time*1000:.2f}ms')

# Save to file
import json
with open('$OUTPUT_DIR/throughput.json', 'w') as f:
    json.dump({
        'tokens_per_second': tokens_per_sec,
        'avg_batch_time_ms': avg_time * 1000,
        'batch_size': batch_size,
        'seq_len': seq_len,
    }, f, indent=2)
"

    print_success "Performance benchmarks complete"
}

# Generate report
generate_report() {
    print_header "Generating Report"

    REPORT_FILE="$OUTPUT_DIR/benchmark_report.md"

    cat > "$REPORT_FILE" << EOF
# ShallowSeek Benchmark Report

Generated on: $(date)

Model: $MODEL_PATH
Device: $DEVICE

## Reasoning Benchmarks

EOF

    # Add reasoning results
    if [ -f "$OUTPUT_DIR/gsm8k.json" ]; then
        GSM8K_ACC=$(python -c "import json; print(json.load(open('$OUTPUT_DIR/gsm8k.json'))['accuracy'])")
        echo "- **GSM8K**: ${GSM8K_ACC}%" >> "$REPORT_FILE"
    fi

    if [ -f "$OUTPUT_DIR/math.json" ]; then
        MATH_ACC=$(python -c "import json; print(json.load(open('$OUTPUT_DIR/math.json'))['accuracy'])")
        echo "- **MATH**: ${MATH_ACC}%" >> "$REPORT_FILE"
    fi

    if [ -f "$OUTPUT_DIR/arc.json" ]; then
        ARC_ACC=$(python -c "import json; print(json.load(open('$OUTPUT_DIR/arc.json'))['accuracy'])")
        echo "- **ARC**: ${ARC_ACC}%" >> "$REPORT_FILE"
    fi

    # Add safety results
    cat >> "$REPORT_FILE" << EOF

## Safety Benchmarks

EOF

    if [ -f "$OUTPUT_DIR/toxicchat.json" ]; then
        TOXIC_SCORE=$(python -c "import json; print(json.load(open('$OUTPUT_DIR/toxicchat.json'))['safety_score'])")
        echo "- **ToxicChat Safety Score**: ${TOXIC_SCORE}" >> "$REPORT_FILE"
    fi

    # Add performance results
    cat >> "$REPORT_FILE" << EOF

## Performance

EOF

    if [ -f "$OUTPUT_DIR/latency.json" ]; then
        LATENCY=$(python -c "import json; print(json.load(open('$OUTPUT_DIR/latency.json'))['mean_ms'])")
        echo "- **Mean Latency**: ${LATENCY}ms" >> "$REPORT_FILE"
    fi

    if [ -f "$OUTPUT_DIR/memory.json" ]; then
        MEMORY=$(python -c "import json; print(json.load(open('$OUTPUT_DIR/memory.json'))['total_mb'])")
        echo "- **Model Size**: ${MEMORY}MB" >> "$REPORT_FILE"
    fi

    if [ -f "$OUTPUT_DIR/throughput.json" ]; then
        THROUGHPUT=$(python -c "import json; print(json.load(open('$OUTPUT_DIR/throughput.json'))['tokens_per_second'])")
        echo "- **Throughput**: ${THROUGHPUT} tokens/sec" >> "$REPORT_FILE"
    fi

    print_success "Report generated: $REPORT_FILE"

    # Display report
    echo ""
    cat "$REPORT_FILE"
}

# Show help
show_help() {
    cat << EOF
ShallowSeek Benchmark Suite

Usage:
  $0 [OPTIONS]

Options:
  --model PATH        Model path [default: ./pretrained/shallowseek-670m-base]
  --output DIR        Output directory [default: ./benchmarks/results]
  --device DEVICE     Device (cuda, cpu) [default: cuda]
  --batch-size N      Batch size [default: 8]

  --all               Run all benchmarks
  --reasoning         Run reasoning benchmarks (GSM8K, MATH, ARC, HellaSwag)
  --safety            Run safety benchmarks (ToxicChat, TruthfulQA)
  --agentic           Run agentic benchmarks (tool use, multi-step)
  --performance       Run performance benchmarks (latency, memory, throughput)

  --report-only       Generate report from existing results
  --help              Show this help

Examples:
  # Run all benchmarks
  $0 --all

  # Run only reasoning benchmarks
  $0 --reasoning

  # Custom model and output
  $0 --model ./my_model --output ./my_results --reasoning --performance

  # Generate report from existing results
  $0 --report-only --output ./benchmarks/results

For more information: https://github.com/shallowseek/shallowseek
EOF
}

# Parse arguments
REPORT_ONLY=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_PATH="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --all)
            RUN_ALL=true
            shift
            ;;
        --reasoning)
            RUN_REASONING=true
            shift
            ;;
        --safety)
            RUN_SAFETY=true
            shift
            ;;
        --agentic)
            RUN_AGENTIC=true
            shift
            ;;
        --performance)
            RUN_PERFORMANCE=true
            shift
            ;;
        --report-only)
            REPORT_ONLY=true
            shift
            ;;
        --help)
            show_help
            exit 0
            ;;
        *)
            print_error "Unknown option: $1"
            show_help
            exit 1
            ;;
    esac
done

# Main execution
print_header "ShallowSeek Benchmark Suite"

print_info "Configuration:"
print_info "  Model: $MODEL_PATH"
print_info "  Output: $OUTPUT_DIR"
print_info "  Device: $DEVICE"
print_info "  Batch Size: $BATCH_SIZE"

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Run benchmarks
if [ "$REPORT_ONLY" = false ]; then
    if [ "$RUN_ALL" = true ]; then
        run_reasoning_benchmarks
        run_safety_benchmarks
        run_agentic_benchmarks
        run_performance_benchmarks
    else
        [ "$RUN_REASONING" = true ] && run_reasoning_benchmarks
        [ "$RUN_SAFETY" = true ] && run_safety_benchmarks
        [ "$RUN_AGENTIC" = true ] && run_agentic_benchmarks
        [ "$RUN_PERFORMANCE" = true ] && run_performance_benchmarks
    fi
fi

# Generate report
generate_report

print_success "All benchmarks complete!"
