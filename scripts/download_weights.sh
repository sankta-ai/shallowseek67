#!/bin/bash
# Download ShallowSeek Pretrained Weights
# ========================================
#
# Downloads pretrained model weights from HuggingFace or other sources.
#
# Usage:
#   ./scripts/download_weights.sh [OPTIONS]
#
# Options:
#   --model MODEL       Model variant (670m, 3b) [default: 670m]
#   --variant VARIANT   Variant (base, chat, instruct) [default: base]
#   --quantization Q    Quantization (none, 4bit, 8bit) [default: none]
#   --output DIR        Output directory [default: ./pretrained]
#   --source SOURCE     Source (huggingface, url) [default: huggingface]
#   --verify            Verify checksums
#   --help              Show this help

set -e

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# Default configuration
MODEL_SIZE="670m"
VARIANT="base"
QUANTIZATION="none"
OUTPUT_DIR="./pretrained"
SOURCE="huggingface"
VERIFY_CHECKSUMS=false
HF_REPO="shallowseek/shallowseek"  # Placeholder - actual repo TBD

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

# Check dependencies
check_dependencies() {
    print_info "Checking dependencies..."

    # Check wget or curl
    if ! command -v wget &> /dev/null && ! command -v curl &> /dev/null; then
        print_error "Neither wget nor curl found. Please install one."
        exit 1
    fi

    # Check huggingface-cli if using HuggingFace
    if [ "$SOURCE" = "huggingface" ]; then
        if ! command -v huggingface-cli &> /dev/null; then
            print_warning "huggingface-cli not found"
            print_info "Installing huggingface_hub..."
            pip install -q huggingface_hub
        fi
    fi

    print_success "Dependencies OK"
}

# Download from HuggingFace
download_from_huggingface() {
    print_header "Downloading from HuggingFace"

    # Construct model name
    MODEL_NAME="${MODEL_SIZE}-${VARIANT}"
    if [ "$QUANTIZATION" != "none" ]; then
        MODEL_NAME="${MODEL_NAME}-${QUANTIZATION}"
    fi

    print_info "Model: ${HF_REPO}/${MODEL_NAME}"
    print_info "Output: ${OUTPUT_DIR}"

    # Create output directory
    mkdir -p "${OUTPUT_DIR}/${MODEL_NAME}"

    # Download using huggingface-cli
    print_info "Downloading weights (this may take a while)..."

    huggingface-cli download \
        "${HF_REPO}" \
        --repo-type model \
        --revision main \
        --local-dir "${OUTPUT_DIR}/${MODEL_NAME}" \
        --local-dir-use-symlinks False

    print_success "Download complete: ${OUTPUT_DIR}/${MODEL_NAME}"
}

# Download from URL
download_from_url() {
    print_header "Downloading from URL"

    # Construct URL (example structure)
    BASE_URL="https://shallowseek.ai/models"  # Placeholder
    MODEL_NAME="${MODEL_SIZE}-${VARIANT}"
    if [ "$QUANTIZATION" != "none" ]; then
        MODEL_NAME="${MODEL_NAME}-${QUANTIZATION}"
    fi

    URL="${BASE_URL}/${MODEL_NAME}/pytorch_model.bin"

    print_info "URL: ${URL}"
    print_info "Output: ${OUTPUT_DIR}"

    # Create output directory
    mkdir -p "${OUTPUT_DIR}/${MODEL_NAME}"

    # Download
    if command -v wget &> /dev/null; then
        wget -O "${OUTPUT_DIR}/${MODEL_NAME}/pytorch_model.bin" "${URL}"
    else
        curl -L -o "${OUTPUT_DIR}/${MODEL_NAME}/pytorch_model.bin" "${URL}"
    fi

    print_success "Download complete"
}

# Verify checksums
verify_checksums() {
    print_header "Verifying Checksums"

    MODEL_NAME="${MODEL_SIZE}-${VARIANT}"
    if [ "$QUANTIZATION" != "none" ]; then
        MODEL_NAME="${MODEL_NAME}-${QUANTIZATION}"
    fi

    CHECKSUM_FILE="${OUTPUT_DIR}/${MODEL_NAME}/checksums.txt"

    if [ ! -f "$CHECKSUM_FILE" ]; then
        print_warning "No checksum file found, skipping verification"
        return 0
    fi

    print_info "Verifying files..."

    cd "${OUTPUT_DIR}/${MODEL_NAME}"

    if command -v sha256sum &> /dev/null; then
        sha256sum -c checksums.txt
    elif command -v shasum &> /dev/null; then
        shasum -a 256 -c checksums.txt
    else
        print_warning "No checksum tool found, skipping verification"
        cd - > /dev/null
        return 0
    fi

    cd - > /dev/null

    print_success "Checksum verification passed"
}

# List available models
list_models() {
    print_header "Available Models"

    echo ""
    echo "Model Sizes:"
    echo "  670m   - 670M parameters (default)"
    echo "  3b     - 3B parameters (ablation study)"
    echo ""
    echo "Variants:"
    echo "  base     - Base pretrained model"
    echo "  chat     - Chat-tuned model"
    echo "  instruct - Instruction-tuned model"
    echo ""
    echo "Quantization:"
    echo "  none - Full precision (fp32/fp16)"
    echo "  4bit - 4-bit quantized (NF4)"
    echo "  8bit - 8-bit quantized"
    echo ""
    echo "Examples:"
    echo "  shallowseek-670m-base       (default)"
    echo "  shallowseek-670m-chat-4bit"
    echo "  shallowseek-3b-instruct"
}

# Show help
show_help() {
    cat << EOF
ShallowSeek Weight Download Script

Usage:
  $0 [OPTIONS]

Options:
  --model MODEL       Model size (670m, 3b) [default: 670m]
  --variant VARIANT   Variant (base, chat, instruct) [default: base]
  --quantization Q    Quantization (none, 4bit, 8bit) [default: none]
  --output DIR        Output directory [default: ./pretrained]
  --source SOURCE     Source (huggingface, url) [default: huggingface]
  --verify            Verify checksums after download
  --list              List available models
  --help              Show this help

Examples:
  # Download default model (670M base)
  $0

  # Download chat model with 4-bit quantization
  $0 --model 670m --variant chat --quantization 4bit

  # Download to custom directory
  $0 --output /path/to/models --verify

  # List available models
  $0 --list

For more information: https://github.com/shallowseek/shallowseek
EOF
}

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL_SIZE="$2"
            shift 2
            ;;
        --variant)
            VARIANT="$2"
            shift 2
            ;;
        --quantization)
            QUANTIZATION="$2"
            shift 2
            ;;
        --output)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --source)
            SOURCE="$2"
            shift 2
            ;;
        --verify)
            VERIFY_CHECKSUMS=true
            shift
            ;;
        --list)
            list_models
            exit 0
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
print_header "ShallowSeek Weight Downloader"

print_info "Configuration:"
print_info "  Model: ${MODEL_SIZE}"
print_info "  Variant: ${VARIANT}"
print_info "  Quantization: ${QUANTIZATION}"
print_info "  Output: ${OUTPUT_DIR}"
print_info "  Source: ${SOURCE}"

check_dependencies

# Download based on source
if [ "$SOURCE" = "huggingface" ]; then
    download_from_huggingface
elif [ "$SOURCE" = "url" ]; then
    download_from_url
else
    print_error "Unknown source: $SOURCE"
    exit 1
fi

# Verify if requested
if [ "$VERIFY_CHECKSUMS" = true ]; then
    verify_checksums
fi

print_success "All done!"
print_info "Model location: ${OUTPUT_DIR}/${MODEL_SIZE}-${VARIANT}"
